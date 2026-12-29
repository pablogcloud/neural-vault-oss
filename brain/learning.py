"""Personal Vault lesson recording and evidence-based session review."""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime, timezone

from brain import database as db
from brain.learning_contract import (
    SESSION, InvalidLesson, compact, normalize, private, receipt_digest, render, rule_id,
)

RECORDER = "lesson-recorder"
_VALID_NOTE = """n.retracted_at IS NULL AND COALESCE(n.is_cluster,0)=0
                 AND COALESCE(n.review_status,'approved')='approved'
                 AND (n.valid_until IS NULL OR resolved_valid_until(n.valid_until,n.tags)>=date('now'))"""


class Conflict(ValueError):
    """A conflicting retry or stale decision. Never include caller data here."""


def _stamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _capture(conn, key):
    return conn.execute(
        """SELECT a.*, l.rule_id FROM learning_lessons l
           JOIN session_artifacts a ON a.id=l.artifact_id
           JOIN sessions s ON s.id=a.session_id
           WHERE l.rule_id=? AND a.type='insight' AND s.source=?""", (key, RECORDER)
    ).fetchone()


def receipt(conn, key):
    row = _capture(conn, key)
    if not row:
        raise LookupError
    state = "indexed" if row["ingested"] else "queued"
    if not row["ingested"] and not conn.execute(
        "SELECT 1 FROM ingest_queue WHERE artifact_id=? AND status IN ('pending','processing')",
        (row["id"],),
    ).fetchone():
        state = "failed"
    return dict(rule_id=key, session_id=row["session_id"], artifact_id=row["id"],
                digest=receipt_digest(row["content"], json.loads(row["metadata"])["tags"]), state=state)


def record(conn, item):
    """One transaction for the rule identity, source, artifact and ingestion intent."""
    from brain.api.sessions import _replay_lesson, _validate_lesson_capture

    key = rule_id(item)
    existing = _capture(conn, key)
    sid = existing["session_id"] if existing else str(uuid.uuid4())[:12]
    body, tags = render(item, sid)
    _validate_lesson_capture(body, tags)
    now = _stamp()
    if existing:
        if body != existing["content"] or tags != json.loads(existing["metadata"]).get("tags"):
            raise Conflict("This rule already has different evidence. Review the existing lesson.")
        if _replay_lesson(conn, sid, (body, existing["metadata"], None), now) != existing["id"]:
            raise Conflict("The stored capture changed.")
    else:
        # This closed source never replaces the caller's active session.
        conn.execute("INSERT INTO sessions (id,source,started_at,ended_at) VALUES (?,?,?,?)",
                     (sid, RECORDER, now, now))
        metadata = json.dumps(dict(kind="lesson", title=item["rule"][:160], tags=tags, author="recorder"))
        aid = conn.execute(
            """INSERT INTO session_artifacts(session_id,type,content,metadata,created_at)
               VALUES (?,'insight',?,?,?)""", (sid, body, metadata, now)
        ).lastrowid
        conn.execute("INSERT INTO learning_lessons(rule_id,artifact_id) VALUES (?,?)", (key, aid))
        conn.execute("INSERT INTO ingest_queue(artifact_id,priority,created_at) VALUES (?,1,?)", (aid, now))
    return receipt(conn, key)


def _eligible_recall(conn, sid, event, note):
    """An event in another session or an unreturned item is never credit."""
    if not SESSION.fullmatch(sid) or type(event) is not int or event <= 0:
        return False
    row = conn.execute(
        """SELECT r.matched_ids FROM recall_ledger r JOIN sessions s ON s.id=r.session_id
           WHERE r.id=? AND r.session_id=? AND r.no_match=0 AND r.trigger_kind IN ('search','search_v2')
           AND julianday(r.created_at)>=julianday(s.started_at)
           AND (s.ended_at IS NULL OR julianday(r.created_at)<=julianday(s.ended_at))""",
        (event, sid),
    ).fetchone()
    if not row:
        return False
    try:
        matches = json.loads(row["matched_ids"])
    except (ValueError, TypeError, RecursionError):
        return False
    return (isinstance(matches, list) and note in matches
            and bool(conn.execute(f"SELECT 1 FROM notes n WHERE n.id=? AND {_VALID_NOTE}", (note,)).fetchone()))


def feedback(conn, sid, event, note, helped):
    """Record a scoped outcome with the normal freshness effects, exactly once."""
    from brain.api.outcomes import OutcomeReport, _apply_side_effects

    if (type(helped) is not bool or not isinstance(note, str) or not note.strip()
            or len(note) > 512 or not _eligible_recall(conn, sid, event, note)):
        raise InvalidLesson("The session, event and returned note must match.")
    matches = conn.execute(
        """SELECT id, helped FROM note_outcomes WHERE session_id=? AND recall_event_id=?
           AND item_type='note' AND item_id=?""", (sid, event, note)
    ).fetchall()
    if matches:
        if len(matches) != 1 or matches[0]["helped"] != int(helped):
            raise Conflict("There is already a different rating for that result.")
        oid = matches[0]["id"]
    else:
        now = datetime.now(timezone.utc)
        report = OutcomeReport(item_id=note, item_type="note", session_id=sid, recall_event_id=event,
                               helped=helped, agent_id=RECORDER)
        oid = conn.execute(
            """INSERT INTO note_outcomes(item_type,item_id,session_id,recall_event_id,agent_id,helped,created_at)
               VALUES ('note',?,?,?,?,?,?)""", (note, sid, event, RECORDER, int(helped), now.isoformat())
        ).lastrowid
        _apply_side_effects(conn, report, now)
    return dict(outcome_id=oid, session_id=sid, event=event, note=note, helped=helped)


def _votes(conn, sid):
    # One judgment per note per session. Ambiguous reports never become endorsements.
    rows = conn.execute(
        """SELECT recall_event_id,item_id,helped FROM note_outcomes
           WHERE session_id=? AND item_type='note' AND recall_event_id IS NOT NULL""", (sid,)
    ).fetchall()
    votes = {}
    for r in rows:
        note = r["item_id"]
        if not _eligible_recall(conn, sid, r["recall_event_id"], note):
            continue
        if note in votes and votes[note] != r["helped"]:
            return "conflict", {}
        votes[note] = r["helped"]
    return ("verified" if votes else "unrated"), votes


def _source(conn, sid):
    """Inspect summaries and explicitly labelled lessons only. Never read a transcript."""
    row = conn.execute(
        """SELECT summary, topics, source FROM sessions
           WHERE id=? AND ended_at IS NOT NULL AND source<>?""", (sid, RECORDER)
    ).fetchone()
    if not row or not SESSION.fullmatch(sid):
        return None
    parts = [row["summary"] or ""]
    if any(not isinstance(s, str) or len(s) > 4096 or private(s)
           for s in (*parts, row["topics"] or "", row["source"])):
        return None
    try:
        topics = json.loads(row["topics"] or "[]")
        if not isinstance(topics, list) or any(not isinstance(x, str) or private(x) for x in topics):
            return None
    except (ValueError, RecursionError):
        return None
    # Limit work on unusual sessions. Truncating a lesson could alter its meaning.
    for a in conn.execute(
        """SELECT content, metadata FROM session_artifacts WHERE session_id=? AND type='insight'
           AND CASE WHEN json_valid(metadata) THEN json_extract(metadata,'$.kind')='lesson' ELSE 0 END
           ORDER BY id LIMIT 11""", (sid,)
    ):
        if (len(parts) > 10 or len(a["content"]) > 4096 or private(a["content"])
                or private(a["metadata"])):
            return None
        parts.append(a["content"])
    return [compact(p) for p in parts]


def assess(conn, sid):
    parts = _source(conn, sid)
    if parts is None:
        return None, "excluded", "withheld", {}
    feedback_state, votes = _votes(conn, sid)
    text = " ".join(parts).casefold()
    if feedback_state == "conflict":
        finding = "conflict"
    elif 0 in votes.values() or re.search(r"\b(failed|failure|regression|reverted|broke)\b", text):
        finding = "failed-path"
    elif re.search(r"\b(correction|corrected|instead|obsolete|superseded)\b", text):
        finding = "correction"
    elif len(parts) > 1 or re.search(r"\b(worked|fixed|resolved|lesson|proof)\b", text):
        finding = "worked"
    else:
        finding = "quiet"
    # Bind a decision to this exact source and its verified votes.
    stamp = hashlib.sha256(json.dumps([parts, feedback_state, votes], sort_keys=True).encode()).hexdigest()
    return stamp, finding, feedback_state, votes


def _active_rule(conn, note_id):
    row = conn.execute(
        f"""SELECT l.rule_id FROM learning_lessons l JOIN notes n ON n.id=l.note_id
            JOIN session_artifacts a ON a.id=l.artifact_id
            WHERE n.id=? AND n.body=a.content AND a.ingested=1 AND {_VALID_NOTE}""", (note_id,)
    ).fetchone()
    return row["rule_id"] if row else None


def audit(conn, sid):
    stamp, finding, feedback_state, votes = assess(conn, sid)
    old = conn.execute("SELECT * FROM learning_audits WHERE session_id=?", (sid,)).fetchone()
    decision = "review" if finding not in ("quiet", "excluded") else finding
    key = None
    if old and stamp and old["fingerprint"] == stamp:
        decision, key = old["decision"], old["rule_id"]
    conn.execute(
        """INSERT INTO learning_audits(session_id,fingerprint,finding,feedback,decision,rule_id)
           VALUES (?,?,?,?,?,?) ON CONFLICT(session_id) DO UPDATE SET
           fingerprint=excluded.fingerprint, finding=excluded.finding, feedback=excluded.feedback,
           decision=excluded.decision, rule_id=excluded.rule_id""",
        (sid, stamp, finding, feedback_state, decision, key),
    )
    conn.execute("DELETE FROM learning_votes WHERE session_id=?", (sid,))
    for note, helped in votes.items():
        rid = _active_rule(conn, note)
        if rid:
            conn.execute(
                """INSERT INTO learning_votes(session_id,rule_id,helped) VALUES (?,?,?)
                   ON CONFLICT(session_id,rule_id) DO UPDATE SET helped=min(helped,excluded.helped)""",
                (sid, rid, helped),
            )


def decide(conn, sid, raw):
    """Explicit, evidence-bound promotion. Recheck eligibility in the write transaction."""
    old = conn.execute("SELECT * FROM learning_audits WHERE session_id=?", (sid,)).fetchone()
    if not old:
        raise LookupError
    stamp, finding, state, _ = assess(conn, sid)
    if not stamp or stamp != old["fingerprint"] or old["decision"] not in ("review", "approved", "dismissed"):
        raise Conflict("Source changed or unavailable. Run the audit again.")
    if raw is None:
        if old["decision"] == "approved":
            raise Conflict("The lesson has already been approved.")
        conn.execute("UPDATE learning_audits SET decision='dismissed' WHERE session_id=?", (sid,))
        return {"decision": "dismissed", "session_id": sid}
    if old["decision"] == "dismissed" or state != "verified":
        raise Conflict("Approval requires a review with matching recall feedback.")
    item = normalize(raw, review=True)
    if not any(item["evidence"] in part for part in _source(conn, sid)):
        raise InvalidLesson("Quote the original evidence exactly.")
    if finding == "failed-path" and item["polarity"] != "failed-path":
        raise InvalidLesson("A failed path cannot be promoted as a success.")
    if old["rule_id"] and old["rule_id"] != rule_id(item):
        raise Conflict("This session already has a decision.")
    result = record(conn, item)
    conn.execute("UPDATE learning_audits SET decision='approved',rule_id=? WHERE session_id=?",
                 (result["rule_id"], sid))
    return result


def digest(conn, limit):
    """Surface only active, approved lessons. Withhold disputed rules for review."""
    rows = conn.execute(
        f"""WITH votes AS (SELECT rule_id,sum(helped) AS good,count(*)-sum(helped) AS bad
                          FROM learning_votes GROUP BY rule_id)
            SELECT l.rule_id,a.content,coalesce(v.good,0) helpful_sessions
            FROM learning_lessons l JOIN session_artifacts a ON l.artifact_id=a.id
            JOIN notes n ON n.id=l.note_id AND n.body=a.content LEFT JOIN votes v ON v.rule_id=l.rule_id
            WHERE a.ingested=1 AND coalesce(v.bad,0)=0 AND {_VALID_NOTE}
            ORDER BY helpful_sessions DESC, a.id DESC LIMIT ?""", (limit,)
    ).fetchall()
    return [dict(rule_id=r["rule_id"], rule=r["content"].splitlines()[2][6:],
                 polarity=r["content"].split()[1].split("=")[1], helpful_sessions=r["helpful_sessions"])
            for r in rows]


def status():
    with db.transaction() as conn:
        row = conn.execute("SELECT completed_at,hourly_at FROM learning_clock WHERE singleton=1").fetchone()
        return {
            "last_completed": row[0] if row else None,
            "last_hourly": row[1] if row else None,
            "lessons": conn.execute("SELECT count(*) FROM learning_lessons").fetchone()[0],
            "sessions": dict(conn.execute("SELECT decision,count(*) FROM learning_audits GROUP BY decision")),
            "feedback": dict(conn.execute("SELECT feedback,count(*) FROM learning_audits GROUP BY feedback")),
            "disputed": conn.execute("SELECT count(DISTINCT rule_id) FROM learning_votes WHERE helped=0").fetchone()[0],
        }
