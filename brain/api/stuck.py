"""Recognize short tool loops and look up relevant, read-only rescue hints."""

from collections import Counter
from datetime import datetime, timezone
import json
import logging
import re
from time import perf_counter

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from brain import database
from brain.access import access_clause, marks_note_access
from brain.api.ledger import log_recall_event
from brain.api.playbooks import MatchRequest, match_playbooks_internal as match_playbooks
from brain.auth_company import enforce_company_admin_here

router = APIRouter(prefix="/stuck", tags=["stuck"])
logger = logging.getLogger(__name__)
WINDOW = 12


class ToolEvent(BaseModel):
    tool_name: str = Field(min_length=1, max_length=256)
    target: str | None = Field(None, max_length=1024)
    error_sig: str | None = Field(None, max_length=512)
    succeeded: bool = True


class StuckCheck(BaseModel):
    session_id: str
    caller_source: str = "unknown"
    events: list[ToolEvent] = Field(max_length=256)
    files: list[str] = Field(default_factory=list, max_length=128)


def detect_stuck_pattern(events: list[dict]) -> dict:
    """Keep this window and precedence in sync with vault-stuck-detector.js."""
    recent = events[-WINDOW:]
    failures = [e for e in recent if e.get("succeeded") is False]
    errors = Counter(e["error_sig"].strip() for e in failures if (e.get("error_sig") or "").strip())
    pairs = [(e.get("tool_name"), e.get("target") or "") for e in recent]
    signature = reason = None
    query = ""
    if len(failures) >= 3 or max(errors.values(), default=0) >= 2:
        signature = "repeated_failure"
        reason = f"{len(failures)} failed calls in the last {len(recent)} tools"
        query = " ".join(
            dict.fromkeys(
                [
                    *(key for key, _ in errors.most_common()),
                    failures[-1]["tool_name"],
                    failures[-1].get("target") or "",
                ]
            )
        )
    elif len(pairs) >= 4 and len(set(pairs[-4:])) == 1:
        signature = "tool_loop"
        reason = "Four consecutive calls to the same tool and target"
        query = " ".join(pairs[-1])
    else:
        for target, count in Counter(t for _, t in pairs if t).most_common():
            if count < 4:
                break
            tools = [name for name, path in pairs if path == target]
            # Repeated visits with the same tools indicate a cycle. Four different
            # successful operations on the file can be legitimate progress.
            if failures or len(set(tools)) <= count // 2:
                signature = "file_thrash"
                reason = f"{count} visits to one target with failures or repeated operations"
                query = f"{tools[-1]} {target}"
                break
    return {
        "stuck": signature is not None,
        "signature": signature,
        "reason": reason,
        "search_query": query.strip(),
    }


# Generic tool names and failure prose alone do not identify a rescue.
_STOP = set(
    "error errors failed failure failing exit code status command tool bash shell read write "
    "edit file path test tests pytest check build returned with from this that unknown".split()
)


def _terms(text):
    return {
        word
        for word in re.findall(r"\w+", text.casefold())
        if len(word) >= 4 and not word.isdigit() and word not in _STOP
    }


def _entries(raw):
    try:
        parsed = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return [raw] if raw else []
    return parsed if isinstance(parsed, list) else [parsed]


def _relevant(terms, text):
    # Require two shared terms for multi-word errors, or the one distinctive code.
    overlap = terms & _terms(text)
    return len(overlap) if len(overlap) >= min(2, len(terms)) else 0


def _workarounds(terms):
    if not terms:
        return []
    matches = []
    for row in database.read_query(
        """SELECT id, name, failure_modes, workarounds FROM toolbox
           WHERE status='active' AND (failure_modes!='[]' OR workarounds!='[]')"""
    ):
        modes = _entries(row["failure_modes"])
        fixes = _entries(row["workarounds"])
        descriptions = [v.get("error", "") if isinstance(v, dict) else v for v in modes]
        score = _relevant(terms, " ".join(map(str, descriptions + fixes)))
        if score and (fixes or descriptions):
            matches.append(
                {
                    "id": row["id"],
                    "name": row["name"],
                    "score": score,
                    "failure_modes": descriptions[:3],
                    "workarounds": fixes[:3],
                }
            )
    return sorted(matches, key=lambda m: -m["score"])[:3]


def _notes(terms, errors):
    if not terms:
        return []
    # Quote tokens individually so error text cannot change FTS syntax.
    expression = " OR ".join(f'"{word}"' for word in sorted(terms)[:16])
    clause, params = access_clause()
    # Bounded candidates only: top-60 FTS chunk hits by bm25 plus at most 30
    # recent failed-path notes. The old unbounded tags-LIKE scan forced a
    # full-table pass over every note on each stuck check. (SQLite rejects
    # bm25() inside GROUP BY/MIN, so the bound is on ordered chunk rows.)
    rows = []
    try:
        try:
            rows = database.read_query(
                f"""SELECT id, title, body, tags, category FROM notes
                    WHERE retracted_at IS NULL
                      AND COALESCE(review_status, 'approved') = 'approved'
                      AND ({clause})
                      AND COALESCE(resolved_valid_until(valid_until,tags),'9999-12-31') >= date('now')
                      AND id IN (SELECT note_id FROM chunks WHERE chunks MATCH ?
                                 ORDER BY bm25(chunks) LIMIT 60)""",
                (*params, expression),
            )
        except Exception as exc:
            if "no such column" in str(exc).lower() and "review_status" in str(exc).lower():
                rows = database.read_query(
                    f"""SELECT id, title, body, tags, category FROM notes
                        WHERE retracted_at IS NULL AND ({clause})
                          AND COALESCE(resolved_valid_until(valid_until,tags),'9999-12-31') >= date('now')
                          AND id IN (SELECT note_id FROM chunks WHERE chunks MATCH ?
                                     ORDER BY bm25(chunks) LIMIT 60)""",
                    (*params, expression),
                )
            else:
                raise
    except Exception:
        logger.warning("stuck FTS lookup failed; using failed-path candidates only", exc_info=True)
        rows = []
    seen = {row["id"] for row in rows}
    try:
        fp_rows = database.read_query(
            f"""SELECT id, title, body, tags, category FROM notes
                WHERE retracted_at IS NULL
                  AND COALESCE(review_status, 'approved') = 'approved'
                  AND ({clause})
                  AND COALESCE(resolved_valid_until(valid_until,tags),'9999-12-31') >= date('now')
                  AND (category='failed-path' OR tags LIKE '%failed-path%')
                ORDER BY updated_at DESC LIMIT 30""",
            tuple(params),
        )
    except Exception as exc:
        if "no such column" in str(exc).lower() and "review_status" in str(exc).lower():
            fp_rows = database.read_query(
                f"""SELECT id, title, body, tags, category FROM notes
                    WHERE retracted_at IS NULL AND ({clause})
                      AND COALESCE(resolved_valid_until(valid_until,tags),'9999-12-31') >= date('now')
                      AND (category='failed-path' OR tags LIKE '%failed-path%')
                    ORDER BY updated_at DESC LIMIT 30""",
                tuple(params),
            )
        else:
            raise
    for row in fp_rows:
        if row["id"] not in seen:
            seen.add(row["id"])
            rows.append(row)
    from brain.utils.review_visibility import unapproved_ids

    hidden = unapproved_ids([r["id"] for r in rows], database.read_query)
    if hidden:
        rows = [r for r in rows if r["id"] not in hidden]
    signatures = {e.casefold() for e in errors if _terms(e)}
    matches = []
    for row in rows:
        text = f"{row['title']} {row['body']} {row['tags']}".casefold()
        score = _relevant(terms, text)
        exact = any(sig in text for sig in signatures)
        if exact or (score and ("failed-path" in text or row["category"] == "failed-path")):
            matches.append(
                {
                    "id": row["id"],
                    "title": row["title"],
                    "snippet": row["body"][:240],
                    "score": score + int(exact),
                }
            )
    return sorted(matches, key=lambda m: -m["score"])[:3]


def _skill_item(row):
    return {
        "id": row["id"],
        "note_id": row["id"],
        "title": row.get("title") or "",
        "snippet": (row.get("body") or "")[:240],
        "category": "skill",
    }


def _skills(terms, matched_note_ids):
    """Up to 2 visible active skill notes: linked first, then FTS/keyword."""
    results = []
    seen: set = set()
    clause, params = access_clause()
    candidates = list(matched_note_ids or [])

    def _is_active_skill(row) -> bool:
        if row.get("category") != "skill":
            return False
        if row.get("retracted_at") is not None:
            return False
        from brain.utils.review_visibility import is_pending_or_rejected

        if is_pending_or_rejected(row):
            return False
        return True

    # 1. Skill notes linked via applies_to to matched notes.
    from brain.utils.review_visibility import unapproved_ids

    if candidates and len(results) < 2:
        placeholders = ",".join("?" for _ in candidates)
        try:
            try:
                linked_rows = database.read_query(
                    f"""SELECT n.id, n.title, n.body, n.tags, n.category, n.retracted_at
                        FROM notes n JOIN links l
                          ON (l.source_id = n.id AND l.target_id IN ({placeholders}))
                          OR (l.target_id = n.id AND l.source_id IN ({placeholders}))
                       WHERE l.relation = 'applies_to' AND n.category = 'skill'
                         AND n.retracted_at IS NULL
                         AND COALESCE(n.review_status, 'approved') = 'approved'
                         AND ({clause})
                         AND COALESCE(resolved_valid_until(n.valid_until, n.tags),'9999-12-31') >= date('now')
                       ORDER BY n.updated_at DESC LIMIT 20""",
                    (*tuple(candidates) * 2, *params),
                )
            except Exception as exc:
                if "no such column" in str(exc).lower() and "review_status" in str(exc).lower():
                    linked_rows = database.read_query(
                        f"""SELECT n.id, n.title, n.body, n.tags, n.category, n.retracted_at
                            FROM notes n JOIN links l
                              ON (l.source_id = n.id AND l.target_id IN ({placeholders}))
                              OR (l.target_id = n.id AND l.source_id IN ({placeholders}))
                           WHERE l.relation = 'applies_to' AND n.category = 'skill'
                             AND n.retracted_at IS NULL AND ({clause})
                             AND COALESCE(resolved_valid_until(n.valid_until, n.tags),'9999-12-31') >= date('now')
                           ORDER BY n.updated_at DESC LIMIT 20""",
                        (*tuple(candidates) * 2, *params),
                    )
                else:
                    raise
            hidden_linked = unapproved_ids([r["id"] for r in linked_rows], database.read_query)
            for row in linked_rows:
                if row["id"] in hidden_linked or not _is_active_skill(row) or row["id"] in seen:
                    continue
                seen.add(row["id"])
                results.append(_skill_item(row))
                if len(results) >= 2:
                    break
        except Exception:
            logger.warning("stuck skill linked lookup failed", exc_info=True)

    if len(results) >= 2:
        return results[:2]

    # 2. Skill notes matching terms via FTS5 chunks (bounded) or keyword overlap.
    rows = []
    if terms:
        expression = " OR ".join(f'"{word}"' for word in sorted(terms)[:16])
        try:
            try:
                rows = database.read_query(
                    f"""SELECT id, title, body, tags, category, retracted_at FROM notes
                        WHERE retracted_at IS NULL
                          AND COALESCE(review_status, 'approved') = 'approved'
                          AND ({clause}) AND category = 'skill'
                          AND COALESCE(resolved_valid_until(valid_until,tags),'9999-12-31') >= date('now')
                          AND id IN (SELECT note_id FROM chunks WHERE chunks MATCH ?
                                     ORDER BY bm25(chunks) LIMIT 20)""",
                    (*params, expression),
                )
            except Exception as exc:
                if "no such column" in str(exc).lower() and "review_status" in str(exc).lower():
                    rows = database.read_query(
                        f"""SELECT id, title, body, tags, category, retracted_at FROM notes
                            WHERE retracted_at IS NULL AND ({clause}) AND category = 'skill'
                              AND COALESCE(resolved_valid_until(valid_until,tags),'9999-12-31') >= date('now')
                              AND id IN (SELECT note_id FROM chunks WHERE chunks MATCH ?
                                         ORDER BY bm25(chunks) LIMIT 20)""",
                        (*params, expression),
                    )
                else:
                    raise
        except Exception:
            logger.warning("stuck skill FTS lookup failed; using keyword candidates", exc_info=True)
            rows = []
        hidden_fts = unapproved_ids([r["id"] for r in rows], database.read_query)
        scored = []
        for row in rows:
            if row["id"] in hidden_fts or not _is_active_skill(row) or row["id"] in seen:
                continue
            text = f"{row.get('title') or ''} {row.get('body') or ''} {row.get('tags') or ''}"
            score = _relevant(terms, text)
            if score:
                scored.append((score, row))
        if not scored:
            try:
                try:
                    fallback = database.read_query(
                        f"""SELECT id, title, body, tags, category, retracted_at FROM notes
                            WHERE retracted_at IS NULL
                              AND COALESCE(review_status, 'approved') = 'approved'
                              AND ({clause}) AND category = 'skill'
                              AND COALESCE(resolved_valid_until(valid_until,tags),'9999-12-31') >= date('now')
                            ORDER BY updated_at DESC LIMIT 50""",
                        tuple(params),
                    )
                except Exception as exc:
                    if "no such column" in str(exc).lower() and "review_status" in str(exc).lower():
                        fallback = database.read_query(
                            f"""SELECT id, title, body, tags, category, retracted_at FROM notes
                                WHERE retracted_at IS NULL AND ({clause}) AND category = 'skill'
                                  AND COALESCE(resolved_valid_until(valid_until,tags),'9999-12-31') >= date('now')
                                ORDER BY updated_at DESC LIMIT 50""",
                            tuple(params),
                        )
                    else:
                        raise
            except Exception:
                logger.warning("stuck skill keyword lookup failed", exc_info=True)
                fallback = []
            hidden_fb = unapproved_ids([r["id"] for r in fallback], database.read_query)
            for row in fallback:
                if row["id"] in hidden_fb or not _is_active_skill(row) or row["id"] in seen:
                    continue
                text = f"{row.get('title') or ''} {row.get('body') or ''} {row.get('tags') or ''}"
                score = _relevant(terms, text)
                if score:
                    scored.append((score, row))
        for _score, row in sorted(scored, key=lambda pair: -pair[0]):
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            results.append(_skill_item(row))
            if len(results) >= 2:
                break
    return results[:2]


@router.post("/check")
@marks_note_access
def check_stuck(body: StuckCheck):
    start = perf_counter()
    events = body.events[-WINDOW:]
    result = detect_stuck_pattern([event.model_dump() for event in events])
    if not result["stuck"]:
        return {"stuck": False, "rescue": None}
    query = result.pop("search_query")
    errors = [
        e.error_sig.strip()
        for e in events
        if not e.succeeded and e.error_sig and e.error_sig.strip()
    ]
    targets = [
        e.target
        for e in events
        if e.target
        and not e.target.startswith("command-")
        and (not e.succeeded or e.target in query)
    ]
    files = list(dict.fromkeys([*body.files, *targets]))[:128]
    books = match_playbooks(
        MatchRequest(
            query=query,
            files=files,
            error_text="\n".join(errors) or None,
            session_id=body.session_id,
            caller_source=body.caller_source,
        ),
        record_ledger=False,
    )["matches"]
    terms = _terms(" ".join(errors) if errors else query)
    workarounds = _workarounds(terms)
    # An approved playbook hit is sufficient rescue; never pay the note scan.
    notes = [] if books else _notes(terms, errors)
    slugs = [book["slug"] for book in books]
    note_ids = [n["id"] for n in notes]
    skills = _skills(terms, note_ids)
    ids = slugs + [w["id"] for w in workarounds] + note_ids + [s["id"] for s in skills]
    try:
        database.write_query(
            """INSERT INTO stuck_events(session_id, caller_source, signature, reason,
               matched_playbook_slugs, matched_note_ids, rescued, created_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                body.session_id,
                body.caller_source,
                result["signature"],
                result["reason"],
                json.dumps(slugs),
                json.dumps(note_ids),
                int(bool(ids)),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
    except Exception:
        logger.warning("Unable to record stuck event", exc_info=True)
    event_id = log_recall_event(
        query,
        session_id=body.session_id,
        caller_source=body.caller_source,
        trigger_kind="stuck_rescue",
        matched_ids=ids,
        no_match_reason=None if ids else "No rescue met the trigger threshold",
        latency_ms=(perf_counter() - start) * 1000,
    )
    rescue = {
        "playbooks": books,
        "workarounds": workarounds,
        "notes": notes,
        "skills": skills,
    }
    return {
        **result,
        "no_match": not ids,
        "playbooks": books,
        "workarounds": workarounds,
        "notes": notes,
        "skills": skills,
        "rescue": rescue,
        "recall_event_id": event_id,
    }


@router.get("/recent")
def recent_stuck(session_id: str | None = None, limit: int = Query(20, ge=1, le=200)):
    enforce_company_admin_here()
    rows = database.read_query(
        """SELECT * FROM stuck_events WHERE (? IS NULL OR session_id=?)
           ORDER BY created_at DESC, id DESC LIMIT ?""",
        (session_id, session_id, limit),
    )
    for row in rows:
        for key in ("matched_playbook_slugs", "matched_note_ids"):
            row[key] = json.loads(row[key])
        row["rescued"] = bool(row["rescued"])
    return rows
