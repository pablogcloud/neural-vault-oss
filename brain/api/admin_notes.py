# brain/api/admin_notes.py
"""Admin tombstone, archive, and secret redaction. Profile keys cannot call these routes."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from typing import List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from brain.cold_store import (
    ColdStoreError,
    append_records,
    encrypt_payload,
    latest_records,
)
from brain.database import transaction
from brain.note_visibility import bare_source_ref, tags_match_source_ref
from brain.successor_map import append_successors, load_successors, merge_successor
from brain.portal_contract import (
    record_revocation,
    tombstone_note,
    tombstone_through,
    valid_generation,
    valid_source_ref,
)
from brain.utils.secret_scan import credential_value, find_secrets

router = APIRouter(prefix="/admin", tags=["admin"])
graduate_router = APIRouter(prefix="/admin", tags=["admin"])


_DECISION_SHA = re.compile(r"^[0-9a-fA-F]{64}$")
_LIVE_STATES = (
    "quarantine",
    "pending_veto",
    "published",
    "vetoed",
    "superseded",
    "archived",
)


class ArchiveRequest(BaseModel):
    note_ids: List[str] = Field(default_factory=list)
    reason: str
    decision_sha256: str


class UnarchiveRequest(BaseModel):
    note_ids: List[str] = Field(default_factory=list)
    decision_sha256: str


class RetractRequest(BaseModel):
    note_ids: List[str] = Field(default_factory=list)
    source_refs: List[str] = Field(default_factory=list)
    reason: str
    # Generation-bounded form. Legacy source_refs remains for older callers.
    source_ref: Optional[str] = None
    generation: Optional[int] = None


def _match_ids(conn, note_ids: List[str], source_refs: List[str]) -> List[str]:
    found = []
    seen = set()
    clean_ids = [item.strip() for item in note_ids if isinstance(item, str) and item.strip()]
    if clean_ids:
        placeholders = ",".join("?" for _ in clean_ids)
        rows = conn.execute(
            f"SELECT id FROM notes WHERE id IN ({placeholders})",
            tuple(clean_ids),
        ).fetchall()
        for row in rows:
            note_id = row["id"] if isinstance(row, sqlite3.Row) else row[0]
            if note_id not in seen:
                seen.add(note_id)
                found.append(note_id)
    refs = [item.strip() for item in source_refs if isinstance(item, str) and item.strip()]
    if refs:
        placeholders = ",".join("?" for _ in refs)
        try:
            rows = conn.execute(
                f"SELECT id FROM notes WHERE portal_source_ref IN ({placeholders})",
                tuple(refs),
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []
        for row in rows:
            note_id = row["id"] if isinstance(row, sqlite3.Row) else row[0]
            if note_id not in seen:
                seen.add(note_id)
                found.append(note_id)
        rows = conn.execute("SELECT id, tags FROM notes").fetchall()
        for row in rows:
            note_id = row["id"]
            if note_id in seen:
                continue
            if any(tags_match_source_ref(row["tags"], ref) for ref in refs):
                seen.add(note_id)
                found.append(note_id)
    return found


PORTAL_PREFIX = "pm-knowledge:"


def _any_portal_note(conn, note_ids: List[str]) -> bool:
    """True when a matched note carries portal identity (column or tag)."""
    for note_id in note_ids:
        row = conn.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
        if row is None:
            continue
        keys = row.keys()
        ref = row["portal_source_ref"] if "portal_source_ref" in keys else None
        if ref:
            return True
        tag_ref = bare_source_ref(row["tags"])
        if tag_ref and tag_ref.lower().startswith(PORTAL_PREFIX):
            return True
    return False


@router.post("/notes/retract")
async def retract_notes(body: RetractRequest, request: Request):
    """Tombstone notes so every read path skips them.

    source_refs match the exact tags entry `source_ref:<value>`. The portal
    value is `pm-knowledge:<KnowledgeItem id>`.
    """
    from brain.auth_company import enforce_company_admin_here, require_admin

    enforce_company_admin_here()
    require_admin(request)
    reason = (body.reason or "").strip()
    if not reason:
        raise HTTPException(status_code=400, detail="reason required")

    now = datetime.now(timezone.utc).isoformat()
    bounded = isinstance(body.source_ref, str) and bool(body.source_ref.strip())
    if bounded:
        if reason not in ("veto", "supersede"):
            raise HTTPException(status_code=400, detail="reason must be veto or supersede")
        try:
            source_ref = valid_source_ref(body.source_ref)
            generation = valid_generation(body.generation)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        # One write transaction, BEGIN IMMEDIATE, shared with ingest.
        # The ledger is written even when no note exists yet.
        with transaction(immediate=True) as conn:
            conn.row_factory = sqlite3.Row
            revoked_through = record_revocation(conn, source_ref, generation, now)
            matched = tombstone_through(conn, source_ref, generation, now, reason)
        return {
            "retracted": len(matched),
            "revoked_through_generation": revoked_through,
        }

    # The legacy form has no generation and writes no ledger. It must never
    # touch a portal note: it could remove a newer approved generation.
    if any(
        isinstance(ref, str) and ref.strip().lower().startswith(PORTAL_PREFIX)
        for ref in body.source_refs
    ):
        raise HTTPException(
            status_code=422,
            detail="portal source refs need the bounded form: source_ref + generation",
        )
    with transaction(immediate=True) as conn:
        conn.row_factory = sqlite3.Row
        matched = _match_ids(conn, body.note_ids, body.source_refs)
        if _any_portal_note(conn, matched):
            raise HTTPException(
                status_code=422,
                detail="portal notes need the bounded form: source_ref + generation",
            )
        for note_id in matched:
            tombstone_note(conn, note_id, now, reason)
    return {"retracted": len(matched), "note_ids": matched}


def _require_admin(request: Request):
    # auth_company imports this router from configure_company_vault.
    from brain.auth_company import enforce_company_admin_here, require_admin

    enforce_company_admin_here()
    return require_admin(request)


def _ensure_archive_events(conn) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS note_archive_events (
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             note_id TEXT NOT NULL,
             op TEXT NOT NULL,
             publication_state TEXT,
             decision_sha256 TEXT NOT NULL,
             actor TEXT NOT NULL,
             reason TEXT,
             created_at TEXT NOT NULL
           )"""
    )


def _record_archive_event(
    conn,
    *,
    note_id: str,
    op: str,
    publication_state: Optional[str],
    decision: str,
    actor: str,
    reason: Optional[str],
    now: str,
) -> None:
    conn.execute(
        """INSERT INTO note_archive_events
             (note_id, op, publication_state, decision_sha256, actor, reason, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (note_id, op, publication_state, decision, actor, reason, now),
    )


def _stored_prior(conn, note_id: str) -> Optional[str]:
    row = conn.execute(
        """SELECT publication_state FROM note_archive_events
            WHERE note_id = ? AND op = 'archive'
              AND publication_state IS NOT NULL
              AND publication_state != 'archived'
            ORDER BY id DESC LIMIT 1""",
        (note_id,),
    ).fetchone()
    if row is None:
        return None
    return row["publication_state"]


def _had_successor_info(row, known: dict[str, str]) -> bool:
    if known.get(row["id"]):
        return True
    if "superseded_by" not in row.keys():
        return False
    raw = row["superseded_by"]
    return isinstance(raw, str) and bool(raw.strip())


def _clean_ids(note_ids: List[str]) -> List[str]:
    cleaned = []
    seen = set()
    for item in note_ids:
        if not isinstance(item, str):
            continue
        note_id = item.strip()
        if not note_id or note_id in seen:
            continue
        seen.add(note_id)
        cleaned.append(note_id)
    return cleaned


def _decision_sha256(value: str) -> str:
    text = (value or "").strip()
    if not _DECISION_SHA.fullmatch(text):
        raise HTTPException(status_code=400, detail="decision_sha256 required")
    return text.lower()


def _note_rows(conn, note_ids: List[str]) -> List[sqlite3.Row]:
    found = {}
    for note_id in note_ids:
        row = conn.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
        if row is not None:
            found[note_id] = row
    if len(found) != len(note_ids):
        raise HTTPException(status_code=404, detail="note not found")
    return [found[note_id] for note_id in note_ids]


def _published_successor(
    conn,
    known: dict[str, str],
    note_id: str,
    archiving: set[str],
) -> Optional[str]:
    """Walk to a published, non-retracted note. Hidden ids are not successors."""
    seen: set[str] = set()
    current: Optional[str] = note_id
    while current and current not in seen:
        seen.add(current)
        if current not in archiving:
            row = conn.execute(
                """SELECT publication_state, retracted_at
                     FROM notes WHERE id = ?""",
                (current,),
            ).fetchone()
            if row is None:
                # A merge id can be scored before its note row exists.
                return current
            if (
                row["publication_state"] == "published"
                and row["retracted_at"] is None
            ):
                return current
        current = known.get(current)
    return None


def _successor_for(
    conn,
    row,
    known: dict[str, str],
    archiving: set[str],
) -> Optional[str]:
    """A note id an employee search can return, or None.

    Portal supersession stores a source ref in superseded_by, not a note id.
    Archived and retracted notes are skipped. A mapped successor of a hidden
    note is used when that successor is still published.
    """
    mapped = known.get(row["id"])
    if mapped:
        return _published_successor(conn, known, mapped, archiving)
    raw = row["superseded_by"] if "superseded_by" in row.keys() else None
    if not isinstance(raw, str) or not raw.strip():
        return None
    candidate = raw.strip()
    if conn.execute("SELECT 1 FROM notes WHERE id = ?", (candidate,)).fetchone():
        return _published_successor(conn, known, candidate, archiving)
    try:
        replacement = conn.execute(
            """SELECT id FROM notes
                WHERE portal_source_ref = ?
                  AND id != ?
                ORDER BY COALESCE(portal_generation, 0) DESC, id
                LIMIT 1""",
            (candidate, row["id"]),
        ).fetchone()
    except sqlite3.OperationalError:
        return None
    if replacement is None:
        return None
    return _published_successor(conn, known, replacement["id"], archiving)


@router.post("/notes/archive")
async def archive_notes(body: ArchiveRequest, request: Request):
    """Hide notes from employee reads and copy each body into the cold store.

    publication_state becomes archived. The row stays, so an admin can restore
    it. The body in the cold store is age-encrypted.
    """
    actor = _require_admin(request).provenance_slug
    decision = _decision_sha256(body.decision_sha256)
    reason = (body.reason or "").strip()
    if not reason:
        raise HTTPException(status_code=400, detail="reason required")
    note_ids = _clean_ids(body.note_ids)
    if not note_ids:
        raise HTTPException(status_code=400, detail="note_ids required")

    now = datetime.now(timezone.utc).isoformat()
    with transaction(immediate=True) as conn:
        conn.row_factory = sqlite3.Row
        _ensure_archive_events(conn)
        rows = _note_rows(conn, note_ids)
        known = load_successors()
        payloads = []
        for row in rows:
            prior = row["publication_state"]
            if prior == "archived":
                stored_prior = _stored_prior(conn, row["id"])
                if stored_prior in _LIVE_STATES and stored_prior != "archived":
                    prior = stored_prior
            payloads.append(
                {
                    "row": row,
                    "prior": prior,
                    "payload": {
                        "id": row["id"],
                        "title": row["title"],
                        "body": row["body"],
                        "category": row["category"],
                        "publication_state_before": prior,
                    },
                }
            )
        try:
            encrypted = [
                (item, encrypt_payload(item["payload"])) for item in payloads
            ]
        except ColdStoreError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        records = []
        map_rows = []
        for item, armored in encrypted:
            row = item["row"]
            records.append(
                {
                    "note_id": row["id"],
                    "archived_at": now,
                    "reason": reason,
                    "decision_sha256": decision,
                    "armored": armored,
                }
            )
            successor = _successor_for(conn, row, known, set(note_ids))
            if successor or _had_successor_info(row, known):
                map_rows.append(
                    {
                        "old_id": row["id"],
                        "successor": successor,
                        "op": "archive",
                        "reason": reason,
                        "decision_sha256": decision,
                    }
                )
            _record_archive_event(
                conn,
                note_id=row["id"],
                op="archive",
                publication_state=item["prior"],
                decision=decision,
                actor=actor,
                reason=reason,
                now=now,
            )
            conn.execute(
                """UPDATE notes
                      SET publication_state = 'archived', updated_at = ?
                    WHERE id = ?""",
                (now, row["id"]),
            )
        append_records(records)
        append_successors(map_rows)
    return {"archived": len(note_ids), "note_ids": note_ids}


@router.post("/notes/unarchive")
async def unarchive_notes(body: UnarchiveRequest, request: Request):
    """Restore publication_state from the archive audit. Admin only."""
    actor = _require_admin(request).provenance_slug
    decision = _decision_sha256(body.decision_sha256)
    note_ids = _clean_ids(body.note_ids)
    if not note_ids:
        raise HTTPException(status_code=400, detail="note_ids required")
    stored = latest_records(note_ids)
    for note_id in note_ids:
        if stored.get(note_id) is None:
            raise HTTPException(status_code=404, detail="cold store row not found")

    now = datetime.now(timezone.utc).isoformat()
    with transaction(immediate=True) as conn:
        conn.row_factory = sqlite3.Row
        _ensure_archive_events(conn)
        rows = {row["id"]: row for row in _note_rows(conn, note_ids)}
        restoring = []
        for note_id in note_ids:
            if rows[note_id]["publication_state"] != "archived":
                raise HTTPException(status_code=409, detail="note is not archived")
            prior = _stored_prior(conn, note_id)
            if prior not in _LIVE_STATES or prior == "archived":
                raise HTTPException(status_code=409, detail="archive event has no prior state")
            restoring.append((note_id, prior))
        for note_id, prior in restoring:
            conn.execute(
                """UPDATE notes
                      SET publication_state = ?, updated_at = ?
                    WHERE id = ?""",
                (prior, now, note_id),
            )
            _record_archive_event(
                conn,
                note_id=note_id,
                op="unarchive",
                publication_state=prior,
                decision=decision,
                actor=actor,
                reason=None,
                now=now,
            )
        append_successors(
            [
                {
                    "old_id": note_id,
                    "successor": None,
                    "op": "unarchive",
                    "reason": "restore",
                    "decision_sha256": decision,
                }
                for note_id, _prior in restoring
                if merge_successor(note_id) is None
            ]
        )
    return {"restored": len(restoring), "note_ids": note_ids}


class RedactSpan(BaseModel):
    start: int
    end: int
    rule: str
    value_sha256: str


# Closed audit codes. Free text belongs in ``detail`` and is never stored.
REASON_CODES = frozenset({"pasted-credential", "rotation", "reported-leak"})


class RedactRequest(BaseModel):
    note_id: str
    spans: List[RedactSpan]
    reason: str
    detail: Optional[str] = None


_REDACTION_TABLE = """
CREATE TABLE IF NOT EXISTS note_redactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    note_id TEXT NOT NULL,
    rule TEXT NOT NULL,
    value_sha256 TEXT NOT NULL,
    reason TEXT NOT NULL,
    redacted_at TEXT NOT NULL
)
"""
def _ensure_redaction_table(conn) -> None:
    conn.execute(_REDACTION_TABLE)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_note_redactions_note ON note_redactions(note_id)"
    )


def _row_value(row, name: str, index: int):
    if isinstance(row, sqlite3.Row):
        return row[name]
    return row[index]


def _drop_stale_embedding(conn, note_id: str) -> None:
    """Drop one embedding without DELETE on sqlite-vec 0.1.1.

    ``DELETE FROM vec_chunks_v2 WHERE note_id = ?`` raises ``unknown error``
    once a row is committed. Rebuild the virtual table without that note.
    A plain stand-in table still uses DELETE. A missing table is a no-op.
    """
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'vec_chunks_v2'"
    ).fetchone()
    if row is None:
        return
    create_sql = _row_value(row, "sql", 0)
    if not create_sql or "vec0" not in str(create_sql).lower():
        conn.execute("DELETE FROM vec_chunks_v2 WHERE note_id = ?", (note_id,))
        return
    present = conn.execute(
        "SELECT 1 FROM vec_chunks_v2 WHERE note_id = ? LIMIT 1",
        (note_id,),
    ).fetchone()
    if present is None:
        return
    kept = conn.execute(
        "SELECT note_id, embedding FROM vec_chunks_v2 WHERE note_id != ?",
        (note_id,),
    ).fetchall()
    conn.execute("DROP TABLE vec_chunks_v2")
    conn.execute(create_sql)
    conn.executemany(
        "INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)",
        [(_row_value(item, "note_id", 0), _row_value(item, "embedding", 1)) for item in kept],
    )



def _live_span_keys(body: str) -> set:
    """Current scanner hits. A redact span that is not in this set is stale."""
    return {(hit.start, hit.end, hit.rule) for hit in find_secrets(body)}


def _hash_matches(expected: str, actual: str) -> bool:
    left = (expected or "").strip().lower()
    right = actual.strip().lower()
    if len(left) != len(right) or not left:
        return False
    return hmac.compare_digest(left, right)


def _value_in_text(value: str, text: str) -> bool:
    """True when ``value`` appears in ``text``.

    Values of four or more characters match anywhere, so a pasted password is
    caught inside a sentence. A value made only of punctuation matches
    anywhere too, including when it is stuck to the previous word. A shorter
    word matches only as a whole word, so one letter does not reject a reason
    code that happens to contain it.
    """
    if not value or value not in text:
        return False
    if len(value) >= 4 or not any(ch.isalnum() for ch in value):
        return True
    return re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text) is not None


def _reason_quotes_secret(text: str, values: List[str]) -> bool:
    if find_secrets(text):
        return True
    return any(_value_in_text(value, text) for value in values)


def _redact_body(
    body: str, spans: List[RedactSpan], reason: str, detail: str
) -> Tuple[str, List[Tuple[str, str]]]:
    """Replace spans that still match the scanned bytes. Anything else is 409.

    Each span carries the ``value_sha256`` from the scan. The same offsets and
    rule with different bytes are a stale span. ``reason`` must be a known
    code. The code and the optional ``detail`` are scanned, and each redacted
    span's credential value (the assignment value, not the ``password:``
    label) is rejected if it appears in either. A hit is 400 and nothing is
    stored.
    """
    live = _live_span_keys(body)
    chosen: List[RedactSpan] = []
    for span in spans:
        key = (span.start, span.end, span.rule)
        if key not in live:
            raise HTTPException(status_code=409, detail="stale span")
        if span.start < 0 or span.end > len(body) or span.start >= span.end:
            raise HTTPException(status_code=409, detail="stale span")
        live.remove(key)
        chosen.append(span)
    values: List[str] = []
    audited: List[Tuple[RedactSpan, str]] = []
    for span in chosen:
        labeled = body[span.start:span.end]
        digest = hashlib.sha256(labeled.encode("utf-8")).hexdigest()
        if not _hash_matches(span.value_sha256, digest):
            raise HTTPException(status_code=409, detail="stale span")
        values.append(credential_value(body, span.start, span.end, span.rule))
        audited.append((span, digest))
    quoted = reason if not detail else f"{reason}\n{detail}"
    if _reason_quotes_secret(quoted, values):
        raise HTTPException(status_code=400, detail="reason contains a secret")
    if reason not in REASON_CODES:
        raise HTTPException(status_code=400, detail="reason must be a known code")
    new_body = body
    audits: List[Tuple[str, str]] = []
    for span, digest in sorted(audited, key=lambda item: item[0].start, reverse=True):
        audits.append((span.rule, digest))
        new_body = (
            new_body[:span.start]
            + f"[REDACTED:{span.rule}]"
            + new_body[span.end:]
        )
    audits.reverse()
    return new_body, audits


def _rewrite_chunks(conn, note_id: str, title: str, tags: str, new_body: str) -> None:
    """Replace FTS rows so search matches the redacted body and drops the old tokens."""
    rows = conn.execute(
        "SELECT title, tags FROM chunks WHERE note_id = ?",
        (note_id,),
    ).fetchall()
    conn.execute("DELETE FROM chunks WHERE note_id = ?", (note_id,))
    if not rows:
        conn.execute(
            "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
            (note_id, title, new_body, tags or "[]"),
        )
        return
    for item in rows:
        conn.execute(
            "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
            (note_id, item["title"], new_body, item["tags"]),
        )


@router.post("/notes/redact")
async def redact_notes(body: RedactRequest, request: Request):
    """Replace secret spans with a rule marker and store a hash-only audit row.

    Spans are offsets into the current body. A span that is no longer a hit
    from the scanner is stale: the write is refused and nothing is stored.
    The response never includes the span text.
    """
    from brain.auth_company import enforce_company_admin_here, require_admin

    enforce_company_admin_here()
    require_admin(request)
    reason = (body.reason or "").strip()
    detail = (body.detail or "").strip()
    if not reason:
        raise HTTPException(status_code=400, detail="reason required")
    if not body.spans:
        raise HTTPException(status_code=400, detail="spans required")

    now = datetime.now(timezone.utc).isoformat()
    with transaction(immediate=True) as conn:
        conn.row_factory = sqlite3.Row
        _ensure_redaction_table(conn)
        row = conn.execute(
            "SELECT id, title, body, tags FROM notes WHERE id = ?",
            (body.note_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="note not found")
        original = row["body"] or ""
        new_body, audits = _redact_body(original, body.spans, reason, detail)
        conn.execute(
            "UPDATE notes SET body = ?, updated_at = ? WHERE id = ?",
            (new_body, now, body.note_id),
        )
        _rewrite_chunks(conn, body.note_id, row["title"], row["tags"], new_body)
        _drop_stale_embedding(conn, body.note_id)
        for rule, digest in audits:
            conn.execute(
                """INSERT INTO note_redactions
                     (note_id, rule, value_sha256, reason, redacted_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (body.note_id, rule, digest, reason, now),
            )
    return {"note_id": body.note_id, "redacted": len(audits)}


class GraduateRequest(BaseModel):
    enforced_by: str
    reason: Optional[str] = None
    reviewed_by: Optional[str] = None


def _require_graduate_access(request: Request) -> None:
    from brain.auth_company import (
        company_vault_enabled,
        enforce_company_admin_here,
        extract_bearer,
        require_admin,
        secrets_equal,
    )

    if company_vault_enabled():
        enforce_company_admin_here()
        require_admin(request)
        return
    expected = (
        os.environ.get("VAULT_API_TOKEN")
        or os.environ.get("NEURAL_VAULT_API_TOKEN")
        or ""
    ).strip()
    if expected:
        provided = extract_bearer(request.headers.get("authorization"))
        if not provided or not secrets_equal(provided, expected):
            raise HTTPException(status_code=401, detail="unauthorized")


def _parse_note_tags(raw) -> List[str]:
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, str)]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return []
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, str)]
    return []


@graduate_router.post("/notes/{note_id}/graduate")
async def graduate_note(note_id: str, body: GraduateRequest, request: Request):
    """Graduate a note into enforcement, hiding it from active recall reads."""
    _require_graduate_access(request)
    enforced_by = (body.enforced_by or "").strip()
    if not enforced_by:
        raise HTTPException(status_code=400, detail="enforced_by required")

    now = datetime.now(timezone.utc).isoformat()
    reason = (body.reason or "").strip() or f"graduated:{enforced_by}"
    reviewed_by = (body.reviewed_by or "").strip()

    with transaction(immediate=True) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="note not found")

        cols = {
            r[1] for r in conn.execute("PRAGMA table_info(notes)").fetchall()
        }
        existing_tags = _parse_note_tags(row["tags"] if "tags" in cols else "[]")
        required_tags = ("lifecycle:graduated", f"enforced_by:{enforced_by}")
        has_all_required = all(tag in existing_tags for tag in required_tags)
        tags = list(existing_tags)
        for tag in required_tags:
            if tag not in tags:
                tags.append(tag)
        tags_json = json.dumps(tags)

        existing_retracted = row["retracted_at"] if "retracted_at" in cols else None
        has_retracted_at = bool(
            existing_retracted.strip()
            if isinstance(existing_retracted, str)
            else existing_retracted
        )

        # Identical replay on an already-graduated, already-retracted note:
        # return persisted values cleanly without mutating timestamps or reasons.
        if has_all_required and has_retracted_at:
            return {
                "id": note_id,
                "status": "graduated",
                "enforced_by": enforced_by,
                "retracted_at": existing_retracted,
            }

        retracted_at = existing_retracted if has_retracted_at else now

        sets = ["tags = ?", "updated_at = ?"]
        params: list = [tags_json, now]
        if not has_retracted_at:
            if "retracted_at" in cols:
                sets.append("retracted_at = ?")
                params.append(retracted_at)
            if "retract_reason" in cols:
                sets.append("retract_reason = ?")
                params.append(reason)
            if "retraction_reason" in cols:
                sets.append("retraction_reason = ?")
                params.append(reason)
        if "reviewed_at" in cols:
            sets.append("reviewed_at = ?")
            params.append(now)
        if "reviewed_by" in cols and reviewed_by:
            sets.append("reviewed_by = ?")
            params.append(reviewed_by)

        if "review_status" in cols:
            try:
                conn.execute(
                    f"UPDATE notes SET {', '.join(sets + ['review_status = ?'])} WHERE id = ?",
                    tuple(params + ["graduated", note_id]),
                )
            except sqlite3.IntegrityError:
                conn.execute(
                    f"UPDATE notes SET {', '.join(sets)} WHERE id = ?",
                    tuple(params + [note_id]),
                )
        else:
            conn.execute(
                f"UPDATE notes SET {', '.join(sets)} WHERE id = ?",
                tuple(params + [note_id]),
            )

    return {
        "id": note_id,
        "status": "graduated",
        "enforced_by": enforced_by,
        "retracted_at": retracted_at,
    }
