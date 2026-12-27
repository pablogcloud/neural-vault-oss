# brain/utils/ingest_hygiene.py
"""Ingest junk filtering, write-time near-dedup, and cold retirement.

Fail-open by design: a missing sqlite-vec extension or a missing
optional column must never block ingest or crash a caller.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any

from brain.note_writes import update_tagged_note

logger = logging.getLogger("ingest_hygiene")

# Discard boilerplate that carries no reusable knowledge.
JUNK_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "any_work_session_passed_stub",
        re.compile(
            r"^\s*\[work\]\s*Session used .+\.\s*Errors:\s*none\.\s*Grade:\s*passed\.",
            re.MULTILINE,
        ),
    ),
    (
        "reminder_decision_error",
        re.compile(r"^\s*\[(?:error|mistake|gap)\]\s*submit_reminder_decision\s+failed", re.MULTILINE | re.IGNORECASE),
    ),
    (
        "leaked_t3_instructions",
        re.compile(
            r"<t3_code(?:_orchestration)?_instructions>|<runtime_info>In case you're asked: you are running in T3 Code"
        ),
    ),
    (
        "leaked_t3_system_notice",
        re.compile(
            r"^\s*\[(?:mistake|gap|error|work)\]\s*\[T3 Code:\s*(?:scheduled task|the agent in T3 thread)",
            re.MULTILINE,
        ),
    ),
    (
        "leaked_delegated_task_header",
        re.compile(
            r"^\s*\[(?:mistake|gap|error|work)\]\s*Delegated task node:delegated-task:",
            re.MULTILINE,
        ),
    ),
    (
        "leaked_next_msg_predictor",
        re.compile(
            r"Predict the next message the user will send in this conversation"
        ),
    ),
    (
        "leaked_reviewer_prompt",
        re.compile(
            r"Act as the review sub-agent for this task|You are an adversarial reviewer\.\s*Your job is to REFUTE"
        ),
    ),
    (
        "raw_html_doctype_scrape",
        re.compile(r"\A\s*<!DOCTYPE html>", re.IGNORECASE),
    ),
)

_TINY_EXEMPT_CATEGORIES = frozenset({"entity", "axis", "subject", "cluster"})

DURABLE_CATEGORIES = frozenset(
    {"preference", "lesson", "solution", "procedure", "decision", "entity", "skill"}
)

TYPED_LINK_RELATIONS = ("solution_to", "superseded_by", "contradicts", "applies_to", "anchors")

# Column order when rights_key is a plain tuple of scalar values.
RIGHTS_COLUMNS = ("sensitivity", "division", "owner", "publication_state")


def match_junk_rule(
    title: str,
    body: str,
    category: str = "",
    *,
    note_id: str | None = None,
) -> str | None:
    """Return the junk rule name that matches, or None for real content.

    Checks ``title`` plus the first 600 characters of ``body``. Hub notes
    (id starting with ``hub_``) never match.
    """
    effective_id = note_id or ""
    if effective_id.startswith("hub_") or (title or "").startswith("hub_"):
        return None
    text_title = title or ""
    text_body = body or ""
    haystack = f"{text_title}\n{text_body[:600]}"
    for name, pattern in JUNK_RULES:
        if name == "raw_html_doctype_scrape":
            if pattern.match(text_title) or pattern.match(text_body):
                return name
            continue
        if pattern.search(haystack):
            return name
    if len(text_body.strip()) < 25 and (category or "") not in _TINY_EXEMPT_CATEGORIES:
        return "empty_or_tiny_stub"
    return None


def _row_to_dict(row: Any, cursor_description=None) -> dict:
    if row is None:
        return {}
    if isinstance(row, dict):
        return dict(row)
    if isinstance(row, sqlite3.Row):
        return dict(row)
    # Tuple row: caller may pass description via a second query; fall back
    # to positional handling in callers that know the column order.
    return {"_tuple": tuple(row)}


def _note_columns(conn) -> set[str]:
    try:
        rows = conn.execute("PRAGMA table_info(notes)").fetchall()
    except Exception:  # noqa: BLE001
        return set()
    cols: set[str] = set()
    for r in rows:
        try:
            cols.add(r[1])
        except Exception:  # noqa: BLE001
            try:
                cols.add(dict(r)["name"])
            except Exception:  # noqa: BLE001
                continue
    return cols


def _table_exists(conn, name: str) -> bool:
    try:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name = ?",
            (name,),
        ).fetchone()
        return row is not None
    except Exception:  # noqa: BLE001
        return False


def _parse_tags(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [t for t in raw if isinstance(t, str)]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except Exception:  # noqa: BLE001
            return [text]
        if isinstance(parsed, list):
            return [t for t in parsed if isinstance(t, str)]
        return []
    return []


def _rights_expectations(rights_key) -> list[tuple[str, Any]]:
    """Normalise the flexible rights_key shapes to (column, value) pairs."""
    if rights_key is None:
        return []
    if isinstance(rights_key, dict):
        return [(str(k), v) for k, v in rights_key.items()]
    if isinstance(rights_key, (list, tuple)):
        items = list(rights_key)
        # Sequence of (column, value) pairs.
        if items and all(
            isinstance(it, (list, tuple)) and len(it) == 2 and isinstance(it[0], str)
            for it in items
        ):
            return [(str(k), v) for k, v in items]
        # Plain scalar tuple in RIGHTS_COLUMNS order.
        return [
            (RIGHTS_COLUMNS[i], v) for i, v in enumerate(items) if i < len(RIGHTS_COLUMNS)
        ]
    return []


def _normalize_rights_val(col: str, val: Any) -> Any:
    if col in ("project_ids", "reader_grants"):
        if val is None or val == "":
            return ()
        if isinstance(val, str):
            try:
                parsed = json.loads(val)
            except Exception:  # noqa: BLE001
                return (val,)
            if isinstance(parsed, list):
                return tuple(sorted(str(x) for x in parsed))
            return (str(parsed),)
        if isinstance(val, (list, tuple, set)):
            return tuple(sorted(str(x) for x in val))
        return (str(val),)
    return val


def _bodies_near_identical(incoming_body: str, existing_body: str) -> bool:
    """Confirm full bodies match closely so truncated-prefix embeddings cannot
    collapse two captures that share an opening but end with distinct details.
    """
    a = re.sub(r"\s+", " ", (incoming_body or "").strip().lower())
    b = re.sub(r"\s+", " ", (existing_body or "").strip().lower())
    if a == b:
        return True
    if not a or not b:
        return False
    # If the incoming note is significantly longer than canonical, keep it distinct.
    if len(a) > len(b) * 1.25:
        return False
    toks_a = set(re.findall(r"\w+", a))
    toks_b = set(re.findall(r"\w+", b))
    if not toks_a or not toks_b:
        return False
    union = toks_a | toks_b
    return (len(toks_a & toks_b) / len(union)) >= 0.65


def find_write_time_duplicate(
    conn,
    embedding,
    category: str,
    *,
    threshold: float = 0.94,
    rights_key: tuple | None = None,
    strict_rights: bool = False,
    body: str | None = None,
) -> dict | None:
    """Find a near-duplicate active note in the same category, or None.

    Fails open to None when sqlite-vec is unavailable. When ``strict_rights``
    is True (company vault), every expected isolation column must exist on
    ``notes`` and match canonically; missing columns fail closed (skip dedup).
    """
    if conn is None or embedding is None:
        return None
    try:
        from brain.utils.vec_knn import vec_knn

        rows = vec_knn(conn, embedding, k=5)
    except Exception as exc:  # noqa: BLE001 - fail open
        logger.debug("write-time dedup vec_knn unavailable: %s", exc)
        return None
    if not rows:
        return None

    expectations = _rights_expectations(rights_key)
    columns = _note_columns(conn)
    if strict_rights and expectations:
        if not columns or any(col not in columns for col, _ in expectations):
            return None

    for row in rows:
        try:
            candidate_id = row[0]
            distance = float(row[1])
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(candidate_id, str) or candidate_id.startswith("hub_"):
            continue
        cosine = 1.0 - (distance * distance) / 2.0
        if cosine < threshold:
            continue
        try:
            note_row = conn.execute(
                "SELECT * FROM notes WHERE id = ?", (candidate_id,)
            ).fetchone()
        except Exception as exc:  # noqa: BLE001
            logger.debug("write-time dedup note lookup failed: %s", exc)
            continue
        if note_row is None:
            continue
        note = _row_to_dict(note_row)
        if "_tuple" in note:
            continue
        if note.get("retracted_at") is not None:
            continue
        if columns and "is_cluster" in columns and note.get("is_cluster"):
            continue
        if (note.get("category") or "") != category:
            continue
        if body is not None and not _bodies_near_identical(body, str(note.get("body") or "")):
            continue
        # Rights isolation: when strict_rights is True every expected column
        # was verified present above; otherwise compare columns present on DB.
        matched = True
        for col, expected in expectations:
            if columns and col not in columns:
                if strict_rights:
                    matched = False
                    break
                continue
            if _normalize_rights_val(col, note.get(col)) != _normalize_rights_val(col, expected):
                matched = False
                break
        if not matched:
            continue
        strength = note.get("strength")
        return {
            "id": candidate_id,
            "cosine": cosine,
            "strength": float(strength) if strength is not None else None,
            "tags": _parse_tags(note.get("tags")),
        }
    return None


def consolidate_into_canonical(
    conn,
    canonical_id: str,
    *,
    now: str,
    new_tags: list[str] | None = None,
    provenance: str | None = None,
) -> None:
    """Bump canonical strength and merge tags. Never removes notes."""
    if conn is None or not canonical_id:
        return
    row = conn.execute("SELECT * FROM notes WHERE id = ?", (canonical_id,)).fetchone()
    if row is None:
        return
    note = _row_to_dict(row)
    if "_tuple" in note:
        return
    tags = _parse_tags(note.get("tags"))
    merged = list(tags)
    for tag in new_tags or []:
        if isinstance(tag, str) and tag and tag not in merged:
            merged.append(tag)
    if provenance:
        existing_prov = note.get("provenance")
        confirmed_tag = f"confirmed_by:{provenance}"
        if existing_prov != provenance and confirmed_tag not in merged:
            merged.append(confirmed_tag)
    update_tagged_note(conn, canonical_id, merged, now, reinforce=True)


def _find_retire_candidates(conn, *, artifact_days: int, handoff_days: int, limit: int) -> dict:
    has_links = _table_exists(conn, "links")
    has_recall = _table_exists(conn, "recall_ledger")
    typed_placeholders = ", ".join("?" for _ in TYPED_LINK_RELATIONS)

    recalled_ids: set[str] = set()
    if has_recall:
        try:
            for r in conn.execute("SELECT matched_ids FROM recall_ledger WHERE matched_ids IS NOT NULL").fetchall():
                raw_ids = r[0] if not isinstance(r, dict) else r.get("matched_ids")
                recalled_ids.update(_parse_tags(raw_ids))
        except Exception as exc:  # noqa: BLE001
            logger.debug("recall_ledger scan skipped: %s", exc)

    artifact_sql = """
        SELECT n.id, n.category, n.tags, n.created_at
          FROM notes n
         WHERE n.category = 'artifact'
           AND n.retracted_at IS NULL
           AND julianday('now') - julianday(n.created_at) >= ?
    """
    artifact_params: list[Any] = [artifact_days]
    if has_links:
        artifact_sql += f"""
           AND NOT EXISTS (
                 SELECT 1 FROM links l
                  WHERE l.relation IN ({typed_placeholders})
                    AND (l.source_id = n.id OR l.target_id = n.id))
        """
        artifact_params.extend(TYPED_LINK_RELATIONS)
    artifact_sql += " ORDER BY n.created_at ASC"

    handoff_sql = """
        SELECT n.id, n.category, n.tags, n.created_at
          FROM notes n
         WHERE n.category = 'handoff'
           AND n.retracted_at IS NULL
           AND (
                 (n.valid_until IS NOT NULL AND date(n.valid_until) < date('now'))
                 OR julianday('now') - julianday(n.created_at) >= ?
               )
         ORDER BY n.created_at ASC LIMIT ?
    """
    handoff_params: list[Any] = [handoff_days, limit]

    def _run(sql, params):
        try:
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            # Optional columns/tables absent on a minimal DB: fail open.
            logger.debug("retire candidate query skipped: %s", exc)
            return []
        out = []
        for r in rows:
            d = _row_to_dict(r)
            if "_tuple" in d:
                continue
            if d.get("category") in DURABLE_CATEGORIES:
                continue
            if str(d.get("id") or "").startswith("hub_"):
                continue
            out.append(d)
        return out

    artifacts = [
        d for d in _run(artifact_sql, artifact_params) if d.get("id") not in recalled_ids
    ][:limit]
    handoffs = _run(handoff_sql, handoff_params)
    return {"artifacts": artifacts, "handoffs": handoffs}


def retire_cold_notes(
    conn=None,
    *,
    dry_run: bool = True,
    artifact_days: int = 60,
    handoff_days: int = 14,
    limit: int = 500,
) -> dict:
    """Tombstone cold artifacts and expired handoffs. Never hard-deletes.

    Returns a summary dict with candidate ids and counts. In dry-run
    mode nothing is written.
    """
    now = datetime.now(timezone.utc).isoformat()

    if conn is not None:
        found = _find_retire_candidates(
            conn, artifact_days=artifact_days, handoff_days=handoff_days, limit=limit
        )
        artifact_ids = [r["id"] for r in found["artifacts"]]
        handoff_ids = [r["id"] for r in found["handoffs"]]
        retired = 0
        if not dry_run:
            for row in found["artifacts"]:
                _apply_retire(conn, row, now, "retire:cold-artifact")
                retired += 1
            for row in found["handoffs"]:
                _apply_retire(conn, row, now, "retire:expired-handoff")
                retired += 1
        return {
            "dry_run": dry_run,
            "cold_artifacts": len(artifact_ids),
            "expired_handoffs": len(handoff_ids),
            "candidates": len(artifact_ids) + len(handoff_ids),
            "retired": retired,
            "artifact_ids": artifact_ids,
            "handoff_ids": handoff_ids,
            "ids": artifact_ids + handoff_ids,
        }

    # No caller connection: read via the shared handle, write via the
    # guarded transaction helper so swap checks still apply.
    from brain import database as DB

    read_conn = DB.get_connection()
    found = _find_retire_candidates(
        read_conn, artifact_days=artifact_days, handoff_days=handoff_days, limit=limit
    )
    artifact_ids = [r["id"] for r in found["artifacts"]]
    handoff_ids = [r["id"] for r in found["handoffs"]]
    retired = 0
    if not dry_run:
        with DB.transaction(immediate=True) as wconn:
            # Re-check inside the write transaction.
            fresh = _find_retire_candidates(
                wconn, artifact_days=artifact_days, handoff_days=handoff_days, limit=limit
            )
            retired_ids: list[str] = []
            for row in fresh["artifacts"]:
                _apply_retire(wconn, row, now, "retire:cold-artifact", purge_indexes=False)
                retired_ids.append(row["id"])
                retired += 1
            for row in fresh["handoffs"]:
                _apply_retire(wconn, row, now, "retire:expired-handoff", purge_indexes=False)
                retired_ids.append(row["id"])
                retired += 1
            if retired_ids:
                purge_index_rows_for_ids(wconn, retired_ids)
            artifact_ids = [r["id"] for r in fresh["artifacts"]]
            handoff_ids = [r["id"] for r in fresh["handoffs"]]
    return {
        "dry_run": dry_run,
        "cold_artifacts": len(artifact_ids),
        "expired_handoffs": len(handoff_ids),
        "candidates": len(artifact_ids) + len(handoff_ids),
        "retired": retired,
        "artifact_ids": artifact_ids,
        "handoff_ids": handoff_ids,
        "ids": artifact_ids + handoff_ids,
    }


def _delete_vec_rows(conn, exclude_ids: set[str]) -> int:
    """Remove ``exclude_ids`` from ``vec_chunks_v2``.

    Tries direct single-key DELETE first (works on standard tables and newer
    sqlite-vec). On sqlite-vec 0.1.1, ``DELETE`` on a ``vec0`` table with a
    ``TEXT primary key`` raises ``OperationalError: unknown error``; when that
    happens, atomically rebuilds ``vec_chunks_v2`` from the exact stored DDL
    keeping only surviving rows.
    """
    if not exclude_ids or not _table_exists(conn, "vec_chunks_v2"):
        return 0
    try:
        deleted = 0
        for nid in exclude_ids:
            deleted += conn.execute(
                "DELETE FROM vec_chunks_v2 WHERE note_id = ?", (nid,)
            ).rowcount
        return deleted
    except sqlite3.OperationalError:
        pass

    # Fallback for sqlite-vec 0.1.1 vec0 TEXT-PK delete bug: atomic rebuild.
    meta = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'vec_chunks_v2'"
    ).fetchone()
    ddl = meta[0] if meta and meta[0] else None
    if not ddl or "vec0" not in ddl.lower():
        return 0
    try:
        all_rows = conn.execute("SELECT note_id, embedding FROM vec_chunks_v2").fetchall()
    except sqlite3.OperationalError as exc:
        logger.debug("vec_chunks_v2 rebuild read failed: %s", exc)
        return 0
    kept = [(r[0], r[1]) for r in all_rows if r[0] not in exclude_ids]
    removed = len(all_rows) - len(kept)
    if removed <= 0:
        return 0
    conn.execute("DROP TABLE vec_chunks_v2")
    conn.execute(ddl)
    if kept:
        conn.executemany(
            "INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)", kept
        )
    return removed


def purge_index_rows_for_ids(conn, note_ids: list[str] | tuple[str, ...]) -> dict:
    """Remove derived search index rows (chunks, vec_chunks_v2) for retracted IDs.

    Never touches the `notes` table (tombstones stay intact for audit/recovery).
    Uses rowid lookup for FTS5 `chunks` so bulk purges scan `chunks` once per
    batch instead of once per note ID.
    """
    ids = [str(nid) for nid in (note_ids or []) if nid]
    if not ids:
        return {"chunks_deleted": 0, "vectors_deleted": 0}
    chunks_deleted = 0
    if _table_exists(conn, "chunks"):
        for start in range(0, len(ids), 200):
            batch = ids[start : start + 200]
            ph = ",".join("?" for _ in batch)
            try:
                rowids = [
                    r[0]
                    for r in conn.execute(
                        f"SELECT rowid FROM chunks WHERE note_id IN ({ph})", batch
                    ).fetchall()
                ]
                if rowids:
                    rph = ",".join("?" for _ in rowids)
                    chunks_deleted += conn.execute(
                        f"DELETE FROM chunks WHERE rowid IN ({rph})", rowids
                    ).rowcount
            except sqlite3.OperationalError as exc:
                logger.debug("chunks purge skipped: %s", exc)
    vectors_deleted = _delete_vec_rows(conn, set(ids))
    return {"chunks_deleted": chunks_deleted, "vectors_deleted": vectors_deleted}


def purge_retracted_index_rows(conn, *, batch_size: int = 500) -> dict:
    """Purge derived FTS5/vector rows for all notes with retracted_at IS NOT NULL."""
    cols = _note_columns(conn)
    if "retracted_at" not in cols:
        return {"retracted_notes": 0, "chunks_deleted": 0, "vectors_deleted": 0}
    retracted_ids = [
        r[0]
        for r in conn.execute(
            "SELECT id FROM notes WHERE retracted_at IS NOT NULL"
        ).fetchall()
    ]
    if not retracted_ids:
        return {"retracted_notes": 0, "chunks_deleted": 0, "vectors_deleted": 0}
    total_chunks = 0
    retracted_set = set(retracted_ids)
    if _table_exists(conn, "chunks"):
        try:
            dead_rowids = [
                r[0]
                for r in conn.execute("SELECT rowid, note_id FROM chunks").fetchall()
                if r[1] in retracted_set
            ]
            for start in range(0, len(dead_rowids), batch_size):
                batch = dead_rowids[start : start + batch_size]
                ph = ",".join("?" for _ in batch)
                with conn:
                    total_chunks += conn.execute(
                        f"DELETE FROM chunks WHERE rowid IN ({ph})", batch
                    ).rowcount
        except sqlite3.OperationalError as exc:
            logger.debug("bulk chunks purge skipped: %s", exc)
    with conn:
        total_vecs = _delete_vec_rows(conn, retracted_set)
    return {
        "retracted_notes": len(retracted_ids),
        "chunks_deleted": total_chunks,
        "vectors_deleted": total_vecs,
    }


def _apply_retire(
    conn, row: dict, now: str, retire_tag: str, *, purge_indexes: bool = True
) -> None:
    tags = _parse_tags(row.get("tags"))
    if retire_tag not in tags:
        tags.append(retire_tag)
    update_tagged_note(conn, row["id"], tags, now, retracted_at=now, active_only=True)
    if purge_indexes:
        purge_index_rows_for_ids(conn, [row["id"]])
