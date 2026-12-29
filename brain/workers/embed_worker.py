# brain/workers/embed_worker.py
"""Self-healing embedding catch-up.

Scans for notes that exist in `notes` but have no row in `vec_chunks_v2`
and embeds them in bounded batches. Catches:

- Notes ingested by paths that bypass embedding (legacy tools, manual
  inserts, migrations).
- Notes whose embedding INSERT failed mid-transaction.
- Schema rebuilds: when vec_chunks_v2 is empty after a fresh boot, the
  worker drains it back to full coverage instead of needing the one-shot
  scripts/backfill_embeddings.py.

EMBED_WORKER_BATCH limits the CPU cost of processing a backlog. The worker
respects watermarks and waits EMBED_WORKER_INTERVAL_SEC between passes.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
from datetime import datetime, timezone

from brain.database import read_query, transaction
from brain.utils.vector_eligibility import (
    valid_embedding_sql,
    compute_note_content_sha256,
    eligibility_where_clause,
    is_live_note_stale_or_ineligible,
    run_with_eligibility_columns,
)

logger = logging.getLogger("embed")

EMBED_WORKER_BATCH = int(os.environ.get("EMBED_WORKER_BATCH", "100"))
EMBED_WORKER_INTERVAL_SEC = int(os.environ.get("EMBED_WORKER_INTERVAL_SEC", str(15 * 60)))


def _read_live_note(conn, note_id: str) -> dict | None:
    """Re-read a note inside BEGIN IMMEDIATE with older-schema column fallback."""
    def _query(cols: tuple[str, ...]):
        col_set = set(cols)
        select_cols = [
            "title",
            "body",
            "COALESCE(is_cluster, 0) AS is_cluster"
            if "is_cluster" in col_set
            else "0 AS is_cluster",
            "retracted_at" if "retracted_at" in col_set else "NULL AS retracted_at",
            "COALESCE(review_status, 'approved') AS review_status"
            if "review_status" in col_set
            else "'approved' AS review_status",
        ]
        return conn.execute(
            f"SELECT {', '.join(select_cols)} FROM notes WHERE id = ?",
            (note_id,),
        ).fetchone()

    row = run_with_eligibility_columns(_query)
    if row is None:
        return None
    if hasattr(row, "keys"):
        return dict(row)
    return {
        "title": row[0],
        "body": row[1],
        "is_cluster": row[2],
        "retracted_at": row[3],
        "review_status": row[4],
    }


def _insert_vec_if_absent(conn, note_id: str, vec: list[float]) -> bool:
    """Insert a vector row only if `note_id` is absent; return True iff inserted.

    Uses an explicit presence check plus plain `INSERT` inside `BEGIN IMMEDIATE`
    rather than `INSERT OR IGNORE`, avoiding sqlite-vec `vec0` conflict-clause
    incompatibilities and preventing duplicate rows on non-PK fallback tables.
    """
    valid_embedding = valid_embedding_sql("embedding")
    usable = conn.execute(
        f"SELECT 1 FROM vec_chunks_v2 WHERE note_id = ? AND {valid_embedding} LIMIT 1",
        (note_id,),
    ).fetchone()
    if usable is not None:
        return False
    existing = conn.execute(
        "SELECT 1 FROM vec_chunks_v2 WHERE note_id = ? LIMIT 1",
        (note_id,),
    ).fetchone()
    if existing is not None:
        # A plain fallback table may have a NULL, malformed, wrong-dimension,
        # or otherwise unusable row. Repair damaged rows in place under this
        # transaction instead of hitting its primary key. Any valid sibling
        # already returned above, so a concurrent valid replacement is kept.
        return conn.execute(
            f"UPDATE vec_chunks_v2 SET embedding = ? WHERE note_id = ? AND NOT ({valid_embedding})",
            (json.dumps(vec), note_id),
        ).rowcount > 0
    try:
        cur = conn.execute(
            "INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)",
            (note_id, json.dumps(vec)),
        )
    except sqlite3.IntegrityError as exc:
        msg = str(exc).lower()
        if "unique" in msg or "primary key" in msg or "already exists" in msg:
            return False
        raise
    if cur.rowcount == 0:
        return False
    if cur.rowcount is not None and cur.rowcount > 0:
        return True
    # Virtual-table drivers can report rowcount == -1 on INSERT. Since absence
    # was verified inside BEGIN IMMEDIATE, presence now confirms a real insert.
    return (
        conn.execute(
            "SELECT 1 FROM vec_chunks_v2 WHERE note_id = ? LIMIT 1",
            (note_id,),
        ).fetchone()
        is not None
    )


def _missing_count() -> int:
    def _query(cols: tuple[str, ...]):
        where = eligibility_where_clause("n", columns=cols)
        valid_embedding = valid_embedding_sql("v.embedding")
        return read_query(
            f"""SELECT COUNT(*) AS c FROM notes n
               WHERE NOT EXISTS (
                   SELECT 1 FROM vec_chunks_v2 v
                   WHERE v.note_id = n.id AND ({valid_embedding})
                 )
                 AND {where}"""
        )

    rows = run_with_eligibility_columns(_query)
    return int(rows[0]["c"]) if rows else 0


def _missing_batch(limit: int):
    """Newest-first: typical use case is catching up just-ingested notes
    that bypassed the embedding path."""
    def _query(cols: tuple[str, ...]):
        where = eligibility_where_clause("n", columns=cols)
        valid_embedding = valid_embedding_sql("v.embedding")
        return read_query(
            f"""SELECT n.id, n.title, n.body
               FROM notes n
               WHERE NOT EXISTS (
                   SELECT 1 FROM vec_chunks_v2 v
                   WHERE v.note_id = n.id AND ({valid_embedding})
                 )
                 AND {where}
               ORDER BY n.created_at DESC
               LIMIT ?""",
            (limit,),
        )

    return run_with_eligibility_columns(_query)


async def run_embed_pass() -> dict:
    """One pass: embed up to EMBED_WORKER_BATCH missing eligible notes.

    Computes embeddings off-loop before entering short `BEGIN IMMEDIATE` write
    transactions, re-verifies live note eligibility and content hash at commit
    time, and counts only genuine new inserts.
    """
    from brain.utils.embeddings import build_embed_text, embed

    rows = _missing_batch(EMBED_WORKER_BATCH)
    if not rows:
        return {"embedded": 0, "failed": 0, "missing_remaining": 0}

    inserted = 0
    failed = 0
    for r in rows:
        note_id = r["id"]
        title = r["title"] or ""
        body = r["body"] or ""
        expected_sha = compute_note_content_sha256(title, body)
        try:
            vec = await asyncio.to_thread(embed, build_embed_text(title, body))
            await asyncio.sleep(0)
        except Exception as e:
            failed += 1
            logger.warning("embed failed for %s: %s", note_id, e)
            continue
        try:
            with transaction(immediate=True) as conn:
                live = _read_live_note(conn, note_id)
                if is_live_note_stale_or_ineligible(live, expected_sha):
                    logger.debug("discarding stale or ineligible embed for %s", note_id)
                    continue
                if _insert_vec_if_absent(conn, note_id, vec):
                    inserted += 1
        except Exception as e:
            failed += 1
            logger.warning("vec insert failed for %s: %s", note_id, e)

    remaining = _missing_count()
    return {"embedded": inserted, "failed": failed, "missing_remaining": remaining}


def _pass_interval(result: dict) -> int:
    """Speed up bounded batches only while the worker is making progress."""
    remaining = result.get("missing_remaining", 0) + result.get("chunks_remaining", 0)
    progress = result.get("embedded", 0) + result.get("chunked_notes", 0)
    if remaining > 0 and progress > 0 and not result.get("failed") and not result.get("chunks_failed"):
        return min(60, EMBED_WORKER_INTERVAL_SEC)
    return EMBED_WORKER_INTERVAL_SEC


async def embed_loop() -> None:
    """Long-running loop. P12: catches up missing embeddings on a slow
    cadence. The default 15-min interval keeps CPU pressure light;
    EMBED_WORKER_BATCH=100 caps wall-time to a few seconds per pass."""
    from brain.workers._boot import wait_for_health_bind
    from brain.workers._state_helper import get_watermark, save_watermark
    await wait_for_health_bind()
    interval = EMBED_WORKER_INTERVAL_SEC
    while True:
        last = get_watermark("embed_worker")
        due = (
            last is None
            or (datetime.now(timezone.utc) - last).total_seconds() >= interval
        )
        if due:
            try:
                result = await run_embed_pass()
                save_watermark("embed_worker", payload=result)
                interval = _pass_interval(result)
                if result.get("embedded", 0) or result.get("missing_remaining", 0):
                    logger.info(
                        "embed pass: +%d (%d remaining)",
                        result.get("embedded", 0),
                        result.get("missing_remaining", 0),
                    )
            except Exception:
                interval = EMBED_WORKER_INTERVAL_SEC
                logger.exception("embed pass failed")
        await asyncio.sleep(max(1, min(interval, 60)))
