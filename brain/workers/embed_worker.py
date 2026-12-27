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
from datetime import datetime, timezone

from brain.database import read_query, write_query

logger = logging.getLogger("embed")

EMBED_WORKER_BATCH = int(os.environ.get("EMBED_WORKER_BATCH", "100"))
EMBED_WORKER_INTERVAL_SEC = int(os.environ.get("EMBED_WORKER_INTERVAL_SEC", str(15 * 60)))


def _missing_count() -> int:
    rows = read_query(
        """SELECT COUNT(*) AS c FROM notes n
           LEFT JOIN vec_chunks_v2 v ON v.note_id = n.id
           WHERE v.note_id IS NULL
             AND COALESCE(n.is_cluster, 0) = 0
             AND n.retracted_at IS NULL"""
    )
    return rows[0]["c"] if rows else 0


def _missing_batch(limit: int):
    """Newest-first: typical use case is catching up just-ingested notes
    that bypassed the embedding path."""
    return read_query(
        """SELECT n.id, n.title, n.body
           FROM notes n
           LEFT JOIN vec_chunks_v2 v ON v.note_id = n.id
           WHERE v.note_id IS NULL
             AND COALESCE(n.is_cluster, 0) = 0
             AND n.retracted_at IS NULL
           ORDER BY n.created_at DESC
           LIMIT ?""",
        (limit,),
    )


async def run_embed_pass() -> dict:
    """One pass: embed up to EMBED_WORKER_BATCH missing notes.

    Returns a small dict suitable for worker_state.last_success_payload.
    """
    from brain.utils.embeddings import build_embed_text, embed
    rows = _missing_batch(EMBED_WORKER_BATCH)
    if not rows:
        return {"embedded": 0, "missing_remaining": 0}

    inserted = 0
    failed = 0
    for r in rows:
        try:
            vec = await asyncio.to_thread(embed, build_embed_text(r["title"], r["body"]))
            await asyncio.sleep(0)
        except Exception as e:
            failed += 1
            logger.warning("embed failed for %s: %s", r["id"], e)
            continue
        try:
            write_query(
                "INSERT OR IGNORE INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)",
                (r["id"], json.dumps(vec)),
            )
            inserted += 1
        except Exception as e:
            failed += 1
            logger.warning("vec insert failed for %s: %s", r["id"], e)

    remaining = _missing_count()
    return {"embedded": inserted, "failed": failed, "missing_remaining": remaining}


async def embed_loop() -> None:
    """Long-running loop. P12: catches up missing embeddings on a slow
    cadence. The default 15-min interval keeps CPU pressure light;
    EMBED_WORKER_BATCH=100 caps wall-time to a few seconds per pass."""
    from brain.workers._boot import wait_for_health_bind
    from brain.workers._state_helper import get_watermark, save_watermark
    await wait_for_health_bind()
    while True:
        last = get_watermark("embed_worker")
        due = (
            last is None
            or (datetime.now(timezone.utc) - last).total_seconds() >= EMBED_WORKER_INTERVAL_SEC
        )
        if due:
            try:
                result = await run_embed_pass()
                save_watermark("embed_worker", payload=result)
                if result.get("embedded", 0) or result.get("missing_remaining", 0):
                    logger.info(
                        "embed pass: +%d (%d remaining)",
                        result.get("embedded", 0),
                        result.get("missing_remaining", 0),
                    )
            except Exception:
                logger.exception("embed pass failed")
        await asyncio.sleep(min(EMBED_WORKER_INTERVAL_SEC, 60))
