#!/usr/bin/env python3
"""Backfill missing vec_chunks_v2 rows for notes that pre-date the
embedding ingest path.

Idempotent: only embeds notes whose `notes.id` is missing from
`vec_chunks_v2.note_id`. Safe to interrupt and rerun.

Logs progress every BATCH_SIZE notes and commits per-batch so a
long run can be resumed cheaply.

Tuning knobs (env):
    BATCH_SIZE           commit cadence (default 50)
    MAX_NOTES            cap notes per run (default unlimited)
    EMBED_TEXT_MAX_CHARS truncation length (default 1100 via build_embed_text;
                         tokenizer caps at ~256 tokens ≈ 1–1.2k chars).
    DB_PATH              override DB location

Run inside the brain container so sqlite-vec + ONNX model are loaded:
    docker exec -e BATCH_SIZE=100 neural-vault-brain \\
        python3 /tmp/backfill_embeddings.py
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from pathlib import Path

# Allow `python -m brain.utils.embeddings` style imports when running
# inside the container where /app is on PYTHONPATH.
sys.path.insert(0, "/app")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.utils.vector_eligibility import (
    eligibility_where_clause,
    run_with_eligibility_columns,
    valid_embedding_sql,
)
from brain.workers.embed_worker import _insert_vec_if_absent
from brain.utils.embeddings import build_embed_text, embed  # noqa: E402

DB_PATH = Path(os.environ.get("DB_PATH", "/data/vault/brain.db"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "50"))
MAX_NOTES = int(os.environ.get("MAX_NOTES", "0"))  # 0 = unlimited


def _load_sqlite_vec(con: sqlite3.Connection) -> None:
    con.enable_load_extension(True)
    import sqlite_vec
    sqlite_vec.load(con)


def _missing_note_ids(con: sqlite3.Connection, limit: int | None = None):
    def select(columns):
        where = eligibility_where_clause("n", columns=columns)
        valid_embedding = valid_embedding_sql("v.embedding")
        sql = f"""SELECT n.id, n.title, n.body FROM notes n
                  WHERE NOT EXISTS (
                      SELECT 1 FROM vec_chunks_v2 v
                      WHERE v.note_id=n.id AND ({valid_embedding})
                    )
                    AND {where}
                  ORDER BY n.created_at DESC"""
        return con.execute(sql + " LIMIT ?", (limit or -1,)).fetchall()

    return run_with_eligibility_columns(select)


def _coverage(con):
    def counts(columns):
        where = eligibility_where_clause("n", columns=columns)
        valid_embedding = valid_embedding_sql("v.embedding")
        return con.execute(f"""SELECT COUNT(DISTINCT n.id), COUNT(DISTINCT v.note_id)
                               FROM notes n LEFT JOIN vec_chunks_v2 v
                                 ON v.note_id=n.id AND ({valid_embedding})
                               WHERE {where}""").fetchone()
    return run_with_eligibility_columns(counts)


def _flush(con, batch):
    # A note can change during inference. Recheck the exact input in the
    # same write transaction as the insert.
    def insert(columns):
        where = eligibility_where_clause("n", columns=columns)
        sql = f"""SELECT 1 FROM notes n
                  WHERE n.id=? AND n.title IS ? AND n.body IS ? AND {where}"""
        written = 0
        with con:
            con.execute("BEGIN IMMEDIATE")
            for encoded, note_id, title, body in batch:
                if con.execute(sql, (note_id, title, body)).fetchone():
                    written += int(_insert_vec_if_absent(con, note_id, json.loads(encoded)))
        return written
    return run_with_eligibility_columns(insert)


def main() -> int:
    if not DB_PATH.exists():
        print(f"DB not found: {DB_PATH}", file=sys.stderr)
        return 2

    con = sqlite3.connect(str(DB_PATH))
    _load_sqlite_vec(con)

    pre_total, pre_v2 = _coverage(con)
    print(f"start: {pre_v2}/{pre_total} eligible notes embedded")

    pending = _missing_note_ids(con, MAX_NOTES or None)
    print(f"pending: {len(pending)} notes to embed")
    if not pending:
        print("nothing to do")
        return 0

    t0 = time.time()
    inserted = 0
    failed = 0
    batch = []

    for i, (note_id, title, body) in enumerate(pending, start=1):
        try:
            vec = embed(build_embed_text(title, body))
        except Exception as e:
            failed += 1
            print(f"  ! embed failed for {note_id}: {e}")
            continue
        batch.append((json.dumps(vec), note_id, title, body))

        if len(batch) >= BATCH_SIZE:
            committed = _flush(con, batch)
            inserted += committed
            elapsed = time.time() - t0
            rate = inserted / elapsed if elapsed > 0 else 0
            eta = (len(pending) - i) / rate if rate > 0 else 0
            print(
                f"  [{i}/{len(pending)}] +{committed} committed "
                f"({rate:.1f} notes/s, ETA {eta / 60:.1f}m)"
            )
            batch.clear()

    if batch:
        inserted += _flush(con, batch)

    post_total, post_v2 = _coverage(con)
    print(
        f"\ndone: {post_v2}/{post_total} eligible notes embedded; "
        f"+{inserted} new, {failed} failed in {(time.time() - t0):.0f}s"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
