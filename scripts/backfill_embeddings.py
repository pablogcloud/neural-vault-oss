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

from brain.utils.embeddings import build_embed_text, embed  # noqa: E402

DB_PATH = Path(os.environ.get("DB_PATH", "/data/vault/brain.db"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "50"))
MAX_NOTES = int(os.environ.get("MAX_NOTES", "0"))  # 0 = unlimited


def _load_sqlite_vec(con: sqlite3.Connection) -> None:
    con.enable_load_extension(True)
    import sqlite_vec
    sqlite_vec.load(con)


def _missing_note_ids(con: sqlite3.Connection, limit: int | None = None):
    sql = """
        SELECT n.id, n.title, n.body
        FROM notes n
        LEFT JOIN vec_chunks_v2 v ON v.note_id = n.id
        WHERE v.note_id IS NULL
        ORDER BY n.created_at DESC
    """
    if limit:
        sql += f" LIMIT {limit}"
    return con.execute(sql).fetchall()


def main() -> int:
    if not DB_PATH.exists():
        print(f"DB not found: {DB_PATH}", file=sys.stderr)
        return 2

    con = sqlite3.connect(str(DB_PATH))
    _load_sqlite_vec(con)

    pre_total = con.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
    pre_v2 = con.execute("SELECT COUNT(*) FROM vec_chunks_v2").fetchone()[0]
    print(f"start: {pre_v2}/{pre_total} notes embedded ({pre_v2 / pre_total:.1%})")

    pending = _missing_note_ids(con, MAX_NOTES or None)
    print(f"pending: {len(pending)} notes to embed")
    if not pending:
        print("nothing to do")
        return 0

    t0 = time.time()
    inserted = 0
    failed = 0
    batch: list[tuple[str, str]] = []

    for i, (note_id, title, body) in enumerate(pending, start=1):
        try:
            vec = embed(build_embed_text(title, body))
        except Exception as e:
            failed += 1
            print(f"  ! embed failed for {note_id}: {e}")
            continue
        batch.append((note_id, json.dumps(vec)))

        if len(batch) >= BATCH_SIZE:
            con.executemany(
                "INSERT OR IGNORE INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)",
                batch,
            )
            con.commit()
            inserted += len(batch)
            elapsed = time.time() - t0
            rate = inserted / elapsed if elapsed > 0 else 0
            eta = (len(pending) - i) / rate if rate > 0 else 0
            print(
                f"  [{i}/{len(pending)}] +{len(batch)} committed "
                f"({rate:.1f} notes/s, ETA {eta / 60:.1f}m)"
            )
            batch.clear()

    if batch:
        con.executemany(
            "INSERT OR IGNORE INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)",
            batch,
        )
        con.commit()
        inserted += len(batch)

    post_v2 = con.execute("SELECT COUNT(*) FROM vec_chunks_v2").fetchone()[0]
    print(
        f"\ndone: {post_v2}/{pre_total} embedded ({post_v2 / pre_total:.1%}); "
        f"+{inserted} new, {failed} failed in {(time.time() - t0):.0f}s"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
