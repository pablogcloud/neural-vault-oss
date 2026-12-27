#!/usr/bin/env python3
"""Re-embed EVERY note into a NEW database file using the unified
embed-text window (`build_embed_text` / `EMBED_TEXT_MAX_CHARS`).

Why this exists
---------------
Three write paths used to embed `title + body[:500]`. The model
(all-MiniLM-L6-v2) truncates at 256 tokens ≈ 1,000–1,200 chars, so the
500-char body window left part of the input unused. The default window is
now 1100 chars and can be changed in the environment.

Why a copy + full rebuild (not in-place UPDATE)
-----------------------------------------------
sqlite-vec 0.1.1 rejects `DELETE WHERE note_id = ?` with a bare
"unknown error" and will not expose `rowid` for rowid deletes either.
So rows cannot be updated in place. Proven pattern (see
`scripts/clean_vec_chunks_orphan.py`): DROP the virtual table, recreate
with the same DDL, INSERT the full set.

A previous attempt that edited `sqlite_master` and ran VACUUM produced
"database disk image is malformed" and required a restore from backup.
This script NEVER VACUUMs and NEVER writes the live DB.

Safety
------
1. Source DB is opened read-only; all mutations target DB_PATH + '.reembed'.
2. Copy via SQLite online-backup API (consistent under WAL; no stale
   main-file snapshot).
3. Only `vec_chunks_v2` is rebuilt — notes/links/chunks are untouched.
4. Verifies the copy on a fresh connection with sqlite-vec loaded before
   printing OK + swap instructions.

Usage
-----
    # Rebuild the full embedding index:
    python3 scripts/reembed_all.py --db /path/to/brain.db

    # Fast smoke (first N notes only; still produces a verified .reembed):
    python3 scripts/reembed_all.py --db /path/to/brain.db --limit 20

    docker exec -e DB_PATH=/data/vault/brain.db \\
        neural-vault-brain python3 /app/scripts/reembed_all.py

Caller is responsible for stopping the brain before swapping files.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

# Allow imports when run from the container (/app) or the repo root.
sys.path.insert(0, "/app")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.utils.embeddings import (  # noqa: E402
    EMBED_TEXT_MAX_CHARS,
    build_embed_text,
    embed,
)

# Historical body window used by the three pre-unification write paths.
OLD_BODY_WINDOW = 500

VEC_DDL = """CREATE VIRTUAL TABLE vec_chunks_v2 USING vec0(
            note_id TEXT primary key,
            embedding FLOAT[384]
        )"""

DEFAULT_DB = Path(os.environ.get("DB_PATH", "/data/vault/brain.db"))
DEFAULT_BATCH_SIZE = 500


def _load_sqlite_vec(con: sqlite3.Connection) -> bool:
    con.enable_load_extension(True)
    try:
        import sqlite_vec

        sqlite_vec.load(con)
        return True
    except Exception as e:
        print(f"sqlite-vec not loadable: {e}", file=sys.stderr)
        return False


def _online_backup(src_path: Path, dst_path: Path) -> None:
    """SQLite online-backup API — consistent under WAL, single main file.

    Source is opened read-only so a misbehaving caller cannot mutate the
    live DB. Destination has no -wal companion after the backup.
    """
    src = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
    dst = sqlite3.connect(str(dst_path))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()


def corpus_coverage(
    bodies: Sequence[Optional[str]], window: int
) -> Tuple[float, int, int]:
    """Return (percent, covered_chars, total_chars) for a body-char window.

    Matches the production measurement: sum(min(len(body), window)) /
    sum(len(body)). Empty corpus → (0.0, 0, 0).
    """
    total = 0
    covered = 0
    for b in bodies:
        n = len(b or "")
        total += n
        covered += min(n, window)
    if total == 0:
        return 0.0, 0, 0
    return 100.0 * covered / total, covered, total


def embed_note_row(
    note_id: str,
    title: Optional[str],
    body: Optional[str],
    *,
    embed_fn=embed,
    build_fn=build_embed_text,
) -> Tuple[str, str]:
    """Compute one (note_id, json-embedding) pair via the unified window.

    Exposed for tests so they can assert the embed input is
    ``build_embed_text(title, body)`` without loading ONNX.
    """
    text = build_fn(title, body)
    vec = embed_fn(text)
    return note_id, json.dumps(vec)


def rebuild_vec_with_embeddings(
    con: sqlite3.Connection,
    rows: Iterable[Tuple[str, str]],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    total_hint: Optional[int] = None,
) -> int:
    """DROP + recreate vec_chunks_v2, INSERT rows in batches. Returns count.

    ``rows`` yields (note_id, embedding_json). Progress logs every commit.
    """
    con.execute("DROP TABLE IF EXISTS vec_chunks_v2")
    con.execute(VEC_DDL)
    con.commit()

    batch: List[Tuple[str, str]] = []
    inserted = 0
    t0 = time.time()
    total = total_hint

    def _flush() -> None:
        nonlocal inserted, batch
        if not batch:
            return
        con.executemany(
            "INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)",
            batch,
        )
        con.commit()
        inserted += len(batch)
        elapsed = time.time() - t0
        rate = inserted / elapsed if elapsed > 0 else 0.0
        remaining = (total - inserted) if total is not None else None
        eta = (remaining / rate) if remaining is not None and rate > 0 else None
        eta_s = f", ETA {eta / 60:.1f}m" if eta is not None else ""
        denom = f"/{total}" if total is not None else ""
        print(
            f"  [{inserted}{denom}] committed +{len(batch)} "
            f"({rate:.1f} notes/s, elapsed {elapsed:.0f}s{eta_s})"
        )
        batch = []

    for row in rows:
        batch.append(row)
        if len(batch) >= batch_size:
            _flush()
    _flush()
    return inserted


def verify_reembed(
    con: sqlite3.Connection,
    *,
    expected_vec_count: int,
) -> List[str]:
    """Verify a re-embed DB. Returns failure messages (empty = success).

    Checks (all must pass):
      - PRAGMA integrity_check is ok
      - vec_chunks_v2 row count == expected_vec_count
      - zero dangling (every vec note_id exists in notes)
      - KNN smoke returns rows with non-decreasing distances
    """
    failures: List[str] = []

    integrity = con.execute("PRAGMA integrity_check").fetchall()
    integrity_ok = len(integrity) == 1 and integrity[0][0] == "ok"
    print(f"  integrity_check: {integrity}")
    if not integrity_ok:
        failures.append(f"integrity_check failed: {integrity}")

    notes_n = con.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
    vec_n = con.execute("SELECT COUNT(*) FROM vec_chunks_v2").fetchone()[0]
    print(f"  row counts: notes={notes_n} vec_chunks_v2={vec_n} "
          f"(expected vec={expected_vec_count})")
    if vec_n != expected_vec_count:
        failures.append(
            f"vec_chunks_v2 count {vec_n} != expected {expected_vec_count}"
        )

    dangling = con.execute(
        """SELECT COUNT(*) FROM vec_chunks_v2 v
           LEFT JOIN notes n ON n.id = v.note_id
           WHERE n.id IS NULL"""
    ).fetchone()[0]
    print(f"  dangling vec rows: {dangling}")
    if dangling != 0:
        failures.append(f"dangling vec rows: {dangling}")

    knn_ok = False
    sample = con.execute(
        "SELECT note_id, embedding FROM vec_chunks_v2 LIMIT 1"
    ).fetchone()
    if sample is None:
        if expected_vec_count == 0:
            knn_ok = True
            print("  KNN smoke: skipped (empty vec table, expected)")
        else:
            failures.append("KNN smoke: no sample row")
            print("  KNN smoke: no sample row")
    else:
        try:
            knn = con.execute(
                """SELECT note_id, distance FROM vec_chunks_v2
                   WHERE embedding MATCH ? AND k = 5
                   ORDER BY distance""",
                (sample[1],),
            ).fetchall()
            dists = [float(r[1]) for r in knn]
            ascending = all(
                dists[i] <= dists[i + 1] for i in range(len(dists) - 1)
            )
            knn_ok = len(dists) > 0 and ascending
            print(
                f"  KNN smoke ({sample[0][:40]}): top-{len(dists)} distances "
                f"{[round(d, 3) for d in dists]} "
                f"({'ascending' if ascending else 'NOT ascending'})"
            )
            if not knn_ok:
                failures.append(
                    f"KNN smoke failed: dists={dists} ascending={ascending}"
                )
        except Exception as e:
            print(f"  KNN smoke FAILED: {e}")
            failures.append(f"KNN smoke exception: {e}")

    if not knn_ok and not any(f.startswith("KNN") for f in failures):
        # defensive — should already be recorded
        failures.append("KNN smoke failed")

    return failures


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Re-embed all notes into a new .reembed DB (never touches live)."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB,
        help=f"Source DB path (default: {DEFAULT_DB} or $DB_PATH)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only re-embed the first N notes (smoke run; partial vec table)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Commit cadence (default {DEFAULT_BATCH_SIZE})",
    )
    args = parser.parse_args(argv)

    db_path: Path = args.db
    reembed_path = db_path.with_suffix(db_path.suffix + ".reembed")
    batch_size = max(1, int(args.batch_size))
    limit = args.limit if args.limit is None else max(0, int(args.limit))

    if not db_path.exists():
        print(f"DB not found: {db_path}", file=sys.stderr)
        return 2

    if reembed_path.exists():
        print(f"removing stale {reembed_path}")
        reembed_path.unlink()
    for suffix in ("-wal", "-shm"):
        side = Path(str(reembed_path) + suffix)
        if side.exists():
            side.unlink()

    print(f"online-backup (source RO) {db_path} -> {reembed_path}")
    _online_backup(db_path, reembed_path)

    con = sqlite3.connect(str(reembed_path))
    if not _load_sqlite_vec(con):
        con.close()
        return 3

    sql = "SELECT id, title, body FROM notes ORDER BY id"
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    notes = con.execute(sql).fetchall()
    # Coverage is measured over the notes we are about to re-embed
    # (full corpus when --limit is omitted).
    all_bodies_for_coverage: List[Optional[str]]
    if limit is None:
        all_bodies_for_coverage = [
            r[0]
            for r in con.execute("SELECT body FROM notes").fetchall()
        ]
        expected_vec = con.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
    else:
        all_bodies_for_coverage = [r[2] for r in notes]
        expected_vec = len(notes)

    before_pct, before_cov, total_chars = corpus_coverage(
        all_bodies_for_coverage, OLD_BODY_WINDOW
    )
    after_pct, after_cov, _ = corpus_coverage(
        all_bodies_for_coverage, EMBED_TEXT_MAX_CHARS
    )
    print(
        f"corpus body coverage (windowed chars / total body chars):\n"
        f"  BEFORE (body[:{OLD_BODY_WINDOW}]): "
        f"{before_pct:.1f}% ({before_cov:,}/{total_chars:,})\n"
        f"  AFTER  (body[:{EMBED_TEXT_MAX_CHARS}] via build_embed_text): "
        f"{after_pct:.1f}% ({after_cov:,}/{total_chars:,})"
    )
    print(
        f"re-embedding {len(notes)} notes "
        f"(batch_size={batch_size}, window={EMBED_TEXT_MAX_CHARS})"
    )

    def _row_iter():
        for note_id, title, body in notes:
            yield embed_note_row(note_id, title, body)

    t0 = time.time()
    inserted = rebuild_vec_with_embeddings(
        con,
        _row_iter(),
        batch_size=batch_size,
        total_hint=len(notes),
    )
    print(f"  insert done: {inserted} rows in {time.time() - t0:.0f}s")

    # Checkpoint so the .reembed file is self-contained (no -wal companion).
    cp = con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    print(f"  reembed wal_checkpoint(TRUNCATE) -> {cp}")
    con.close()

    # --- verify on a fresh connection with sqlite-vec loaded ---
    print("\nverifying reembed DB on a fresh connection:")
    con2 = sqlite3.connect(str(reembed_path))
    if not _load_sqlite_vec(con2):
        con2.close()
        print(f"\nREEMBED FAILED — leaving {reembed_path} for inspection")
        return 3

    # Full-corpus runs: expected == notes count. --limit smoke: expected == N.
    if limit is None:
        expected_vec = con2.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
    failures = verify_reembed(con2, expected_vec_count=expected_vec)
    con2.close()

    if failures:
        print("\nverification failures:")
        for f in failures:
            print(f"  - {f}")
        print(f"\nREEMBED FAILED — leaving {reembed_path} for inspection")
        return 1

    print(f"\nREEMBED DB OK at {reembed_path}")
    if limit is not None:
        print(
            f"NOTE: --limit={limit} produced a partial vec table "
            f"({expected_vec} rows). Do not swap into production."
        )
    print("To swap into place (stop container first):")
    print(f"  rm -f {db_path}-wal {db_path}-shm")
    print(f"  mv {db_path} {db_path}.bak-pre-reembed-$(date -u +%Y%m%dT%H%M%SZ)")
    print(f"  mv {reembed_path} {db_path}")
    print("  # then start the brain container")
    print(
        "  # Restart any separate ingest worker after the database swap.\n"
        "  # A running worker can still hold a handle to the backup file.\n"
        "  # Verify that each worker reads the live database before resuming writes."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
