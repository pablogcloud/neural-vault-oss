#!/usr/bin/env python3
"""One-time (idempotent) backfill: attach exactly one orphan_guard edge to
every note that currently has zero links.

Uses the same helper as insert-time (brain.utils.anchor.resolve_fallback_anchor)
so tier logic is not duplicated.

DRY-RUN BY DEFAULT. Pass --apply to write. Every applied edge is stamped
with created_by_run_id='orphan_backfill_20260725' so the whole batch is
reversible:

    DELETE FROM links WHERE created_by_run_id = 'orphan_backfill_20260725';

Examples:

    # Preview tier breakdown + sample edges
    python3 scripts/backfill_orphan_links.py --db /path/to/brain.db

    # Write, cap at 100 orphans
    python3 scripts/backfill_orphan_links.py --db /path/to/brain.db --apply --limit 100
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from brain.utils.anchor import resolve_fallback_anchor  # noqa: E402

logger = logging.getLogger("backfill_orphan_links")

BACKFILL_RUN_ID = "orphan_backfill_20260725"
DEFAULT_BATCH_SIZE = 50
SAMPLE_SIZE = 15


def _default_db_path() -> Path:
    try:
        from brain.config import DB_PATH
        return Path(DB_PATH)
    except Exception:
        return REPO_ROOT / "brain.db"


def open_db(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    try:
        conn.enable_load_extension(True)
        import sqlite_vec
        sqlite_vec.load(conn)
    except Exception:
        pass  # tier 2 still works without sqlite-vec
    return conn


def fetch_orphans(
    conn: sqlite3.Connection, limit: Optional[int] = None
) -> List[sqlite3.Row]:
    sql = """
        SELECT n.id, n.title, n.tags, n.category
        FROM notes n
        WHERE NOT EXISTS (
            SELECT 1 FROM links l
            WHERE l.source_id = n.id OR l.target_id = n.id
        )
        ORDER BY n.id
    """
    if limit is not None and limit > 0:
        sql += f" LIMIT {int(limit)}"
    return list(conn.execute(sql).fetchall())


def load_embedding(
    conn: sqlite3.Connection, note_id: str
) -> Optional[List[float]]:
    row = conn.execute(
        "SELECT embedding FROM vec_chunks_v2 WHERE note_id = ? LIMIT 1",
        (note_id,),
    ).fetchone()
    if not row:
        return None
    emb = row["embedding"] if isinstance(row, sqlite3.Row) else row[0]
    if isinstance(emb, bytes):
        dim = len(emb) // 4
        return list(struct.unpack(f"{dim}f", emb))
    if isinstance(emb, str):
        try:
            return list(json.loads(emb))
        except json.JSONDecodeError:
            return None
    if isinstance(emb, list):
        return emb
    return None


def parse_tags(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(t) for t in raw]
    if isinstance(raw, str):
        try:
            val = json.loads(raw)
            if isinstance(val, list):
                return [str(t) for t in val]
        except json.JSONDecodeError:
            pass
        return [raw] if raw else []
    return []


def note_title(conn: sqlite3.Connection, note_id: str) -> str:
    row = conn.execute(
        "SELECT title FROM notes WHERE id = ? LIMIT 1", (note_id,)
    ).fetchone()
    if not row:
        return note_id
    return row["title"] or note_id


def propose_for_orphan(
    conn: sqlite3.Connection, orphan: sqlite3.Row
) -> Optional[Dict[str, Any]]:
    note_id = orphan["id"]
    embedding = load_embedding(conn, note_id)
    tags = parse_tags(orphan["tags"])
    category = orphan["category"]
    return resolve_fallback_anchor(conn, note_id, embedding, tags, category)


def insert_edge(
    conn: sqlite3.Connection,
    source_id: str,
    anchor: Dict[str, Any],
    now: str,
) -> bool:
    """INSERT OR IGNORE one orphan_guard edge. Returns True if a row was written.

    INSERT OR IGNORE masks both duplicates and CHECK failures; when nothing
    lands we log a warning so a silently-rejected guard edge is visible.
    """
    before = conn.total_changes
    try:
        conn.execute(
            """INSERT OR IGNORE INTO links
                 (source_id, target_id, relation,
                  base_strength, effective_strength,
                  provenance, evidence_json, created_at, created_by_run_id)
               VALUES (?, ?, ?, ?, ?, 'orphan_guard', ?, ?, ?)""",
            (
                source_id,
                anchor["target_id"],
                anchor["relation"],
                anchor["strength"],
                anchor["strength"],
                json.dumps(anchor["evidence"]),
                now,
                BACKFILL_RUN_ID,
            ),
        )
    except Exception as e:
        logger.warning(
            "orphan_guard INSERT failed for %s (orphan kept): %s", source_id, e
        )
        return False
    wrote = conn.total_changes > before
    if not wrote:
        logger.warning(
            "orphan_guard edge not written for %s -> %s "
            "(duplicate or constraint rejected the row)",
            source_id,
            anchor["target_id"],
        )
    return wrote


def run(
    conn: sqlite3.Connection,
    *,
    apply: bool,
    limit: Optional[int],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Dict[str, Any]:
    orphans = fetch_orphans(conn, limit=limit)
    tier_counts = {1: 0, 2: 0, 3: 0, "unresolved": 0}
    samples: List[Tuple[str, str, str, int, Optional[float]]] = []
    written = 0
    now = datetime.now(timezone.utc).isoformat()

    pending_in_batch = 0
    for orphan in orphans:
        anchor = propose_for_orphan(conn, orphan)
        if not anchor:
            tier_counts["unresolved"] += 1
            continue

        tier = int(anchor["evidence"].get("tier", 0))
        if tier in tier_counts:
            tier_counts[tier] += 1
        distance = anchor["evidence"].get("distance")

        if len(samples) < SAMPLE_SIZE:
            src_title = orphan["title"] or orphan["id"]
            tgt_title = note_title(conn, anchor["target_id"])
            samples.append(
                (src_title, tgt_title, orphan["id"], tier, distance)
            )

        if apply:
            if insert_edge(conn, orphan["id"], anchor, now):
                written += 1
            pending_in_batch += 1
            if pending_in_batch >= batch_size:
                conn.commit()
                pending_in_batch = 0

    if apply and pending_in_batch:
        conn.commit()

    return {
        "orphan_count": len(orphans),
        "tier_counts": tier_counts,
        "samples": samples,
        "written": written,
        "apply": apply,
    }


def _print_report(result: Dict[str, Any]) -> None:
    tc = result["tier_counts"]
    mode = "APPLY" if result["apply"] else "DRY-RUN"
    print(f"[{mode}] orphans scanned: {result['orphan_count']}")
    print(
        f"  tier1 (semantic): {tc[1]}  "
        f"tier2 (hub): {tc[2]}  "
        f"tier3 (weak): {tc[3]}  "
        f"unresolved: {tc['unresolved']}"
    )
    if result["apply"]:
        print(f"  edges written: {result['written']}")
        print(f"  created_by_run_id: {BACKFILL_RUN_ID}")
    if result["samples"]:
        print(f"  sample edges (up to {SAMPLE_SIZE}):")
        for src, tgt, _sid, tier, dist in result["samples"]:
            d_str = f"{dist:.4f}" if isinstance(dist, (int, float)) else "null"
            print(f"    {src} -> {tgt} (tier {tier}, d={d_str})")


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--db",
        type=Path,
        default=_default_db_path(),
        help="path to brain.db (default: configured DB_PATH)",
    )
    p.add_argument(
        "--apply",
        action="store_true",
        help="actually write edges (default: dry-run)",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="process at most N orphans",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"commit every N inserts (default {DEFAULT_BATCH_SIZE})",
    )
    args = p.parse_args(argv)

    if not args.db.exists():
        print(f"DB not found: {args.db}", file=sys.stderr)
        return 2

    conn = open_db(args.db)
    try:
        result = run(
            conn,
            apply=args.apply,
            limit=args.limit,
            batch_size=args.batch_size,
        )
    finally:
        conn.close()

    _print_report(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
