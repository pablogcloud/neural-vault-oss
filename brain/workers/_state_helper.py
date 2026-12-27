"""Durable per-worker watermarks backed by the `worker_state` table.

Replaces the scattered text files under vault/.state/ that pre-P8 workers
used. Surviving across restarts means we don't re-process the same notes,
re-fire scheduled scopes, or lose progress when the container is recreated.

Schema (defined in brain/schema.sql):
    worker_state(
        worker_name TEXT PRIMARY KEY,
        last_success_at TEXT NOT NULL,
        last_success_payload TEXT,
        notes TEXT
    )

Usage:
    from brain.workers._state_helper import get_watermark, save_watermark
    last = get_watermark("link_worker")            # -> Optional[datetime]
    save_watermark("link_worker", payload={"new_links": 42})
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Optional

from brain.database import read_query, write_query


def _parse_iso(ts: str) -> Optional[datetime]:
    if not ts:
        return None
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None


def get_watermark(worker_name: str) -> Optional[datetime]:
    """Return the timestamp of this worker's last successful pass, or None."""
    rows = read_query(
        "SELECT last_success_at FROM worker_state WHERE worker_name = ?",
        (worker_name,),
    )
    if not rows:
        return None
    return _parse_iso(rows[0]["last_success_at"])


def save_watermark(
    worker_name: str,
    payload: Optional[dict] = None,
    notes: Optional[str] = None,
) -> None:
    """Stamp the worker's last_success_at to now and (optionally) record metadata.

    Atomic upsert via ON CONFLICT — multiple worker pods would race-safe
    write but this codebase is single-process, so the race surface is just
    the read side which sees its own write.
    """
    now = datetime.now(timezone.utc).isoformat()
    write_query(
        """INSERT INTO worker_state (worker_name, last_success_at, last_success_payload, notes)
           VALUES (?, ?, ?, ?)
           ON CONFLICT(worker_name) DO UPDATE SET
             last_success_at = excluded.last_success_at,
             last_success_payload = excluded.last_success_payload,
             notes = COALESCE(excluded.notes, worker_state.notes)""",
        (
            worker_name,
            now,
            json.dumps(payload) if payload is not None else None,
            notes,
        ),
    )
