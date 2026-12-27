# brain/api/workers.py
"""Worker observability: surface worker_state rows for ops visibility.

P12 (2026-05-03): without this endpoint the only way to inspect the
six durable watermarks set up in P8 was to docker exec into the brain
and SELECT directly. /workers/state gives the admin viewer (and
uptime probes) a structured read-only snapshot.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import APIRouter

from brain.database import read_query

router = APIRouter(prefix="/workers", tags=["workers"])


@router.get("/state")
async def worker_state() -> Dict[str, Any]:
    """Return all worker_state rows with computed staleness in seconds.

    Each entry:
      worker_name             — primary key
      last_success_at         — ISO timestamp
      seconds_since_success   — int, computed
      last_success_payload    — parsed JSON (or null)
      notes                   — free-form text
    """
    rows = read_query(
        """SELECT worker_name, last_success_at, last_success_payload, notes
           FROM worker_state
           ORDER BY worker_name"""
    )
    now = datetime.now(timezone.utc)
    out: List[Dict[str, Any]] = []
    for r in rows:
        ts_str = r["last_success_at"]
        try:
            ts = datetime.fromisoformat(
                ts_str.replace("Z", "+00:00") if ts_str.endswith("Z") else ts_str
            )
            seconds_since = int((now - ts).total_seconds())
        except Exception:
            seconds_since = -1
        payload_raw = r["last_success_payload"]
        try:
            payload = json.loads(payload_raw) if payload_raw else None
        except Exception:
            payload = payload_raw  # surface as-is if it isn't JSON
        out.append({
            "worker_name": r["worker_name"],
            "last_success_at": ts_str,
            "seconds_since_success": seconds_since,
            "last_success_payload": payload,
            "notes": r["notes"],
        })
    return {"workers": out, "count": len(out)}
