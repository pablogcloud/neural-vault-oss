# brain/api/ledger.py
"""Per-session recall attribution and receipt-gated ROI.

recall_ledger holds every recall, including the honest "no match" ones. Value
is claimed only where an outcome receipt (helped=1 in note_outcomes) exists.
"""
from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime, timedelta, timezone
from typing import List, Literal, Optional, Sequence

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from brain.api.outcomes import normalize_agent_id
from brain.auth_company import company_vault_enabled, require_admin
from brain.database import read_query, transaction

logger = logging.getLogger("ledger")


def _ignored_ledger_callers() -> set[str]:
    raw = os.environ.get(
        "RECALL_LEDGER_IGNORE_CALLERS", "lesson-loop-sync,deploy-smoke"
    )
    return {
        part.strip().casefold() for part in raw.split(",") if part.strip()
    }


def _maintenance_access(request: Request) -> None:
    if company_vault_enabled():
        require_admin(request)


router = APIRouter(
    prefix="/ledger", tags=["ledger"], dependencies=[Depends(_maintenance_access)]
)

TriggerKind = Literal[
    "search", "search_v2", "playbook_match", "stuck_rescue",
    "session_start", "context_resolve",
]

QUERY_MAX_LEN = 4000
ZERO_VALUE_MIN_RECALLS = 3
TOP_ITEMS_LIMIT = 10
ZERO_VALUE_LIMIT = 20


def _finite(value: Optional[float]) -> Optional[float]:
    """NaN and infinity would break the JSON response later. Store NULL."""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def log_recall_event(
    query: str,
    *,
    session_id: Optional[str] = None,
    caller_source: str = "unknown",
    trigger_kind: str = "search",
    matched_ids: Optional[Sequence[str]] = None,
    result_count: Optional[int] = None,
    no_match: Optional[bool] = None,
    no_match_reason: Optional[str] = None,
    top_raw_vec_sim: Optional[float] = None,
    top_raw_bm25: Optional[float] = None,
    latency_ms: Optional[float] = 0.0,
    honor_ignore_list: bool = True,
) -> Optional[int]:
    """Insert one recall_ledger row. Return its id, or None on any failure.

    Fail-open: a recall must never fail because the ledger could not be written.
    result_count defaults to len(matched_ids); no_match to result_count == 0.
    """
    normalized_caller = (caller_source or "").strip() or "unknown"
    if honor_ignore_list and normalized_caller.casefold() in _ignored_ledger_callers():
        return None
    try:
        ids = [str(i) for i in (matched_ids or [])]
        count = len(ids) if result_count is None else int(result_count)
        missed = count == 0 if no_match is None else bool(no_match)
        with transaction() as conn:
            return conn.execute(
                "INSERT INTO recall_ledger (session_id, caller_source, trigger_kind, "
                "query, matched_ids, result_count, no_match, no_match_reason, "
                "top_raw_vec_sim, top_raw_bm25, latency_ms, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    normalized_caller,
                    trigger_kind,
                    str(query)[:QUERY_MAX_LEN],
                    json.dumps(ids),
                    count,
                    int(missed),
                    no_match_reason,
                    _finite(top_raw_vec_sim),
                    _finite(top_raw_bm25),
                    _finite(latency_ms) or 0.0,
                    datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                ),
            ).lastrowid
    except Exception:  # noqa: BLE001
        logger.warning("recall ledger write failed", exc_info=True)
        return None


class RecallEventIn(BaseModel):
    query: str = Field(..., min_length=1, max_length=QUERY_MAX_LEN)
    session_id: Optional[str] = Field(default=None, max_length=200)
    caller_source: str = Field(default="unknown", max_length=200)
    trigger_kind: TriggerKind = "search"
    matched_ids: List[str] = Field(default_factory=list, max_length=500)
    result_count: Optional[int] = Field(default=None, ge=0)
    no_match: Optional[bool] = None
    no_match_reason: Optional[str] = Field(default=None, max_length=500)
    top_raw_vec_sim: Optional[float] = None
    top_raw_bm25: Optional[float] = None
    latency_ms: float = Field(default=0.0, ge=0)


@router.post("/record")
async def record_recall(event: RecallEventIn):
    """Explicitly log one recall event."""
    fields = event.model_dump()
    event_id = log_recall_event(fields.pop("query"), honor_ignore_list=False, **fields)
    if event_id is None:
        # The helper is fail-open, but an explicit write must not claim success.
        raise HTTPException(status_code=503, detail="recall ledger unavailable")
    return {"id": event_id, "recorded": True}


def _matched(raw: Optional[str]) -> list[str]:
    """Matched ids from the JSON column. Accepts plain ids or {id|slug} objects."""
    try:
        value = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return []
    if not isinstance(value, list):
        return []
    ids = []
    for item in value:
        if isinstance(item, dict):
            item = item.get("id") or item.get("slug")
        if item:
            ids.append(str(item))
    return ids


def _tokens(rows: list[dict]) -> int:
    """Tokens saved, counted only where an outcome receipt says it helped."""
    return sum(max(r["tokens_saved_est"] or 0, 0) for r in rows if r["helped"] == 1)


@router.get("/session/{session_id:path}")
async def session_ledger(session_id: str):
    """Ordered recall events and linked outcomes for one session."""
    events = read_query(
        "SELECT * FROM recall_ledger WHERE session_id = ? ORDER BY created_at, id",
        (session_id,),
    )
    # An outcome without a session_id still belongs here when it cites a recall
    # event of this session.
    outcomes = read_query(
        "SELECT * FROM note_outcomes WHERE session_id = ? "
        "OR (session_id IS NULL AND recall_event_id IN "
        "(SELECT id FROM recall_ledger WHERE session_id = ?)) "
        "ORDER BY created_at, id",
        (session_id, session_id),
    )
    no_matches = sum(1 for e in events if e["no_match"])
    helped = sum(1 for o in outcomes if o["helped"] == 1)
    return {
        "session_id": session_id,
        "events": [
            {**e, "matched_ids": _matched(e["matched_ids"]), "no_match": bool(e["no_match"])}
            for e in events
        ],
        "outcomes": [{**o, "helped": bool(o["helped"])} for o in outcomes],
        "summary": {
            "total_recalls": len(events),
            "hits": len(events) - no_matches,
            "no_matches": no_matches,
            "helped": helped,
            "hurt": len(outcomes) - helped,
            "tokens_saved_est": _tokens(outcomes),
        },
    }


def _cutoff(days: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(
        timespec="microseconds"
    )


def _rate(part: int, whole: int) -> float:
    return round(part / whole, 4) if whole else 0.0


@router.get("/roi")
async def roi(days: int = Query(default=7, ge=1, le=365)):
    """Value metrics over the window. Savings require a helped=1 receipt."""
    since = _cutoff(days)
    all_events = read_query(
        "SELECT id, matched_ids, no_match, caller_source, result_count "
        "FROM recall_ledger WHERE created_at >= ?",
        (since,),
    )
    ignored_callers = _ignored_ledger_callers()
    ignored_recall_ids: set[int] = set()
    events = []
    for e in all_events:
        if (e["caller_source"] or "").strip().casefold() in ignored_callers:
            ignored_recall_ids.add(e["id"])
        else:
            events.append(e)
    raw_outcomes = read_query(
        "SELECT item_type, item_id, agent_id, helped, tokens_saved_est, recall_event_id "
        "FROM note_outcomes WHERE created_at >= ?",
        (since,),
    )
    outcomes = [
        o
        for o in raw_outcomes
        if normalize_agent_id(o["agent_id"]) not in ignored_callers
        and o["recall_event_id"] not in ignored_recall_ids
    ]

    total = len(events)
    no_matches = sum(1 for e in events if e["no_match"])
    helped_rows = [o for o in outcomes if o["helped"] == 1]

    reused: dict[tuple[str, str], list[dict]] = {}
    for row in helped_rows:
        reused.setdefault((row["item_type"], row["item_id"]), []).append(row)
    top = [
        {
            "item_type": kind,
            "item_id": item_id,
            "helped_count": len(rows),
            "distinct_agents": len({normalize_agent_id(r["agent_id"]) for r in rows}),
            "tokens_saved_est": _tokens(rows),
        }
        for (kind, item_id), rows in reused.items()
    ]
    top.sort(key=lambda i: (-i["distinct_agents"], -i["helped_count"], i["item_id"]))

    # recall_ledger stores bare ids, so receipts are matched on item_id alone.
    recalls: dict[str, int] = {}
    for event in events:
        if (event["result_count"] or 0) >= 50:
            continue
        if not event["no_match"]:
            for item_id in set(_matched(event["matched_ids"])):
                recalls[item_id] = recalls.get(item_id, 0) + 1
    helped_ids = {o["item_id"] for o in helped_rows}
    hurt_counts: dict[str, int] = {}
    for row in outcomes:
        if row["helped"] == 0:
            hurt_counts[row["item_id"]] = hurt_counts.get(row["item_id"], 0) + 1
    zero_value = [
        {"item_id": i, "recall_count": n, "hurt_count": hurt_counts.get(i, 0)}
        for i, n in recalls.items()
        if n >= ZERO_VALUE_MIN_RECALLS and i not in helped_ids
    ]
    zero_value.sort(key=lambda i: (-i["recall_count"], i["item_id"]))

    return {
        "window_days": days,
        "total_recalls": total,
        "hit_count": total - no_matches,
        "no_match_count": no_matches,
        "hit_rate": _rate(total - no_matches, total),
        "no_match_rate": _rate(no_matches, total),
        "outcome_reports": len(outcomes),
        "helped_count": len(helped_rows),
        "hurt_count": len(outcomes) - len(helped_rows),
        "helped_rate": _rate(len(helped_rows), len(outcomes)),
        "distinct_items_reused": len(reused),
        "distinct_agents": len({normalize_agent_id(o["agent_id"]) for o in outcomes}),
        "receipt_gated_tokens_saved": _tokens(outcomes),
        "top_reused_items": top[:TOP_ITEMS_LIMIT],
        "zero_value_candidates": zero_value[:ZERO_VALUE_LIMIT],
    }


@router.get("/no-matches")
async def no_matches(
    days: int = Query(default=7, ge=1, le=365),
    limit: int = Query(default=50, ge=1, le=500),
):
    """Recent queries that found nothing, grouped: the real knowledge gaps."""
    rows = read_query(
        "SELECT query, caller_source, no_match_reason, created_at FROM recall_ledger "
        "WHERE no_match = 1 AND created_at >= ? ORDER BY created_at DESC, id DESC",
        (_cutoff(days),),
    )
    ignored_callers = _ignored_ledger_callers()
    rows = [
        row
        for row in rows
        if (row["caller_source"] or "").strip().casefold() not in ignored_callers
    ]
    groups: dict[str, dict] = {}
    for row in rows:
        key = " ".join(row["query"].split()).casefold()
        group = groups.get(key)
        if group is None:
            # Rows arrive newest first, so the first one is the latest wording.
            group = groups[key] = {
                "query": row["query"],
                "count": 0,
                "last_seen_at": row["created_at"],
                "first_seen_at": row["created_at"],
                "caller_sources": set(),
                "reasons": set(),
            }
        group["count"] += 1
        group["first_seen_at"] = row["created_at"]
        group["caller_sources"].add(row["caller_source"])
        if row["no_match_reason"]:
            group["reasons"].add(row["no_match_reason"])

    items = [
        {**g, "caller_sources": sorted(g["caller_sources"]), "reasons": sorted(g["reasons"])}
        for g in groups.values()
    ]
    # Stable sort: equal counts stay newest first.
    items.sort(key=lambda g: -g["count"])
    return {
        "window_days": days,
        "total_no_matches": len(rows),
        "distinct_queries": len(items),
        "items": items[:limit],
    }


@router.post("/prune")
async def prune_ledger(days: int = Query(default=90, ge=1, le=3650)):
    """Delete recall_ledger rows older than `days` while preserving outcome session links."""
    cutoff = _cutoff(days)
    with transaction(immediate=True) as conn:
        # Materialize session_id onto outcomes linked only via recall_event_id
        # before deleting the old recall rows.
        conn.execute(
            "UPDATE note_outcomes "
            "SET session_id = ("
            "  SELECT r.session_id FROM recall_ledger r "
            "  WHERE r.id = note_outcomes.recall_event_id"
            ") "
            "WHERE session_id IS NULL "
            "AND recall_event_id IN (SELECT id FROM recall_ledger WHERE created_at < ?)",
            (cutoff,),
        )
        deleted = conn.execute(
            "DELETE FROM recall_ledger WHERE created_at < ?",
            (cutoff,),
        ).rowcount
    return {"deleted": deleted, "cutoff": cutoff, "retention_days": days}
