# brain/api/outcomes.py
"""Closed-loop outcome ledger: did a recalled item actually help?

Every report is one row in note_outcomes. Ranking uses distinct-agent
potentiation: one agent counts at most once per polarity, so three agents that
agree outweigh one agent that repeats itself.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Annotated, Iterable, Literal, Mapping, Optional, Union

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field, StringConstraints

from brain.auth_company import company_vault_enabled, require_admin
from brain.database import read_query, transaction


def _maintenance_access(request: Request) -> None:
    if company_vault_enabled():
        require_admin(request)


router = APIRouter(
    prefix="/outcomes", tags=["outcomes"], dependencies=[Depends(_maintenance_access)]
)

ItemType = Literal["note", "lesson", "playbook", "toolbox"]

HALF_LIFE_DAYS = 90.0
# Window for "recent" negative reports that flag a note for refresh.
RECENT_HURT_DAYS = 90
# Distinct agents, or recent reports, needed to flag a note for refresh.
REFRESH_HURT_THRESHOLD = 2
HISTORY_LIMIT = 50


def normalize_agent_id(agent_id: Optional[str]) -> str:
    """Identity used to count distinct agents. Case and padding do not matter."""
    return (agent_id or "").strip().casefold() or "unknown"


def _parse_ts(value: Union[str, datetime, None]) -> Optional[datetime]:
    """Aware UTC datetime, or None when the value cannot be read."""
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def compute_plasticity_score(
    rows: Iterable[Mapping], now: Union[str, datetime, None] = None
) -> dict:
    """Score one item from its outcome rows (agent_id, helped, created_at).

    Each agent contributes only its freshest report per polarity, weighted by
    0.5 ** (age_days / 90). So one agent adds at most 1.0, however often it
    reports. score = sum(helped weights) - sum(hurt weights).
    A row with an unreadable timestamp is counted but carries no weight.
    """
    current = _parse_ts(now) or datetime.now(timezone.utc)
    weights: dict[bool, dict[str, float]] = {True: {}, False: {}}
    counts = {True: 0, False: 0}
    last_dt: Optional[datetime] = None
    last_raw: Optional[str] = None

    for row in rows:
        data = dict(row)
        helped = int(data["helped"]) == 1
        agent = normalize_agent_id(data.get("agent_id"))
        created = _parse_ts(data.get("created_at"))
        weight = 0.0
        if created is not None:
            age_days = max((current - created).total_seconds() / 86400.0, 0.0)
            weight = 0.5 ** (age_days / HALF_LIFE_DAYS)
        counts[helped] += 1
        weights[helped][agent] = max(weight, weights[helped].get(agent, 0.0))
        if helped and created is not None and (last_dt is None or created > last_dt):
            last_dt = created
            last_raw = str(data["created_at"])

    score = sum(weights[True].values()) - sum(weights[False].values())
    return {
        "score": round(score, 6),
        "helped_count": counts[True],
        "hurt_count": counts[False],
        "distinct_helped_agents": len(weights[True]),
        "distinct_hurt_agents": len(weights[False]),
        "last_confirmed_at": last_raw,
        # Retirement needs both: net negative AND more than a single complaint.
        "suppress_candidate": score < 0 and counts[False] >= REFRESH_HURT_THRESHOLD,
    }


class OutcomeReport(BaseModel):
    item_type: ItemType
    item_id: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)
    ]
    helped: bool
    agent_id: str = Field(default="unknown", max_length=200)
    session_id: Optional[str] = Field(default=None, max_length=200)
    recall_event_id: Optional[int] = None
    reason: Optional[str] = Field(default=None, max_length=2000)
    tokens_saved_est: int = Field(default=0, ge=0, le=10_000_000)


def _apply_side_effects(conn, report: OutcomeReport, now: datetime) -> None:
    """Keep freshness fields in step with the report. Missing items are a no-op."""
    stamp = now.isoformat(timespec="microseconds")
    if report.helped:
        if report.item_type == "note":
            conn.execute(
                "UPDATE notes SET last_confirmed_at = ?, refresh_required = 0 WHERE id = ?",
                (stamp, report.item_id),
            )
        elif report.item_type == "playbook":
            conn.execute(
                "UPDATE playbooks SET last_confirmed_at = ? WHERE slug = ?",
                (stamp, report.item_id),
            )
        return

    if report.item_type != "note":
        return
    hurts = conn.execute(
        "SELECT agent_id, created_at FROM note_outcomes "
        "WHERE item_type = 'note' AND item_id = ? AND helped = 0",
        (report.item_id,),
    ).fetchall()
    cutoff = now - timedelta(days=RECENT_HURT_DAYS)
    distinct = {normalize_agent_id(r["agent_id"]) for r in hurts}
    recent = sum(1 for r in hurts if (_parse_ts(r["created_at"]) or cutoff) > cutoff)
    if len(distinct) >= REFRESH_HURT_THRESHOLD or recent >= REFRESH_HURT_THRESHOLD:
        conn.execute(
            "UPDATE notes SET refresh_required = 1 WHERE id = ?", (report.item_id,)
        )


@router.post("/report")
async def report_outcome(report: OutcomeReport):
    """Record whether an item helped, and update its freshness state."""
    now = datetime.now(timezone.utc)
    agent_id = report.agent_id.strip() or "unknown"
    with transaction(immediate=True) as conn:
        outcome_id = conn.execute(
            "INSERT INTO note_outcomes (item_type, item_id, session_id, "
            "recall_event_id, agent_id, helped, reason, tokens_saved_est, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                report.item_type,
                report.item_id,
                report.session_id,
                report.recall_event_id,
                agent_id,
                int(report.helped),
                report.reason,
                report.tokens_saved_est,
                now.isoformat(timespec="microseconds"),
            ),
        ).lastrowid
        _apply_side_effects(conn, report, now)
        rows = conn.execute(
            "SELECT agent_id, helped, created_at FROM note_outcomes "
            "WHERE item_type = ? AND item_id = ?",
            (report.item_type, report.item_id),
        ).fetchall()
        stats = compute_plasticity_score(rows, now)
    return {
        "id": outcome_id,
        "item_type": report.item_type,
        "item_id": report.item_id,
        "helped": report.helped,
        "stats": stats,
    }


# item_id uses :path because toolbox ids are free-form and may contain "/".
@router.get("/stats/{item_type}/{item_id:path}")
async def outcome_stats(item_type: ItemType, item_id: str):
    """Plasticity stats and recent history for one item."""
    rows = read_query(
        "SELECT id, session_id, recall_event_id, agent_id, helped, reason, "
        "tokens_saved_est, created_at FROM note_outcomes "
        "WHERE item_type = ? AND item_id = ? ORDER BY created_at DESC, id DESC",
        (item_type, item_id),
    )
    return {
        "item_type": item_type,
        "item_id": item_id,
        "stats": compute_plasticity_score(rows),
        "history": [
            {**row, "helped": bool(row["helped"])} for row in rows[:HISTORY_LIMIT]
        ],
    }


def _scored_items(item_type: Optional[str] = None) -> list[dict]:
    sql = "SELECT item_type, item_id, agent_id, helped, created_at FROM note_outcomes"
    params: tuple = ()
    if item_type:
        sql += " WHERE item_type = ?"
        params = (item_type,)
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in read_query(sql, params):
        grouped.setdefault((row["item_type"], row["item_id"]), []).append(row)
    now = datetime.now(timezone.utc)
    return [
        {"item_type": kind, "item_id": item_id, **compute_plasticity_score(rows, now)}
        for (kind, item_id), rows in grouped.items()
    ]


@router.get("/top")
async def top_items(
    item_type: Optional[ItemType] = None,
    limit: int = Query(default=20, ge=1, le=200),
):
    """Items ranked by distinct-agent plasticity score, best first."""
    items = _scored_items(item_type)
    items.sort(
        key=lambda i: (-i["score"], -i["distinct_helped_agents"], i["item_type"], i["item_id"])
    )
    return {"items": items[:limit]}


@router.get("/suppressed")
async def suppressed_items(limit: int = Query(default=20, ge=1, le=200)):
    """Retirement or refresh candidates, most negative first."""
    items = [i for i in _scored_items() if i["suppress_candidate"]]
    items.sort(key=lambda i: (i["score"], -i["hurt_count"], i["item_type"], i["item_id"]))
    return {"items": items[:limit]}
