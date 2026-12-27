"""Note validity, confirmation age, and maintenance operations."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from brain.access import marks_note_access
from brain.auth_company import company_vault_enabled, require_admin
from brain.database import read_query, transaction
from brain.note_visibility import EXPIRED_SENTINEL, resolved_valid_until


def _maintenance_access(request: Request) -> None:
    if company_vault_enabled():
        require_admin(request)


router = APIRouter(
    prefix="/freshness", tags=["freshness"], dependencies=[Depends(_maintenance_access)]
)


def _utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)


DURABLE_FRESHNESS_CATEGORIES = frozenset(
    {"preference", "lesson", "decision", "procedure", "solution", "entity", "skill"}
)
TRANSIENT_STALE_DAYS = {"handoff": 14, "plan": 30, "artifact": 30}


def _established(row: dict) -> bool:
    return (row.get("strength") or 0) >= 4 or (row.get("synaptic_score") or 0) >= 0.3


def evaluate_freshness(note_row: dict, now: datetime, default_stale_days: int = 90) -> dict:
    """Expiry overrides confirmation age. A path flag survives until confirmation."""
    now = _utc(now)
    until = resolved_valid_until(note_row.get("valid_until"))
    confirmed = note_row.get("last_confirmed_at")
    if until == EXPIRED_SENTINEL or (until and until < now.date().isoformat()):
        band = "expired"
    else:
        parsed_stamps = []
        for stamp in (confirmed, note_row.get("updated_at"), note_row.get("created_at")):
            if not stamp:
                continue
            try:
                parsed_stamps.append(_utc(datetime.fromisoformat(stamp)))
            except (TypeError, ValueError):
                continue
        if parsed_stamps:
            newest = max(parsed_stamps)
            age = max((now - newest).total_seconds() / 86400, 0.0)
        else:
            age = float("inf")
        category = note_row.get("category")
        if note_row.get("stale_after_days") is not None:
            days = note_row["stale_after_days"]
            band = "fresh" if age <= days / 2 else "aging" if age <= days else "stale"
        elif category in DURABLE_FRESHNESS_CATEGORIES:
            # Durable kinds never go stale on age alone; only an expired
            # valid_until (handled above) or an explicit stale_after_days
            # (handled above) can push them out of fresh/aging.
            band = "fresh" if age <= 180 else "aging"
        elif category in TRANSIENT_STALE_DAYS:
            days = TRANSIENT_STALE_DAYS[category]
            band = "fresh" if age <= days / 2 else "aging" if age <= days else "stale"
        else:
            days = default_stale_days
            band = "fresh" if age <= days / 2 else "aging" if age <= days else "stale"
    return {
        "freshness_band": band,
        "refresh_required": bool(note_row.get("refresh_required"))
        or band == "expired"
        or (band == "stale" and _established(note_row)),
        "last_confirmed_at": confirmed,
    }


class Confirmation(BaseModel):
    valid_until: date | None = None
    stale_after_days: int | None = Field(default=None, gt=0)
    watched_paths: list[str] | None = None


class ChangedPaths(BaseModel):
    changed_paths: list[str]


@router.post("/confirm/{note_id}")
@marks_note_access
async def confirm(note_id: str, req: Confirmation | None = None) -> dict:
    now = datetime.now(timezone.utc)
    updates = {"last_confirmed_at": now.isoformat(), "refresh_required": 0}
    if req:
        # An omitted expiry is preserved. Explicit null clears it.
        updates.update(req.model_dump(mode="json", exclude_unset=True))
        if "watched_paths" in updates:
            updates["watched_paths"] = json.dumps(req.watched_paths or [])
    assignments = ", ".join(f"{key} = ?" for key in updates)
    with transaction() as conn:
        row = conn.execute(
            f"""UPDATE notes SET {assignments} WHERE id = ? AND retracted_at IS NULL
                RETURNING valid_until, last_confirmed_at, stale_after_days, refresh_required""",
            (*updates.values(), note_id),
        ).fetchone()
        if row is None:
            raise HTTPException(404, "Note not found")
    return {"note_id": note_id, **evaluate_freshness(dict(row), now)}


@router.get("/refresh-queue")
@marks_note_access
async def refresh_queue(limit: int = Query(default=20, ge=1, le=200)) -> list[dict]:
    # Use the same sum / 10 as search, over the entire active graph.
    rows = read_query(
        """WITH active AS (
               SELECT l.source_id, l.target_id, l.effective_strength
               FROM links l JOIN notes s ON s.id = l.source_id
                            JOIN notes t ON t.id = l.target_id
               WHERE s.retracted_at IS NULL AND t.retracted_at IS NULL
           ), edges AS (
               SELECT source_id AS nid, effective_strength FROM active
               UNION ALL SELECT target_id, effective_strength FROM active
           ), scores AS (
               SELECT nid, MIN(SUM(effective_strength) / 10.0, 1.0) AS score
               FROM edges GROUP BY nid
           )
           SELECT n.id AS note_id, n.title, n.category, n.strength, COALESCE(scores.score, 0) AS synaptic_score,
                  n.valid_until, n.created_at, n.updated_at, n.last_confirmed_at,
                  n.stale_after_days, n.refresh_required
           FROM notes n LEFT JOIN scores ON scores.nid = n.id
           WHERE n.retracted_at IS NULL AND (n.strength >= 4 OR scores.score >= 0.3)
           ORDER BY n.strength DESC, synaptic_score DESC, n.id"""
    )
    now = datetime.now(timezone.utc)
    queue = []
    for row in rows:
        state = evaluate_freshness(row, now)
        if state["refresh_required"]:
            queue.append({**row, **state})
            if len(queue) >= limit:
                break
    return queue


@router.post("/flag-stale")
@marks_note_access
async def flag_stale(req: ChangedPaths) -> dict:
    changed = set(req.changed_paths)
    affected = []
    if changed:
        with transaction(immediate=True) as conn:
            rows = conn.execute(
                """SELECT id, watched_paths FROM notes
                   WHERE retracted_at IS NULL AND watched_paths != '[]' ORDER BY id"""
            )
            for nid, raw in rows:
                try:
                    paths = json.loads(raw)
                except (TypeError, ValueError):
                    continue
                if isinstance(paths, list) and any(
                    isinstance(p, str) and p in changed for p in paths
                ):
                    affected.append(nid)
            conn.executemany(
                "UPDATE notes SET refresh_required = 1 WHERE id = ?", [(nid,) for nid in affected]
            )
    return {"note_ids": affected}
