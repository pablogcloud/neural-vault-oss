# brain/api/review.py
"""Human-in-the-loop review queue, skill promotion, and cross-agent provenance usage.

Endpoints:
  GET  /review/queue                 List notes by review_status (pending/approved/rejected/all).
  POST /review/{note_id}/approve     Approve a pending note (optionally promote to skill).
  POST /review/{note_id}/reject      Reject and soft-retract a note (never hard-deletes).
  POST /review/{note_id}/promote-skill  Promote an active approved note to category='skill'.
  GET  /review/notes/{note_id}       Full note body & review metadata for the review inspector.
  GET  /review/notes/{note_id}/usage Cross-agent recall & outcome provenance for one note.
  GET  /review/activity              Workspace-level provenance, recall, and review summary.
"""
from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from brain.api.auth import _origin_matches_host
from brain.api.outcomes import compute_plasticity_score, normalize_agent_id
from brain.auth_company import (
    company_vault_enabled,
    extract_bearer,
    require_admin,
    secrets_equal,
)
from brain.database import read_query, transaction
from brain.note_visibility import parse_tags, resolved_valid_until
from brain.note_writes import supersede_jobs, update_tagged_note
from brain.utils.review_visibility import approval_mode


def _review_access(request: Request) -> None:
    if company_vault_enabled():
        require_admin(request)
        return
    expected = (os.environ.get("VAULT_API_TOKEN") or "").strip()
    if expected:
        provided = extract_bearer(request.headers.get("authorization"))
        if not provided or not secrets_equal(provided, expected):
            raise HTTPException(status_code=401, detail="unauthorized")


def _enforce_browser_csrf(request: Request) -> None:
    """Enforce strict same-origin Origin header when proxied from a browser session."""
    if request.headers.get("x-auth-user"):
        if _origin_matches_host(request) is not True:
            raise HTTPException(status_code=403, detail="same-origin header required")


router = APIRouter(
    prefix="/review",
    tags=["review"],
    dependencies=[Depends(_review_access)],
)


class ApproveRequest(BaseModel):
    promote_to_skill: bool = False
    reviewed_by: Optional[str] = Field(default=None, max_length=120)
    approved_by: Optional[str] = Field(default=None, max_length=120)


class RejectRequest(BaseModel):
    reason: Optional[str] = Field(default=None, max_length=500)
    reviewed_by: Optional[str] = Field(default=None, max_length=120)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _tag_value(tags: List[str], prefix: str) -> Optional[str]:
    marker = prefix + ":"
    for t in tags:
        if t.startswith(marker):
            val = t[len(marker):].strip()
            if val:
                return val
    return None


def _note_provenance(row: Dict[str, Any], tags: List[str]) -> str:
    return (row.get("provenance") or _tag_value(tags, "provenance") or "unknown").strip() or "unknown"


def _safe_review_counts() -> Dict[str, int]:
    counts = {"pending": 0, "approved": 0, "rejected": 0}
    try:
        rows = read_query(
            """SELECT COALESCE(review_status, 'approved') AS status, COUNT(*) AS c
                 FROM notes
                WHERE (retracted_at IS NULL OR review_status = 'rejected')
                GROUP BY COALESCE(review_status, 'approved')"""
        )
    except sqlite3.OperationalError as exc:
        if "no such column" not in str(exc).lower():
            raise
        rows = read_query(
            "SELECT 'approved' AS status, COUNT(*) AS c FROM notes WHERE retracted_at IS NULL"
        )
    for r in rows or []:
        st = str(r.get("status") or "approved").lower()
        if st in counts:
            counts[st] = int(r.get("c") or 0)
    return counts


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _recall_usage_for_note(note_id: str, days: int = 90) -> Dict[str, Any]:
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="microseconds")
    # Match log_recall_event's json.dumps(ids) representation (ASCII-escaped for Unicode IDs).
    encoded_id = json.dumps(note_id)
    like_pat = f"%{_escape_like(encoded_id)}%"
    try:
        rows = read_query(
            """SELECT id, session_id, caller_source, trigger_kind, query,
                      matched_ids, created_at
                 FROM recall_ledger
                WHERE created_at >= ?
                  AND matched_ids LIKE ? ESCAPE '\\'
                ORDER BY created_at DESC""",
            (since, like_pat),
        )
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            rows = []
        else:
            raise

    by_agent: Counter[str] = Counter()
    by_trigger: Counter[str] = Counter()
    recent: List[Dict[str, Any]] = []
    last_recalled_at: Optional[str] = None
    total = 0

    for row in rows or []:
        try:
            ids = json.loads(row.get("matched_ids") or "[]")
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(ids, list) or note_id not in ids:
            continue
        total += 1
        agent = (row.get("caller_source") or "unknown").strip() or "unknown"
        trigger = (row.get("trigger_kind") or "search").strip() or "search"
        by_agent[agent] += 1
        by_trigger[trigger] += 1
        ts = row.get("created_at")
        if last_recalled_at is None and ts:
            last_recalled_at = ts
        if len(recent) < 20:
            recent.append(
                {
                    "recall_event_id": row.get("id"),
                    "caller_source": agent,
                    "trigger_kind": trigger,
                    "session_id": row.get("session_id"),
                    "query": (row.get("query") or "")[:240],
                    "created_at": ts,
                }
            )

    return {
        "window_days": days,
        "total": total,
        "distinct_agents": len(by_agent),
        "by_agent": dict(by_agent.most_common()),
        "by_trigger": dict(by_trigger.most_common()),
        "last_recalled_at": last_recalled_at,
        "recent": recent,
    }


def _outcomes_for_note(note_id: str) -> Dict[str, Any]:
    try:
        rows = read_query(
            """SELECT id, item_type, helped, agent_id, session_id,
                      recall_event_id, reason, tokens_saved_est, created_at
                 FROM note_outcomes
                WHERE item_id = ?
                ORDER BY created_at DESC""",
            (note_id,),
        )
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            rows = []
        else:
            raise

    plasticity = compute_plasticity_score(rows or [])
    tokens_saved = sum(
        int(r.get("tokens_saved_est") or 0) for r in (rows or []) if int(r.get("helped") or 0) == 1
    )
    recent = [
        {
            "id": r.get("id"),
            "helped": bool(int(r.get("helped") or 0)),
            "agent_id": normalize_agent_id(r.get("agent_id")),
            "session_id": r.get("session_id"),
            "recall_event_id": r.get("recall_event_id"),
            "reason": r.get("reason"),
            "tokens_saved_est": int(r.get("tokens_saved_est") or 0),
            "created_at": r.get("created_at"),
        }
        for r in (rows or [])[:15]
    ]
    return {
        "helped_count": plasticity["helped_count"],
        "hurt_count": plasticity["hurt_count"],
        "distinct_helped_agents": plasticity["distinct_helped_agents"],
        "distinct_hurt_agents": plasticity["distinct_hurt_agents"],
        "plasticity_score": plasticity["score"],
        "suppress_candidate": plasticity["suppress_candidate"],
        "tokens_saved_est": tokens_saved,
        "recent": recent,
    }


def _typed_links_for_note(note_id: str) -> Dict[str, List[Dict[str, Any]]]:
    relations = (
        "solution_to", "superseded_by", "contradicts",
        "applies_to", "anchors", "refines", "supports",
    )
    rel_sql = ",".join(f"'{r}'" for r in relations)
    outgoing: List[Dict[str, Any]] = []
    incoming: List[Dict[str, Any]] = []
    try:
        out_rows = read_query(
            f"""SELECT l.target_id AS other_id, l.relation, n.title, n.category
                  FROM links l
                  JOIN notes n ON n.id = l.target_id
                 WHERE l.source_id = ?
                   AND l.relation IN ({rel_sql})
                   AND n.retracted_at IS NULL
                 ORDER BY l.effective_strength DESC
                 LIMIT 25""",
            (note_id,),
        )
        in_rows = read_query(
            f"""SELECT l.source_id AS other_id, l.relation, n.title, n.category
                  FROM links l
                  JOIN notes n ON n.id = l.source_id
                 WHERE l.target_id = ?
                   AND l.relation IN ({rel_sql})
                   AND n.retracted_at IS NULL
                 ORDER BY l.effective_strength DESC
                 LIMIT 25""",
            (note_id,),
        )
    except sqlite3.OperationalError:
        return {"outgoing": [], "incoming": []}

    for r in out_rows or []:
        outgoing.append(
            {
                "note_id": r["other_id"],
                "relation": r["relation"],
                "title": r.get("title") or "",
                "category": r.get("category") or "",
            }
        )
    for r in in_rows or []:
        incoming.append(
            {
                "note_id": r["other_id"],
                "relation": r["relation"],
                "title": r.get("title") or "",
                "category": r.get("category") or "",
            }
        )
    return {"outgoing": outgoing, "incoming": incoming}


@router.get("/queue")
async def list_review_queue(
    status: Literal["pending", "approved", "rejected", "all"] = Query(default="pending"),
    category: Optional[str] = Query(default=None, max_length=64),
    provenance: Optional[str] = Query(default=None, max_length=120),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Dict[str, Any]:
    """List notes by review status with provenance metadata."""
    where_parts: List[str] = []
    params: List[Any] = []

    if status == "pending":
        # Exact predicate matches partial index idx_notes_review_pending.
        where_parts.append("review_status = 'pending'")
        where_parts.append("retracted_at IS NULL")
    elif status == "approved":
        where_parts.append("COALESCE(review_status, 'approved') = 'approved'")
        where_parts.append("retracted_at IS NULL")
    elif status == "rejected":
        where_parts.append("review_status = 'rejected'")
    else:
        where_parts.append("(retracted_at IS NULL OR COALESCE(review_status, 'approved') = 'rejected')")

    if category:
        where_parts.append("category = ?")
        params.append(category.strip())
    if provenance:
        where_parts.append("lower(COALESCE(provenance, '')) = ?")
        params.append(provenance.strip().lower())

    where_sql = " AND ".join(where_parts) if where_parts else "1=1"
    try:
        rows = read_query(
            f"""SELECT id, title, category, body, tags, provenance, source_url,
                       valid_until, created_at, updated_at, retracted_at, retract_reason,
                       approved_by, refresh_required,
                       COALESCE(review_status, 'approved') AS review_status,
                       reviewed_at, reviewed_by
                  FROM notes
                 WHERE {where_sql}
                 ORDER BY created_at DESC
                 LIMIT ? OFFSET ?""",
            tuple(params + [limit, offset]),
        )
    except sqlite3.OperationalError as exc:
        if "no such column" not in str(exc).lower():
            raise
        if status in ("pending", "rejected"):
            rows = []
        else:
            rows = read_query(
                """SELECT id, title, category, body, tags, provenance, source_url,
                          valid_until, created_at, updated_at, retracted_at, retract_reason,
                          approved_by, refresh_required
                     FROM notes
                    WHERE retracted_at IS NULL
                    ORDER BY created_at DESC
                    LIMIT ? OFFSET ?""",
                (limit, offset),
            )

    items: List[Dict[str, Any]] = []
    for r in rows or []:
        tags = parse_tags(r.get("tags"))
        body = r.get("body") or ""
        items.append(
            {
                "id": r["id"],
                "title": r.get("title") or "",
                "category": r.get("category") or "general",
                "snippet": body[:320],
                "tags": tags,
                "provenance": _note_provenance(r, tags),
                "source_url": r.get("source_url"),
                "valid_until": resolved_valid_until(r.get("valid_until"), tags),
                "review_status": r.get("review_status") or "approved",
                "reviewed_at": r.get("reviewed_at"),
                "reviewed_by": r.get("reviewed_by"),
                "approved_by": r.get("approved_by"),
                "refresh_required": bool(r.get("refresh_required")),
                "retracted_at": r.get("retracted_at"),
                "retract_reason": r.get("retract_reason"),
                "created_at": r.get("created_at"),
                "updated_at": r.get("updated_at"),
            }
        )

    return {
        "approval_mode": approval_mode(),
        "status_filter": status,
        "counts": _safe_review_counts(),
        "items": items,
    }


def _promote_note_to_skill_tx(conn: sqlite3.Connection, note: Dict[str, Any], now: str) -> List[str]:
    # Replace any conflicting kind:* primary tag so the note has a single kind:skill tag.
    tags = [t for t in parse_tags(note.get("tags")) if not t.startswith("kind:")]
    tags.append("kind:skill")
    update_tagged_note(conn, note["id"], tags, now, category="skill")
    supersede_jobs(conn, note["id"], "promoted to skill", now)
    conn.execute("DELETE FROM chunks WHERE note_id = ?", (note["id"],))
    conn.execute(
        "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
        (note["id"], note.get("title") or "", note.get("body") or "", " ".join(tags)),
    )
    return tags


@router.post("/{note_id}/approve")
async def approve_note(
    note_id: str,
    req: ApproveRequest,
    request: Request,
) -> Dict[str, Any]:
    """Approve a pending note so it enters active recall.

    Records the reviewer in reviewed_by (never overwrites notes.approved_by,
    which is covered by company approval_digest).
    """
    _enforce_browser_csrf(request)
    now = _now_iso()
    reviewer = (
        (request.headers.get("x-auth-user") or "").strip()
        or (req.reviewed_by or "").strip()
        or (req.approved_by or "").strip()
        or "owner"
    )

    with transaction() as conn:
        row = conn.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"note not found: {note_id}")
        note = dict(row)
        if note.get("retracted_at"):
            raise HTTPException(
                status_code=409,
                detail=f"cannot approve retracted note: {note_id}",
            )
        prior_status = (note.get("review_status") or "approved").lower()
        if prior_status != "approved":
            conn.execute(
                """UPDATE notes
                      SET review_status = 'approved',
                          reviewed_at = ?,
                          reviewed_by = ?,
                          updated_at = ?
                    WHERE id = ?""",
                (now, reviewer, now, note_id),
            )
            effective_reviewer = reviewer
            effective_reviewed_at = now
            # Materialize any deferred lesson_rule pattern atomically on first approval.
            try:
                deferred_row = conn.execute(
                    """SELECT description, evidence, confidence, origin
                         FROM pending_lesson_rules
                        WHERE note_id = ?""",
                    (note_id,),
                ).fetchone()
            except sqlite3.OperationalError as exc:
                if "no such table" not in str(exc).lower():
                    raise
                deferred_row = None
            if deferred_row is not None:
                from brain.api.patterns import persist_pattern

                try:
                    deferred_evidence = json.loads(deferred_row["evidence"] or "[]")
                    if not isinstance(deferred_evidence, list):
                        deferred_evidence = []
                except Exception:
                    deferred_evidence = []
                persist_pattern(
                    "lesson_rule",
                    deferred_row["description"],
                    deferred_evidence,
                    float(deferred_row["confidence"]),
                    deferred_row["origin"] or "lesson_rule_user",
                    conn=conn,
                )
                conn.execute(
                    "DELETE FROM pending_lesson_rules WHERE note_id = ?",
                    (note_id,),
                )
        else:
            effective_reviewer = note.get("reviewed_by")
            effective_reviewed_at = note.get("reviewed_at")

        category = note.get("category") or "general"
        tags = parse_tags(note.get("tags"))
        if req.promote_to_skill:
            tags = _promote_note_to_skill_tx(conn, note, now)
            category = "skill"
        else:
            # Ensure approved note is indexed in FTS chunks.
            existing_chunk = conn.execute(
                "SELECT 1 FROM chunks WHERE note_id = ? LIMIT 1", (note_id,)
            ).fetchone()
            if not existing_chunk:
                conn.execute(
                    "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
                    (note_id, note.get("title") or "", note.get("body") or "", " ".join(tags)),
                )

    return {
        "ok": True,
        "note_id": note_id,
        "review_status": "approved",
        "reviewed_by": effective_reviewer,
        "reviewed_at": effective_reviewed_at,
        "category": category,
        "promoted_to_skill": req.promote_to_skill,
    }


@router.post("/{note_id}/reject")
async def reject_note(
    note_id: str,
    req: RejectRequest,
    request: Request,
) -> Dict[str, Any]:
    """Reject and soft-retract a note (never deletes from notes)."""
    _enforce_browser_csrf(request)
    now = _now_iso()
    reason = (req.reason or "").strip() or "rejected_in_review"
    reviewer = (
        (request.headers.get("x-auth-user") or "").strip()
        or (req.reviewed_by or "").strip()
        or "owner"
    )

    with transaction() as conn:
        row = conn.execute(
            "SELECT id, review_status, reviewed_at, reviewed_by, retracted_at, retract_reason FROM notes WHERE id = ?",
            (note_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"note not found: {note_id}")
        existing = dict(row)
        already_rejected = (
            (existing.get("review_status") or "").lower() == "rejected"
            and bool(existing.get("retracted_at"))
        )
        if not already_rejected:
            conn.execute(
                """UPDATE notes
                      SET review_status = 'rejected',
                          reviewed_at = ?,
                          reviewed_by = ?,
                          retracted_at = COALESCE(retracted_at, ?),
                          retract_reason = COALESCE(retract_reason, ?),
                          updated_at = ?
                    WHERE id = ?""",
                (now, reviewer, now, reason, now, note_id),
            )
            eff_reviewer = reviewer
            eff_reviewed_at = now
            eff_reason = existing.get("retract_reason") or reason
        else:
            eff_reviewer = existing.get("reviewed_by")
            eff_reviewed_at = existing.get("reviewed_at")
            eff_reason = existing.get("retract_reason") or reason
        # Keep both FTS and vector search indexes clean for rejected notes.
        conn.execute("DELETE FROM chunks WHERE note_id = ?", (note_id,))
        try:
            conn.execute("DELETE FROM vec_chunks_v2 WHERE note_id = ?", (note_id,))
        except sqlite3.OperationalError:
            pass
        try:
            conn.execute(
                "DELETE FROM pending_lesson_rules WHERE note_id = ?", (note_id,)
            )
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc).lower():
                raise

    return {
        "ok": True,
        "note_id": note_id,
        "review_status": "rejected",
        "reviewed_by": eff_reviewer,
        "reviewed_at": eff_reviewed_at,
        "retract_reason": eff_reason,
    }


@router.post("/{note_id}/promote-skill")
async def promote_note_to_skill(note_id: str, request: Request) -> Dict[str, Any]:
    """Promote an active approved note to category='skill' + kind:skill tag."""
    _enforce_browser_csrf(request)
    now = _now_iso()

    with transaction() as conn:
        row = conn.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"note not found: {note_id}")
        note = dict(row)
        if note.get("retracted_at"):
            raise HTTPException(status_code=409, detail=f"cannot promote retracted note: {note_id}")
        if (note.get("review_status") or "approved").lower() != "approved":
            raise HTTPException(
                status_code=409,
                detail="approve the note before promoting it to a skill",
            )
        tags = _promote_note_to_skill_tx(conn, note, now)

    return {
        "ok": True,
        "note_id": note_id,
        "category": "skill",
        "tags": tags,
        "updated_at": now,
    }


@router.get("/notes/{note_id}")
async def review_note_detail(note_id: str) -> Dict[str, Any]:
    """Return full note content and review metadata for the review inspector.

    Unlike GET /notes/{id}, this review-scoped endpoint (protected by
    _review_access) returns pending and rejected notes so reviewers can inspect
    full bodies, rejection reasons, and provenance without exposing retracted
    notes on ordinary recall paths.
    """
    rows = read_query("SELECT * FROM notes WHERE id = ?", (note_id,))
    if not rows:
        raise HTTPException(status_code=404, detail=f"note not found: {note_id}")
    n = dict(rows[0])
    review_status = (n.get("review_status") or "approved").lower()
    if n.get("retracted_at") and review_status != "rejected":
        raise HTTPException(status_code=404, detail=f"note not found: {note_id}")
    tags = parse_tags(n.get("tags"))
    return {
        "id": n["id"],
        "title": n.get("title") or "",
        "body": n.get("body") or "",
        "category": n.get("category") or "general",
        "tags": tags,
        "provenance": _note_provenance(n, tags),
        "source_url": n.get("source_url"),
        "review_status": n.get("review_status") or "approved",
        "reviewed_at": n.get("reviewed_at"),
        "reviewed_by": n.get("reviewed_by"),
        "approved_by": n.get("approved_by"),
        "valid_until": resolved_valid_until(n.get("valid_until"), tags),
        "refresh_required": bool(n.get("refresh_required")),
        "retracted_at": n.get("retracted_at"),
        "retract_reason": n.get("retract_reason"),
        "created_at": n.get("created_at"),
        "updated_at": n.get("updated_at"),
    }


@router.get("/notes/{note_id}/usage")
async def note_usage(
    note_id: str,
    days: int = Query(default=90, ge=1, le=365),
) -> Dict[str, Any]:
    """Return full provenance, cross-agent recall usage, outcomes, and typed links."""
    rows = read_query("SELECT * FROM notes WHERE id = ?", (note_id,))
    if not rows:
        raise HTTPException(status_code=404, detail=f"note not found: {note_id}")
    n = dict(rows[0])
    review_status = (n.get("review_status") or "approved").lower()
    if n.get("retracted_at") and review_status != "rejected":
        raise HTTPException(status_code=404, detail=f"note not found: {note_id}")
    tags = parse_tags(n.get("tags"))

    return {
        "note": {
            "id": n["id"],
            "title": n.get("title") or "",
            "category": n.get("category") or "general",
            "tags": tags,
            "provenance": _note_provenance(n, tags),
            "source_url": n.get("source_url"),
            "review_status": n.get("review_status") or "approved",
            "reviewed_at": n.get("reviewed_at"),
            "reviewed_by": n.get("reviewed_by"),
            "approved_by": n.get("approved_by"),
            "valid_until": resolved_valid_until(n.get("valid_until"), tags),
            "refresh_required": bool(n.get("refresh_required")),
            "retracted_at": n.get("retracted_at"),
            "created_at": n.get("created_at"),
            "updated_at": n.get("updated_at"),
        },
        "recalls": _recall_usage_for_note(note_id, days=days),
        "outcomes": _outcomes_for_note(note_id),
        "links": _typed_links_for_note(note_id),
    }


@router.get("/activity")
async def review_activity(
    days: int = Query(default=30, ge=1, le=365),
    limit: int = Query(default=25, ge=1, le=100),
) -> Dict[str, Any]:
    """Workspace-level provenance, cross-agent recall, and review summary."""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="microseconds")

    # 1. Notes created by provenance
    prov_rows = read_query(
        """SELECT COALESCE(NULLIF(trim(provenance), ''), 'unknown') AS prov, COUNT(*) AS c
             FROM notes
            WHERE retracted_at IS NULL
            GROUP BY prov
            ORDER BY c DESC
            LIMIT 25"""
    )
    notes_by_provenance = {r["prov"]: int(r["c"]) for r in (prov_rows or [])}

    # 2. Recalls by agent & top recalled notes across agents
    recalls_by_agent: Counter[str] = Counter()
    note_recall_total: Counter[str] = Counter()
    note_recall_agents: Dict[str, Counter[str]] = {}
    recent_recalls: List[Dict[str, Any]] = []
    total_recall_events = 0
    matched_recall_events = 0

    try:
        ledger_rows = read_query(
            """SELECT id, caller_source, trigger_kind, query, matched_ids,
                      result_count, no_match, latency_ms, created_at
                 FROM recall_ledger
                WHERE created_at >= ?
                ORDER BY created_at DESC""",
            (since,),
        )
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            ledger_rows = []
        else:
            raise

    for r in ledger_rows or []:
        total_recall_events += 1
        agent = (r.get("caller_source") or "unknown").strip() or "unknown"
        recalls_by_agent[agent] += 1
        try:
            ids = json.loads(r.get("matched_ids") or "[]")
        except (TypeError, json.JSONDecodeError):
            ids = []
        if not isinstance(ids, list):
            ids = []
        if ids and not r.get("no_match"):
            matched_recall_events += 1
            for nid in ids:
                if not isinstance(nid, str) or not nid:
                    continue
                note_recall_total[nid] += 1
                note_recall_agents.setdefault(nid, Counter())[agent] += 1
        if len(recent_recalls) < limit:
            recent_recalls.append(
                {
                    "recall_event_id": r.get("id"),
                    "caller_source": agent,
                    "trigger_kind": r.get("trigger_kind") or "search",
                    "query": (r.get("query") or "")[:200],
                    "matched_count": len(ids),
                    "no_match": bool(r.get("no_match")),
                    "latency_ms": r.get("latency_ms"),
                    "created_at": r.get("created_at"),
                }
            )

    top_ids = [nid for nid, _ in note_recall_total.most_common(limit)]
    top_notes: List[Dict[str, Any]] = []
    if top_ids:
        placeholders = ",".join("?" for _ in top_ids)
        meta_rows = read_query(
            f"""SELECT id, title, category, provenance, tags, review_status
                  FROM notes
                 WHERE id IN ({placeholders}) AND retracted_at IS NULL""",
            tuple(top_ids),
        )
        meta_by_id = {m["id"]: dict(m) for m in (meta_rows or [])}
        for nid in top_ids:
            m = meta_by_id.get(nid)
            if not m:
                continue
            tags = parse_tags(m.get("tags"))
            top_notes.append(
                {
                    "note_id": nid,
                    "title": m.get("title") or "",
                    "category": m.get("category") or "general",
                    "provenance": _note_provenance(m, tags),
                    "recall_count": note_recall_total[nid],
                    "recalled_by_agent": dict(note_recall_agents[nid].most_common()),
                }
            )

    # 3. Outcome summary in window
    outcome_summary = {"helped": 0, "hurt": 0, "tokens_saved_est": 0}
    try:
        out_rows = read_query(
            """SELECT helped, COUNT(*) AS c, COALESCE(SUM(tokens_saved_est), 0) AS tok
                 FROM note_outcomes
                WHERE created_at >= ?
                GROUP BY helped""",
            (since,),
        )
        for r in out_rows or []:
            if int(r.get("helped") or 0) == 1:
                outcome_summary["helped"] = int(r.get("c") or 0)
                outcome_summary["tokens_saved_est"] = int(r.get("tok") or 0)
            else:
                outcome_summary["hurt"] = int(r.get("c") or 0)
    except sqlite3.OperationalError:
        pass

    return {
        "window_days": days,
        "approval_mode": approval_mode(),
        "review_counts": _safe_review_counts(),
        "notes_by_provenance": notes_by_provenance,
        "recall_events": {
            "total": total_recall_events,
            "matched": matched_recall_events,
            "by_agent": dict(recalls_by_agent.most_common()),
        },
        "top_recalled_notes": top_notes,
        "recent_recalls": recent_recalls,
        "outcome_summary": outcome_summary,
    }


@router.get("/graph")
async def live_viewer_graph(
    limit: int = Query(default=2500, ge=1, le=10000),
) -> Dict[str, Any]:
    """On-demand viewer-compatible graph JSON for fresh self-host installs."""
    try:
        note_rows = read_query(
            """SELECT id, title, category, tags, strength, valid_until,
                      created_at, updated_at, provenance
                 FROM notes
                WHERE retracted_at IS NULL
                  AND COALESCE(review_status, 'approved') = 'approved'
                ORDER BY updated_at DESC
                LIMIT ?""",
            (limit,),
        )
    except sqlite3.OperationalError as exc:
        if "no such column" not in str(exc).lower():
            raise
        note_rows = read_query(
            """SELECT id, title, category, tags, strength, valid_until,
                      created_at, updated_at, provenance
                 FROM notes
                WHERE retracted_at IS NULL
                ORDER BY updated_at DESC
                LIMIT ?""",
            (limit,),
        )

    nodes: List[Dict[str, Any]] = []
    node_ids: set[str] = set()
    category_counts: Counter[str] = Counter()
    for r in note_rows or []:
        nid = r["id"]
        cat = r.get("category") or "general"
        tags = parse_tags(r.get("tags"))
        expiry = resolved_valid_until(r.get("valid_until"), tags)
        node_ids.add(nid)
        category_counts[cat] += 1
        nodes.append(
            {
                "id": nid,
                "label": r.get("title") or nid,
                "type": cat,
                "cat": cat,
                "tags": tags,
                "strength": float(r.get("strength") or 4.0),
                "provenance": _note_provenance(r, tags),
                "created": r.get("created_at"),
                "created_at": r.get("created_at"),
                "updated_at": r.get("updated_at"),
                "expiry": expiry,
                "valid_until": expiry,
            }
        )

    edges: List[Dict[str, Any]] = []
    if node_ids:
        placeholders = ",".join("?" for _ in node_ids)
        try:
            edge_rows = read_query(
                f"""SELECT source_id, target_id, relation, effective_strength
                      FROM links
                     WHERE source_id IN ({placeholders})
                       AND target_id IN ({placeholders})
                     ORDER BY effective_strength DESC
                     LIMIT 25000""",
                tuple(node_ids) * 2,
            )
            for e in edge_rows or []:
                edges.append(
                    {
                        "source": e["source_id"],
                        "target": e["target_id"],
                        "relation": e.get("relation") or "related_to",
                        "weight": float(e.get("effective_strength") or 0.5),
                    }
                )
        except sqlite3.OperationalError:
            pass

    return {
        "nodes": nodes,
        "edges": edges,
        "meta": {
            "schema_version": 1,
            "generated_at": _now_iso(),
            "total_notes": len(nodes),
            "total_links": len(edges),
            "categories": dict(category_counts.most_common()),
            "has_toolbox_nodes": False,
        },
    }
