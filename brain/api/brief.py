"""Cross-agent project brief: compact scope context in ~1,000 tokens."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, Query

from brain.access import current_employee_identity, marks_note_access, note_visible
from brain.database import read_query
from brain.models import BriefRequest, BriefResponse
from brain.note_visibility import EXPIRED_SENTINEL, resolved_valid_until

router = APIRouter(prefix="/brief", tags=["brief"])


def _try_queries(queries):
    """First query that succeeds wins; [] when every variant fails."""
    for sql, params in queries:
        try:
            return [dict(r) for r in read_query(sql, params)]
        except Exception:  # noqa: BLE001 — brief degrades per-section
            continue
    return []


def _visible(reader, note: dict) -> bool:
    if note.get("retracted_at") is not None:
        return False
    from brain.utils.review_visibility import is_pending_or_rejected

    if is_pending_or_rejected(note):
        return False
    if reader is None:
        return True
    return note_visible(reader, note)


def _parse_tags(raw) -> list:
    if isinstance(raw, list):
        return [t for t in raw if isinstance(t, str)]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return []
        if isinstance(parsed, list):
            return [t for t in parsed if isinstance(t, str)]
    return []


def _expired(note: dict, today: str) -> bool:
    until = resolved_valid_until(note.get("valid_until"), note.get("tags"))
    return until == EXPIRED_SENTINEL or bool(until and until < today)


def _parse_stamp(value):
    if not value:
        return None
    try:
        stamp = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp


def _fetch_by_categories(categories):
    placeholders = ",".join("?" for _ in categories)
    return _try_queries(
        [
            (
                f"SELECT * FROM notes WHERE retracted_at IS NULL "
                f"AND COALESCE(review_status, 'approved') = 'approved' "
                f"AND category IN ({placeholders}) ORDER BY updated_at DESC LIMIT 500",
                tuple(categories),
            ),
            (
                f"SELECT * FROM notes WHERE retracted_at IS NULL "
                f"AND category IN ({placeholders}) ORDER BY updated_at DESC LIMIT 500",
                tuple(categories),
            ),
            (
                f"SELECT * FROM notes WHERE category IN ({placeholders}) "
                f"ORDER BY updated_at DESC LIMIT 500",
                tuple(categories),
            ),
        ]
    )


def _fetch_by_ids(note_ids):
    if not note_ids:
        return {}
    placeholders = ",".join("?" for _ in note_ids)
    rows = _try_queries(
        [
            (
                f"SELECT * FROM notes WHERE retracted_at IS NULL AND id IN ({placeholders})",
                tuple(note_ids),
            ),
            (f"SELECT * FROM notes WHERE id IN ({placeholders})", tuple(note_ids)),
        ]
    )
    return {r["id"]: r for r in rows if r.get("id")}


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _hub_ids(scope: str, scope_lower: str, reader) -> set:
    if not scope:
        return set()
    like = f"%{_escape_like(scope_lower)}%"
    rows = _try_queries(
        [
            (
                "SELECT * FROM notes WHERE retracted_at IS NULL "
                "AND (id = ? OR lower(title) LIKE ? ESCAPE '\\' OR lower(tags) LIKE ? ESCAPE '\\')",
                (scope, like, like),
            ),
            (
                "SELECT * FROM notes "
                "WHERE id = ? OR lower(title) LIKE ? ESCAPE '\\' OR lower(tags) LIKE ? ESCAPE '\\'",
                (scope, like, like),
            ),
        ]
    )
    return {r["id"] for r in rows if r.get("id") and _visible(reader, r)}


def _links(relation: str):
    return _try_queries(
        [
            (
                "SELECT source_id, target_id FROM links WHERE relation = ?",
                (relation,),
            )
        ]
    )


def _scope_match(note: dict, scope_lower: str, hub_ids: set, applies_to: dict) -> bool:
    if not scope_lower:
        return False
    if hub_ids and applies_to.get(note.get("id")) and applies_to[note["id"]] & hub_ids:
        return True
    if any(scope_lower in tag.lower() for tag in _parse_tags(note.get("tags"))):
        return True
    title = (note.get("title") or "").lower()
    body = (note.get("body") or "").lower()
    return scope_lower in title or scope_lower in body


def _note_item(note: dict, snippet_len: int = 280) -> dict:
    return {
        "note_id": note.get("id"),
        "title": note.get("title") or "",
        "category": note.get("category") or "",
        "snippet": (note.get("body") or "")[:snippet_len],
        "provenance": note.get("provenance"),
        "updated_at": note.get("updated_at"),
        "valid_until": note.get("valid_until"),
    }


def _is_failed_path(note: dict) -> bool:
    if (note.get("category") or "").lower() == "failed-path":
        return True
    tags = {t.lower() for t in _parse_tags(note.get("tags"))}
    return "failed-path" in tags or "polarity:failed-path" in tags


def _playbook_items(
    scope_lower: str, limit: int, reader, include_checks: bool = False
) -> list:
    # Playbooks have no per-employee rights columns; fail closed for non-admin
    # company employees while remaining available to personal and admin readers.
    if reader is not None and not reader.admin:
        return []
    rows = _try_queries(
        [("SELECT * FROM playbooks WHERE status = 'approved' ORDER BY updated_at DESC", ())]
    )
    items = []
    for row in rows:
        haystack = " ".join(
            str(row.get(key) or "")
            for key in ("slug", "title", "domain", "reasoning", "trigger_keywords", "steps_json")
        ).lower()
        if scope_lower and scope_lower not in haystack:
            continue
        steps = []
        try:
            parsed = json.loads(row.get("steps_json") or "[]")
        except (TypeError, ValueError):
            parsed = []
        if isinstance(parsed, list):
            steps = [s for s in parsed if isinstance(s, str)]
        snippet = (row.get("reasoning") or " ".join(steps))[:280]
        entry = {
            "kind": "playbook",
            "slug": row.get("slug"),
            "title": row.get("title") or "",
            "domain": row.get("domain") or "",
            "status": row.get("status") or "",
            "snippet": snippet,
            "updated_at": row.get("updated_at"),
        }
        if include_checks:
            checks = []
            try:
                parsed_checks = json.loads(row.get("checks_json") or "[]")
            except (TypeError, ValueError):
                parsed_checks = []
            if isinstance(parsed_checks, list):
                checks = [c for c in parsed_checks if isinstance(c, str)]
            entry["checks"] = checks
        items.append(entry)
    if include_checks:
        items.sort(key=lambda item: 0 if item.get("checks") else 1)
    return items[:limit]


def _build_brief(scope: str, limit: int, mode: str = "default") -> BriefResponse:
    scope = (scope or "").strip()
    scope_lower = scope.lower()
    limit = max(1, min(int(limit or 5), 20))
    mode = mode if mode in ("default", "plan", "review") else "default"
    planning_mode = mode in ("plan", "review")
    empty = BriefResponse(
        scope=scope,
        mode=mode,
        principles=[],
        preferences_and_rules=[],
        procedures_and_playbooks=[],
        active_handoffs=[],
        solved_problems=[],
        applicable_skills=[],
    )
    reader = current_employee_identity()
    if reader is not None and reader.denied:
        return empty

    now = datetime.now(timezone.utc)
    today = now.date().isoformat()
    notes = _fetch_by_categories(
        [
            "preference",
            "lesson",
            "procedure",
            "handoff",
            "problem",
            "skill",
            "solution",
            "principle",
            "failed-path",
        ]
    )
    notes = [n for n in notes if _visible(reader, n)]
    hub_ids = _hub_ids(scope, scope_lower, reader)
    applies_to: dict = {}
    for edge in _links("applies_to"):
        src, tgt = edge.get("source_id"), edge.get("target_id")
        if src and tgt:
            applies_to.setdefault(src, set()).add(tgt)
            applies_to.setdefault(tgt, set()).add(src)

    def scoped(note):
        return _scope_match(note, scope_lower, hub_ids, applies_to)

    # 0. Principles: active, visible, non-expired principle notes (scoped first,
    # then global active principles).
    principle_notes = [
        n
        for n in notes
        if n.get("category") == "principle" and not _expired(n, today)
    ]
    scoped_principles = [n for n in principle_notes if scoped(n)]
    scoped_principle_ids = {n.get("id") for n in scoped_principles}
    other_principles = [
        n for n in principle_notes if n.get("id") not in scoped_principle_ids
    ]
    principle_cap = max(limit, 16) if planning_mode else limit
    principles = [
        _note_item(n) for n in (scoped_principles + other_principles)[:principle_cap]
    ]

    # 1. Preferences and rules: scoped, then global standing preferences.
    # In plan/review mode, surface scoped failed-path gotchas ahead of global preferences.
    pref_lesson = [n for n in notes if n.get("category") in ("preference", "lesson")]
    scoped_pref = [n for n in pref_lesson if scoped(n)]
    scoped_ids = {n.get("id") for n in scoped_pref}
    global_pref = [
        n
        for n in pref_lesson
        if n.get("category") == "preference" and n.get("id") not in scoped_ids
    ]
    if planning_mode:
        scoped_failed = [
            n
            for n in notes
            if _is_failed_path(n) and scoped(n) and not _expired(n, today)
        ]
        ordered_prefs = []
        seen_pref_ids: set = set()
        for n in scoped_failed + scoped_pref + global_pref:
            nid = n.get("id")
            if nid in seen_pref_ids:
                continue
            seen_pref_ids.add(nid)
            ordered_prefs.append(n)
        preferences = [_note_item(n) for n in ordered_prefs[:limit]]
    else:
        preferences = [_note_item(n) for n in (scoped_pref + global_pref)[:limit]]

    # 2. Procedures and playbooks.
    procedures = _playbook_items(
        scope_lower, limit, reader, include_checks=planning_mode
    )
    if len(procedures) < limit:
        for note in notes:
            if note.get("category") == "procedure" and scoped(note):
                procedures.append(_note_item(note))
                if len(procedures) >= limit:
                    break
    procedures = procedures[:limit]

    # 3. Active handoffs from the last 14 days, not expired.
    handoffs = []
    cutoff = now - timedelta(days=14)
    for note in notes:
        if note.get("category") != "handoff" or not scoped(note) or _expired(note, today):
            continue
        stamp = _parse_stamp(note.get("updated_at")) or _parse_stamp(note.get("created_at"))
        if stamp is None or stamp < cutoff:
            continue
        handoffs.append(_note_item(note))
        if len(handoffs) >= limit:
            break

    # 4. Solved problems: scoped problems with active solution_to links.
    # In plan/review mode, also append unresolved scoped failed-path / problem gotchas.
    solution_map: dict = {}
    for edge in _links("solution_to"):
        src, tgt = edge.get("source_id"), edge.get("target_id")
        if src and tgt:
            solution_map.setdefault(src, []).append(tgt)
            solution_map.setdefault(tgt, []).append(src)
    solution_ids = sorted({oid for ids in solution_map.values() for oid in ids})
    solution_meta = _fetch_by_ids(solution_ids)
    solved = []
    solved_ids: set = set()
    for note in notes:
        if note.get("category") != "problem" or not scoped(note) or _expired(note, today):
            continue
        linked = []
        for oid in solution_map.get(note.get("id"), []):
            sol = solution_meta.get(oid)
            if sol is None or not _visible(reader, sol):
                continue
            linked.append(
                {
                    "note_id": oid,
                    "title": sol.get("title") or "",
                    "category": sol.get("category") or "",
                    "snippet": (sol.get("body") or "")[:240],
                }
            )
            if len(linked) >= 2:
                break
        if not linked:
            continue
        item = _note_item(note)
        item["solutions"] = linked
        solved.append(item)
        solved_ids.add(note.get("id"))
        if len(solved) >= limit:
            break

    if planning_mode and len(solved) < limit:
        for note in notes:
            nid = note.get("id")
            if nid in solved_ids or not scoped(note) or _expired(note, today):
                continue
            if not (note.get("category") == "problem" or _is_failed_path(note)):
                continue
            item = _note_item(note)
            item["solutions"] = []
            item["gotcha"] = True
            solved.append(item)
            solved_ids.add(nid)
            if len(solved) >= limit:
                break

    # 5. Applicable skills: scoped skill notes, or skills linked via
    # applies_to to any scoped problem/solution note.
    scoped_ps_ids = {
        n.get("id")
        for n in notes
        if n.get("category") in ("problem", "solution") and scoped(n)
    }
    applicable_skills = []
    seen_skill_ids: set = set()
    for note in notes:
        if note.get("category") != "skill" or _expired(note, today):
            continue
        nid = note.get("id")
        if not nid or nid in seen_skill_ids:
            continue
        linked = applies_to.get(nid) or set()
        if scoped(note) or (linked & scoped_ps_ids):
            seen_skill_ids.add(nid)
            applicable_skills.append(_note_item(note))
            if len(applicable_skills) >= limit:
                break

    return BriefResponse(
        scope=scope,
        mode=mode,
        principles=principles,
        preferences_and_rules=preferences,
        procedures_and_playbooks=procedures,
        active_handoffs=handoffs,
        solved_problems=solved,
        applicable_skills=applicable_skills,
    )


@router.post("")
@router.post("/")
@marks_note_access
async def post_brief(req: BriefRequest) -> BriefResponse:
    return _build_brief(req.scope, req.limit, mode=req.mode)


@router.get("")
@router.get("/")
@marks_note_access
async def get_brief(
    scope: str = Query(...),
    limit: int = Query(5),
    mode: Literal["default", "plan", "review"] = Query("default"),
) -> BriefResponse:
    return _build_brief(scope, limit, mode=mode)
