# brain/api/agent_config.py
"""Agent-config sync state, behavior lookup, and skill finder endpoints."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import re
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from brain.access import current_employee_identity, marks_note_access, note_visible
from brain.database import read_query
from brain.note_visibility import EXPIRED_SENTINEL, resolved_valid_until
from brain.utils.agent_config_sync import (
    MANIFEST_ID,
    OwnershipConflictError,
    SCHEMA_VERSION,
    apply_snapshot,
)

router = APIRouter(prefix="/agent-config", tags=["agent-config"])

_MAX_DOCS = 500
_MAX_SKILLS = 500
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class AgentConfigSyncRequest(BaseModel):
    commit_sha: Optional[str] = None
    branch: Optional[str] = None
    machine: Optional[str] = None
    schema_version: Optional[str] = SCHEMA_VERSION
    documents: Optional[list[dict[str, Any]]] = None
    skills: Optional[list[dict[str, Any]]] = None
    link_skills: bool = True
    max_links_per_skill: int = 8
    min_skill_sim: float = 0.50
    allow_empty: bool = False


class BehaviorRequest(BaseModel):
    task: str = ""
    scope: Optional[str] = None
    limit: int = 5


class SkillsMatchRequest(BaseModel):
    query: str = ""
    problem_note_id: Optional[str] = None
    limit: int = 8


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_admin_if_company(request: Request) -> None:
    from brain.auth_company import company_vault_enabled, require_admin

    if company_vault_enabled():
        require_admin(request)


def _reader():
    return current_employee_identity()


def _denied(reader) -> bool:
    return reader is not None and bool(getattr(reader, "denied", False))


def _expired(note: dict, today: str) -> bool:
    until = resolved_valid_until(note.get("valid_until"), note.get("tags"))
    return until == EXPIRED_SENTINEL or bool(until and until < today)


def _visible(reader, note: dict) -> bool:
    if note.get("retracted_at") is not None:
        return False
    from brain.utils.review_visibility import is_pending_or_rejected

    if is_pending_or_rejected(note):
        return False
    today = datetime.now(timezone.utc).date().isoformat()
    if _expired(note, today):
        return False
    if reader is None:
        return True
    return note_visible(reader, note)


def _parse_tags(raw: Any) -> list[str]:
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


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall((text or "").lower()))


def _overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def _rel_path(note: dict) -> str:
    raw = note.get("watched_paths")
    paths = _parse_tags(raw)
    if paths:
        return paths[0]
    source_url = str(note.get("source_url") or "")
    if source_url.startswith("agent-config:"):
        return source_url[len("agent-config:"):]
    return ""


def _role(note: dict) -> str:
    for tag in _parse_tags(note.get("tags")):
        if tag.startswith("role:"):
            return tag[len("role:"):]
    return ""


def _slug(note: dict) -> str:
    for tag in _parse_tags(note.get("tags")):
        if tag.startswith("skill:"):
            return tag[len("skill:"):]
    return str(note.get("id") or "").removeprefix("skill_")


def _trigger(note: dict) -> str:
    for line in (note.get("body") or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("Trigger/Description:"):
            return stripped.split(":", 1)[1].strip()[:300]
        if stripped.startswith("Description:"):
            return stripped.split(":", 1)[1].strip()[:300]
    return ""


def _snippet(note: dict, limit: int = 360) -> str:
    return (note.get("body") or "")[:limit]


def _all_notes() -> list[dict]:
    try:
        return read_query("SELECT * FROM notes WHERE retracted_at IS NULL ORDER BY id")
    except Exception:  # noqa: BLE001 — minimal DBs degrade to empty
        return []


def _note_by_id(note_id: str) -> Optional[dict]:
    rows = read_query("SELECT * FROM notes WHERE id = ?", (note_id,))
    return rows[0] if rows else None


def _agent_notes(reader) -> list[dict]:
    rows = read_query(
        """SELECT * FROM notes WHERE retracted_at IS NULL
           AND provenance = 'agent-config-sync' ORDER BY id"""
    )
    return [
        r for r in rows
        if "agent-config" in _parse_tags(r.get("tags")) and _visible(reader, r)
    ]


def _manifest(reader) -> tuple[dict, Optional[dict]]:
    row = _note_by_id(MANIFEST_ID)
    if row is None or not _visible(reader, row):
        return {}, None
    meta: dict = {}
    body = row.get("body") or ""
    match = re.search(r"```json\s*(\{.*?\})\s*```", body, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                meta = parsed
        except (TypeError, ValueError):
            meta = {}
    if not meta.get("synced_at"):
        meta["synced_at"] = row.get("updated_at") or row.get("last_confirmed_at")
    return meta, row


def _skill_links(reader) -> dict[str, list[dict]]:
    """skill_id -> [target notes] via applies_to (active + visible)."""
    try:
        edges = read_query(
            "SELECT source_id, target_id FROM links WHERE relation = 'applies_to'"
        )
    except Exception:  # noqa: BLE001
        return {}
    if not edges:
        return {}
    wanted = {e["target_id"] for e in edges} | {e["source_id"] for e in edges}
    by_id: dict[str, dict] = {}
    for note in _all_notes():
        if note.get("id") in wanted and _visible(reader, note):
            by_id[note["id"]] = note
    out: dict[str, list[dict]] = {}
    for edge in edges:
        skill = by_id.get(edge["source_id"])
        target = by_id.get(edge["target_id"])
        if skill is not None and target is not None:
            out.setdefault(edge["source_id"], []).append(target)
    return out


def _skill_item(note: dict, match_source: str, linked: list[dict]) -> dict:
    return {
        "note_id": note.get("id"),
        "slug": _slug(note),
        "title": note.get("title") or "",
        "trigger": _trigger(note),
        "rel_path": _rel_path(note),
        "match_source": match_source,
        "linked_notes": [
            {"note_id": t.get("id"), "title": t.get("title") or "",
             "category": t.get("category") or ""}
            for t in linked
        ],
        "read_hint": f"read_note('{note.get('id')}')",
    }


def _fts_rank(query: str) -> dict[str, int]:
    tokens = _TOKEN_RE.findall((query or "").lower())
    if not tokens:
        return {}
    fts_query = " OR ".join(f'"{t}"' for t in tokens)
    try:
        rows = read_query(
            "SELECT note_id FROM chunks WHERE chunks MATCH ? ORDER BY rank LIMIT 200",
            (fts_query,),
        )
    except Exception:  # noqa: BLE001 — keyword fallback still applies
        return {}
    return {r["note_id"]: i for i, r in enumerate(rows)}


def _ranked(candidates: list[dict], query: str) -> list[tuple[dict, float]]:
    """Rank notes by FTS hit, then token overlap with ``query``."""
    if not query.strip():
        return [(n, 0.0) for n in candidates]
    q_tokens = _tokens(query)
    fts = _fts_rank(query)
    scored: list[tuple[dict, float, int]] = []
    for note in candidates:
        note_tokens = _tokens(f"{note.get('title') or ''} {note.get('body') or ''}")
        score = _overlap(q_tokens, note_tokens)
        in_fts = note.get("id") in fts
        if score > 0 or in_fts:
            scored.append((note, score, 0 if in_fts else 1))
    scored.sort(key=lambda t: (t[2], -t[1], str(t[0].get("id") or "")))
    return [(n, s) for n, s, _ in scored]


def _skills_catalog(reader, notes: list[dict]) -> list[dict]:
    links = _skill_links(reader)
    items = []
    for note in notes:
        if note.get("category") != "skill":
            continue
        linked = links.get(note.get("id") or "", [])
        items.append({
            "note_id": note.get("id"),
            "slug": _slug(note),
            "title": note.get("title") or "",
            "trigger": _trigger(note),
            "rel_path": _rel_path(note),
            "linked_problem_count": sum(1 for t in linked if t.get("category") == "problem"),
            "linked_solution_count": sum(1 for t in linked if t.get("category") == "solution"),
        })
    return items


def _empty_state() -> dict:
    return {
        "commit_sha": None, "branch": None, "machine": None, "synced_at": None,
        "documents_count": 0, "skills_count": 0, "documents": [], "skills": [],
    }


def _build_state(reader) -> dict:
    if _denied(reader):
        return _empty_state()
    meta, _row = _manifest(reader)
    notes = _agent_notes(reader)
    documents = []
    for note in notes:
        if note.get("id") == MANIFEST_ID or note.get("category") == "skill":
            continue
        documents.append({
            "note_id": note.get("id"),
            "title": note.get("title") or "",
            "category": note.get("category") or "",
            "role": _role(note),
            "rel_path": _rel_path(note),
            "updated_at": note.get("updated_at"),
        })
    skills = _skills_catalog(reader, notes)
    return {
        "commit_sha": meta.get("commit_sha"),
        "branch": meta.get("branch"),
        "machine": meta.get("machine"),
        "synced_at": meta.get("synced_at"),
        "documents_count": len(documents),
        "skills_count": len(skills),
        "documents": documents,
        "skills": skills,
    }


def _scope_variants(scope: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return (exact_tag_slugs, text_variants).

    Short slugs (e.g. ``c`` from ``C++``) are checked only as exact
    ``scope:<slug>`` tags and never as substring matches in title/body.
    """
    s = (scope or "").strip().lower()
    if not s:
        return (), ()
    slug_dash = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    slug_under = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    exact_tags = tuple(dict.fromkeys(v for v in (s, slug_dash, slug_under) if v))
    raw = [
        s,
        s.replace("-", "_"),
        s.replace("_", "-"),
        s.replace("-", " "),
        s.replace("_", " "),
    ]
    if len(slug_dash) >= 2:
        raw.append(slug_dash)
    if len(slug_under) >= 2:
        raw.append(slug_under)
    text_vars = tuple(dict.fromkeys(v for v in raw if v))
    return exact_tags, text_vars


def _note_matches_scope(note: dict, scope_spec: tuple[tuple[str, ...], tuple[str, ...]]) -> bool:
    exact_tags, text_vars = scope_spec
    if not exact_tags and not text_vars:
        return True
    tags = [t.lower() for t in _parse_tags(note.get("tags"))]
    for slug in exact_tags:
        if f"scope:{slug}" in tags:
            return True
    for v in text_vars:
        if any(v in t for t in tags):
            return True
    haystack = f"{note.get('title') or ''} {note.get('body') or ''} {_rel_path(note)}".lower()
    return any(v in haystack for v in text_vars)


def _build_behavior(task: str, scope: Optional[str], limit: int) -> dict:
    reader = _reader()
    limit = max(1, min(int(limit or 5), 50))
    if _denied(reader):
        return {
            "state": {"commit_sha": None, "branch": None, "synced_at": None, "skills_count": 0},
            "hard_rules": [], "applicable_policies": [], "recommended_skills": [],
        }
    task_q = (task or "").strip()
    scope_q = (scope or "").strip()
    scope_vars = _scope_variants(scope_q)
    query = task_q or scope_q
    meta, _row = _manifest(reader)
    agent_notes = _agent_notes(reader)
    by_id = {n.get("id"): n for n in agent_notes}
    skills = [n for n in agent_notes if n.get("category") == "skill"]
    state = {
        "commit_sha": meta.get("commit_sha"),
        "branch": meta.get("branch"),
        "synced_at": meta.get("synced_at"),
        "skills_count": len(skills),
    }

    def _rule_item(note: dict) -> dict:
        return {
            "note_id": note.get("id"), "title": note.get("title") or "",
            "category": note.get("category") or "", "role": _role(note),
            "rel_path": _rel_path(note), "snippet": _snippet(note),
            "updated_at": note.get("updated_at"),
        }

    hard_rules: list[dict] = []
    for pinned in ("agent_config_rules", "agent_config_main"):
        note = by_id.get(pinned)
        if note is not None:
            hard_rules.append(_rule_item(note))
    if query and len(hard_rules) < limit:
        pref_lessons = [
            n for n in _all_notes()
            if n.get("category") in ("preference", "lesson")
            and not str(n.get("id") or "").startswith("agent_config_")
            and _visible(reader, n)
            and _note_matches_scope(n, scope_vars)
        ]
        for note, _score in _ranked(pref_lessons, query):
            if len(hard_rules) >= limit:
                break
            hard_rules.append(_rule_item(note))
    hard_rules = hard_rules[:limit]

    policy_pool = [
        n for n in agent_notes
        if n.get("id") not in (MANIFEST_ID, "agent_config_rules", "agent_config_main")
        and n.get("category") != "skill"
        and _note_matches_scope(n, scope_vars)
    ]
    if query:
        policies = [_rule_item(n) for n, _s in _ranked(policy_pool, query)[:limit]]
    else:
        policies = [_rule_item(n) for n in policy_pool[:limit]]

    # Recommended skills: direct matches blended with 1-hop linked skills, filtered by scope when given.
    links = _skill_links(reader)
    scoped_skills = (
        [
            n for n in skills
            if _note_matches_scope(n, scope_vars)
            or any(_note_matches_scope(t, scope_vars) for t in links.get(n.get("id") or "", []))
        ]
        if scope_q else skills
    )
    direct_scores: dict[str, float] = {}
    if query:
        for note, score in _ranked(scoped_skills, query):
            direct_scores[note["id"]] = score
    linked_scores: dict[str, tuple[float, str, dict]] = {}
    if query:
        problem_pool = [
            n for n in _all_notes()
            if n.get("category") in ("problem", "solution")
            and _visible(reader, n)
            and _note_matches_scope(n, scope_vars)
        ]
        top_targets = _ranked(problem_pool, task_q or query)[:5]
        for target, tscore in top_targets:
            for skill_note in scoped_skills:
                if any(t.get("id") == target.get("id") for t in links.get(skill_note.get("id") or "", [])):
                    source = "linked_problem" if target.get("category") == "problem" else "linked_solution"
                    prev = linked_scores.get(skill_note["id"])
                    if prev is None or tscore > prev[0]:
                        linked_scores[skill_note["id"]] = (tscore, source, target)
    combined: list[tuple[dict, float, str]] = []
    for note in scoped_skills:
        nid = note.get("id") or ""
        dscore = direct_scores.get(nid, 0.0)
        lscore, lsource, _t = linked_scores.get(nid, (0.0, "", None))
        if dscore <= 0 and lscore <= 0:
            continue
        if lscore > dscore:
            combined.append((note, lscore, lsource))
        else:
            combined.append((note, dscore, "direct"))
    combined.sort(key=lambda t: (-t[1], 0 if t[2] == "direct" else 1, str(t[0].get("id") or "")))
    recommended = [
        _skill_item(note, source, links.get(note.get("id") or "", []))
        for note, _s, source in combined[:limit]
    ]

    return {
        "state": state,
        "hard_rules": hard_rules,
        "applicable_policies": policies,
        "recommended_skills": recommended,
    }


def _build_skills_match(query: str, problem_note_id: Optional[str], limit: int) -> dict:
    reader = _reader()
    limit = max(1, min(int(limit or 8), 50))
    empty = {"skills": [], "query": query or "", "problem_note_id": problem_note_id}
    if _denied(reader):
        return empty
    agent_notes = _agent_notes(reader)
    skills = [n for n in agent_notes if n.get("category") == "skill"]
    links = _skill_links(reader)
    items: list[dict] = []
    seen: set[str] = set()

    problem = None
    texts: list[str] = []
    if query and query.strip():
        texts.append(query.strip())
    if problem_note_id:
        row = _note_by_id(problem_note_id)
        if row is None or not _visible(reader, row):
            return empty
        problem = row
        texts.append(f"{row.get('title') or ''} {row.get('body') or ''}".strip())
        for note in skills:
            linked = links.get(note.get("id") or "", [])
            if any(t.get("id") == problem_note_id for t in linked):
                source = (
                    "linked_problem" if problem.get("category") == "problem"
                    else "linked_solution" if problem.get("category") == "solution"
                    else "direct"
                )
                items.append(_skill_item(note, source, linked))
                seen.add(note.get("id") or "")
                if len(items) >= limit:
                    break
    if len(items) < limit:
        combined_query = " ".join(texts)
        if combined_query.strip():
            for note, _score in _ranked(skills, combined_query):
                if note.get("id") in seen:
                    continue
                items.append(_skill_item(note, "direct", links.get(note.get("id") or "", [])))
                seen.add(note.get("id") or "")
                if len(items) >= limit:
                    break
    return {"skills": items[:limit], "query": query or "", "problem_note_id": problem_note_id}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/sync")
async def sync_agent_config(request: Request, req: AgentConfigSyncRequest) -> dict:
    _require_admin_if_company(request)
    if req.documents is None or req.skills is None:
        raise HTTPException(
            status_code=400,
            detail="sync payload must include both 'documents' and 'skills' lists",
        )
    if len(req.documents) > _MAX_DOCS:
        raise HTTPException(status_code=413, detail=f"max {_MAX_DOCS} documents per sync")
    if len(req.skills) > _MAX_SKILLS:
        raise HTTPException(status_code=413, detail=f"max {_MAX_SKILLS} skills per sync")
    snapshot = {
        "schema_version": req.schema_version,
        "commit_sha": req.commit_sha,
        "branch": req.branch,
        "machine": req.machine,
        "documents": req.documents,
        "skills": req.skills,
    }
    try:
        return await asyncio.to_thread(
            apply_snapshot,
            snapshot,
            link_skills=req.link_skills,
            max_links_per_skill=req.max_links_per_skill,
            min_skill_sim=req.min_skill_sim,
            allow_empty=req.allow_empty,
        )
    except OwnershipConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/state")
@marks_note_access
async def agent_config_state() -> dict:
    return _build_state(_reader())


@router.get("/behavior")
@marks_note_access
async def get_behavior(
    task: str = Query(""), scope: Optional[str] = Query(None), limit: int = Query(5)
) -> dict:
    return _build_behavior(task, scope, limit)


@router.post("/behavior")
@marks_note_access
async def post_behavior(req: BehaviorRequest) -> dict:
    return _build_behavior(req.task, req.scope, req.limit)


@router.get("/skills")
@marks_note_access
async def list_skills(
    query: str = Query(""),
    problem_note_id: Optional[str] = Query(None),
    limit: int = Query(8),
) -> dict:
    return _build_skills_match(query, problem_note_id, limit)


@router.post("/skills/match")
@marks_note_access
async def match_skills(req: SkillsMatchRequest) -> dict:
    return _build_skills_match(req.query, req.problem_note_id, req.limit)


_AUDIT_CATEGORIES = frozenset({"rule", "skill", "principle", "preference", "lesson"})
_POS_DIRECTIVE_RE = re.compile(r"\b(?:always|must|require|prefer|enable|enforce)\b")
_NEG_DIRECTIVE_RE = re.compile(r"\b(?:never|do not|don't|avoid|forbid|disable|prohibit)\b")
_NEGATED_POS_RE = re.compile(
    r"\b(?:never|do not|don't|avoid|forbid|prohibit)\s+(?:to\s+)?(?:always|must|require|prefer|enable|enforce)\b"
)
_AUDIT_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "will", "would", "should", "could", "can", "may",
        "might", "into", "over", "under", "about", "after", "before", "when",
        "where", "while", "only", "also", "then", "than", "them", "they", "their",
        "there", "here", "what", "which", "who", "whom", "your", "our", "all",
        "any", "each", "more", "most", "other", "some", "such", "own", "same",
        "too", "very", "just", "use", "used", "using", "make", "made", "keep",
        "run", "set", "get", "add", "put", "via", "per", "not", "yes", "non",
        "always", "must", "require", "requires", "required", "prefer", "prefers",
        "preferred", "enable", "enabled", "enforce", "enforced", "never", "do",
        "don", "dont", "avoid", "forbid", "disable", "disabled", "prohibit",
        "skill", "rule", "note", "lesson", "preference", "principle", "description",
        "trigger",
    }
)


def _full_description(note: dict) -> str:
    body = note.get("body") or ""
    lines = body.splitlines()
    for line in lines:
        stripped = line.strip()
        for prefix in ("Trigger/Description:", "Description:", "description:"):
            if stripped.startswith(prefix):
                return stripped.split(":", 1)[1].strip()
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return stripped
    return ""


def _domain_tokens(note: dict) -> set[str]:
    text = f"{note.get('title') or ''} {note.get('body') or ''}".lower()
    return {t for t in _TOKEN_RE.findall(text) if t not in _AUDIT_STOPWORDS}


def _directive_polarity(note: dict) -> Optional[str]:
    text = f"{note.get('title') or ''} {note.get('body') or ''}".lower()
    has_neg = bool(_NEG_DIRECTIVE_RE.search(text))
    cleaned_for_pos = _NEGATED_POS_RE.sub(" ", text)
    has_pos = bool(_POS_DIRECTIVE_RE.search(cleaned_for_pos))
    if has_pos and not has_neg:
        return "pos"
    if has_neg and not has_pos:
        return "neg"
    return None


@router.get("/audit")
@marks_note_access
async def agent_config_audit(
    max_description_chars: int = Query(default=220, ge=40, le=2000),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict:
    """Audit visible skills for bloated descriptions and note tensions."""
    reader = _reader()
    if _denied(reader):
        return {
            "bloated_descriptions": [],
            "potential_tensions": [],
            "summary": {
                "skills_audited": 0,
                "bloated_count": 0,
                "tension_count": 0,
            },
        }

    visible_notes = [n for n in _all_notes() if _visible(reader, n)]
    visible_by_id = {n["id"]: n for n in visible_notes if n.get("id")}

    skills = [
        n for n in visible_notes if (n.get("category") or "").lower() == "skill"
    ]
    bloated: list[dict] = []
    for note in skills:
        desc = _full_description(note)
        if len(desc) > max_description_chars:
            bloated.append(
                {
                    "note_id": note.get("id"),
                    "slug": _slug(note),
                    "title": note.get("title") or "",
                    "rel_path": _rel_path(note),
                    "description_chars": len(desc),
                    "max_description_chars": max_description_chars,
                    "excerpt": desc[:200],
                }
            )
    bloated.sort(key=lambda item: (-item["description_chars"], str(item["note_id"] or "")))

    tensions_by_pair: dict[tuple[str, str], dict] = {}

    # 1. Explicit contradicts links between visible notes.
    try:
        edges = read_query(
            "SELECT source_id, target_id FROM links WHERE relation = 'contradicts'"
        )
    except Exception:  # noqa: BLE001 — minimal DBs degrade gracefully
        edges = []
    for edge in edges or []:
        src = edge.get("source_id")
        tgt = edge.get("target_id")
        if not src or not tgt or src == tgt:
            continue
        if src not in visible_by_id or tgt not in visible_by_id:
            continue
        a_id, b_id = (src, tgt) if src < tgt else (tgt, src)
        pair = (a_id, b_id)
        if pair not in tensions_by_pair:
            note_a = visible_by_id[a_id]
            note_b = visible_by_id[b_id]
            tensions_by_pair[pair] = {
                "note_a": a_id,
                "note_b": b_id,
                "title_a": note_a.get("title") or "",
                "title_b": note_b.get("title") or "",
                "reason": "explicit_contradicts_link",
                "shared_tokens": [],
                "overlap": 1.0,
            }

    # 2. Opposing directive polarity across rule/skill/principle/preference/lesson notes.
    audit_pool = [
        n
        for n in visible_notes
        if n.get("id") and (n.get("category") or "").lower() in _AUDIT_CATEGORIES
    ]
    prepared = []
    for note in audit_pool:
        pol = _directive_polarity(note)
        if pol is None:
            continue
        toks = _domain_tokens(note)
        if len(toks) < 2:
            continue
        prepared.append((note, pol, toks))

    for i in range(len(prepared)):
        note_i, pol_i, toks_i = prepared[i]
        id_i = note_i["id"]
        for j in range(i + 1, len(prepared)):
            note_j, pol_j, toks_j = prepared[j]
            if pol_i == pol_j:
                continue
            id_j = note_j["id"]
            a_id, b_id = (id_i, id_j) if id_i < id_j else (id_j, id_i)
            pair = (a_id, b_id)
            if pair in tensions_by_pair:
                continue
            shared = toks_i & toks_j
            if len(shared) < 2:
                continue
            min_overlap = len(shared) / min(len(toks_i), len(toks_j))
            jaccard = len(shared) / len(toks_i | toks_j)
            if max(jaccard, min_overlap) < 0.35:
                continue
            note_a = visible_by_id[a_id]
            note_b = visible_by_id[b_id]
            tensions_by_pair[pair] = {
                "note_a": a_id,
                "note_b": b_id,
                "title_a": note_a.get("title") or "",
                "title_b": note_b.get("title") or "",
                "reason": "opposing_directives",
                "shared_tokens": sorted(shared)[:10],
                "overlap": round(max(jaccard, min_overlap), 3),
            }

    tensions = sorted(
        tensions_by_pair.values(),
        key=lambda item: (
            0 if item["reason"] == "explicit_contradicts_link" else 1,
            str(item["note_a"]),
            str(item["note_b"]),
        ),
    )

    return {
        "bloated_descriptions": bloated[:limit],
        "potential_tensions": tensions[:limit],
        "summary": {
            "skills_audited": len(skills),
            "bloated_count": len(bloated),
            "tension_count": len(tensions),
        },
    }
