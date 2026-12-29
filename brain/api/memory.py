# brain/api/memory.py
"""Paths & working memory -- context bookmarks accessible from any device."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from typing import Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from brain.access import (
    access_clause,
    current_employee_identity,
    marks_note_access,
    row_allowed,
)
from brain.database import read_query, write_query
from brain.models import ContextPath, WorkingMemory, NotePreview

router = APIRouter(prefix="/memory", tags=["memory"])


def _strip_review_filter(sql: str) -> str:
    """Remove only review_status clauses while keeping retracted_at and access checks."""
    cleaned = re.sub(
        r"\s+AND\s+COALESCE\((?:[a-z]+\.)?review_status,\s*'approved'\)\s*=\s*'approved'",
        "",
        sql,
    )
    cleaned = cleaned.replace(", review_status", "")
    return cleaned


def _notes_query(sql: str, fallback_sql: str, params: tuple):
    """Prefer retracted_at + review_status filter.

    On databases that already have retracted_at but not yet review_status,
    retry without ONLY the review_status predicate so retraction and access
    checks stay enforced. Use the fallback only if both fields are absent.
    """
    try:
        return read_query(sql, params)
    except sqlite3.OperationalError as exc:
        message = str(exc).lower()
        if "no such column" not in message:
            raise
        if "review_status" in message:
            without_review = _strip_review_filter(sql)
            if without_review != sql:
                try:
                    return read_query(without_review, params)
                except sqlite3.OperationalError as inner:
                    inner_msg = str(inner).lower()
                    if "no such column" in inner_msg and "retracted_at" in inner_msg:
                        return read_query(fallback_sql, params)
                    raise
        if "retracted_at" in message:
            # Partially migrated databases can still have review_status.
            # Keep the review and access filters when only retraction is absent.
            without_retraction = re.sub(
                r"\b(?:[a-z]+\.)?retracted_at IS NULL", "1=1", sql
            ).replace(", retracted_at,", ",")
            if without_retraction == sql:
                raise
            try:
                return read_query(without_retraction, params)
            except sqlite3.OperationalError as inner:
                detail = str(inner).lower()
                if "no such column" in detail and "review_status" in detail:
                    return read_query(fallback_sql, params)
                raise
        raise


def _visible_note_row(note_id: str, columns: str):
    extra = ""
    if current_employee_identity() is not None:
        extra = (
            ", sensitivity, publication_state, project_ids, division, "
            "reader_grants, valid_until"
        )
    rows = _notes_query(
        f"SELECT {columns}, retracted_at, review_status{extra} FROM notes WHERE id = ?",
        f"SELECT {columns} FROM notes WHERE id = ?",
        (note_id,),
    )
    from brain.utils.review_visibility import is_pending_or_rejected

    if (
        not rows
        or rows[0].get("retracted_at")
        or is_pending_or_rejected(rows[0])
        or not row_allowed(rows[0])
    ):
        return None
    return rows[0]


# Address-only index titles (flagged issue text stays full-length in DB / WM).
CONTEXT_INDEX_TITLE_MAX = 160
_RESOLVE_CONTEXT_LIMIT = 8
_CONTEXT_INDEX_KEYS = ("paths", "flagged_issues", "tools", "hubs")


class SavePathRequest(BaseModel):
    name: str
    note_ids: List[str] = []
    search_query: str = ""
    auto_expire_days: int = 30


class ResolveContextRequest(BaseModel):
    query: str
    cwd: Optional[str] = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/save-path")
async def save_path(req: SavePathRequest):
    """Save a context bookmark."""
    now = datetime.now(timezone.utc).isoformat()
    existing = read_query("SELECT name FROM paths WHERE name = ?", (req.name,))
    if existing:
        write_query(
            """UPDATE paths SET note_ids = ?, search_query = ?, auto_expire_days = ?
               WHERE name = ?""",
            (json.dumps(req.note_ids), req.search_query, req.auto_expire_days, req.name),
        )
    else:
        write_query(
            """INSERT INTO paths
               (name, note_ids, search_query, recall_count, auto_expire_days,
                created_at, last_recalled)
               VALUES (?, ?, ?, 0, ?, ?, ?)""",
            (req.name, json.dumps(req.note_ids), req.search_query, req.auto_expire_days, now, now),
        )
    return {"status": "saved", "name": req.name}


@router.get("/recall-path/{name}")
@marks_note_access
async def recall_path(name: str):
    """Recall a saved context path -- loads full note content."""
    rows = read_query("SELECT * FROM paths WHERE name = ?", (name,))
    if not rows:
        return {"error": "Path '{}' not found".format(name)}

    path = rows[0]
    now = datetime.now(timezone.utc).isoformat()
    write_query(
        "UPDATE paths SET recall_count = recall_count + 1, last_recalled = ? WHERE name = ?",
        (now, name),
    )

    note_ids = json.loads(path["note_ids"] or "[]")
    notes = []
    for nid in note_ids:
        note = _visible_note_row(nid, "id, title, category, body")
        if note:
            notes.append(dict(note))

    return {
        "name": path["name"],
        "notes": notes,
        "search_query": path["search_query"],
        "recall_count": path["recall_count"] + 1,
    }


@router.get("/list-paths")
@marks_note_access
async def list_paths():
    """List all saved paths."""
    rows = read_query(
        "SELECT name, recall_count, last_recalled, auto_expire_days "
        "FROM paths ORDER BY recall_count DESC"
    )
    return [dict(r) for r in rows]


@router.get("/notes-by-category")
@marks_note_access
async def notes_by_category(
    category: str,
    limit: int = 100,
    offset: int = 0,
    include_body: bool = False,
):
    """Paginated list of notes whose `category` matches exactly.

    Used by scripts/backfill_classification.py to walk legacy-category notes
    (references / projects / solutions / tool / general / ...) for re-tagging
    against the 5-axis taxonomy. Excluded from working_memory; this is a
    bulk-walk endpoint, not an interactive recall path.
    """
    if limit < 1 or limit > 1000:
        raise HTTPException(status_code=400, detail="limit must be in [1, 1000]")
    if offset < 0:
        raise HTTPException(status_code=400, detail="offset must be >= 0")

    clause, clause_params = access_clause()
    total_row = _notes_query(
        f"SELECT COUNT(*) AS c FROM notes WHERE category = ? AND retracted_at IS NULL AND COALESCE(review_status, 'approved') = 'approved' AND ({clause})",
        "SELECT COUNT(*) AS c FROM notes WHERE category = ?",
        (category, *clause_params),
    )
    total = total_row[0]["c"] if total_row else 0

    cols = "id, title, category, tags, strength"
    if include_body:
        cols += ", body"

    rows = _notes_query(
        f"SELECT {cols} FROM notes WHERE category = ? AND retracted_at IS NULL AND COALESCE(review_status, 'approved') = 'approved' AND ({clause}) ORDER BY id LIMIT ? OFFSET ?",
        f"SELECT {cols} FROM notes WHERE category = ? ORDER BY id LIMIT ? OFFSET ?",
        (category, *clause_params, limit, offset),
    )
    return {
        "category": category,
        "total": total,
        "offset": offset,
        "limit": limit,
        "notes": [dict(r) for r in rows],
    }


@router.get("/working-memory")
@marks_note_access
async def working_memory():
    """Full working memory: personality + paths + hubs + toolbox + issues."""
    mem = await build_working_memory()
    if isinstance(mem, dict):
        mem.pop("context_index", None)
    return mem


@router.post("/refresh-working-memory")
@marks_note_access
async def refresh_working_memory():
    """Rebuild working memory from current state."""
    from brain.auth_company import enforce_company_admin_here

    enforce_company_admin_here()
    mem = await build_working_memory()
    if isinstance(mem, dict):
        mem.pop("context_index", None)
    return mem


@router.post("/resolve-context")
@marks_note_access
async def resolve_context(req: ResolveContextRequest):
    """Resolve a query to vault addresses only. Zero note bodies."""
    return await build_resolve_context(req.query, cwd=req.cwd)


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------


def empty_context_index() -> dict:
    return {k: [] for k in _CONTEXT_INDEX_KEYS}


def _note_ids_of(raw) -> list:
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, str)]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, RecursionError, TypeError):
            return []
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, str)]
    return []


def _path_note_count(note_ids) -> int:
    if isinstance(note_ids, list):
        return len(note_ids)
    if isinstance(note_ids, str) and note_ids.strip():
        try:
            parsed = json.loads(note_ids)
        except (json.JSONDecodeError, RecursionError, TypeError):
            return 0
        if isinstance(parsed, list):
            return len(parsed)
    return 0


def assemble_context_index(
    *,
    paths: Optional[List] = None,
    hubs: Optional[List] = None,
    tools: Optional[List] = None,
    issues: Optional[List] = None,
) -> dict:
    """Address-only index. Never copies note bodies or full pattern essays."""
    out = empty_context_index()
    for p in paths or []:
        if not isinstance(p, dict):
            continue
        name = p.get("name")
        if not name:
            continue
        n = p.get("n")
        if not isinstance(n, int) or n < 0:
            n = _path_note_count(p.get("note_ids"))
        out["paths"].append({"name": name, "n": n})
    for i in issues or []:
        if not isinstance(i, dict):
            continue
        pid = i.get("id")
        if pid is None or pid == "":
            continue
        title = i.get("title") if isinstance(i.get("title"), str) else None
        if title is None:
            raw = i.get("description")
            title = raw if isinstance(raw, str) else ""
        kind = i.get("kind") or i.get("type") or "knowledge_gap"
        desc = i.get("description") if isinstance(i.get("description"), str) else title
        out["flagged_issues"].append(
            {
                "id": _pattern_address(kind, desc),
                "title": title[:CONTEXT_INDEX_TITLE_MAX],
                "kind": kind,
            }
        )
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        tid = t.get("id")
        if tid:
            out["tools"].append({"id": tid})
    for h in hubs or []:
        if not isinstance(h, dict):
            continue
        hid = h.get("id")
        if not hid:
            continue
        title = h.get("title") or ""
        if not isinstance(title, str):
            title = str(title)
        out["hubs"].append({"id": hid, "title": title})
    return out


def take_context_index(memory) -> dict:
    """Pop a prebuilt index from working memory, or assemble addresses from it."""
    if not isinstance(memory, dict):
        return empty_context_index()
    prebuilt = memory.pop("context_index", None)
    if isinstance(prebuilt, dict):
        return assemble_context_index(
            paths=prebuilt.get("paths") if isinstance(prebuilt.get("paths"), list) else [],
            hubs=prebuilt.get("hubs") if isinstance(prebuilt.get("hubs"), list) else [],
            tools=prebuilt.get("tools") if isinstance(prebuilt.get("tools"), list) else [],
            issues=(
                prebuilt.get("flagged_issues")
                if isinstance(prebuilt.get("flagged_issues"), list)
                else []
            ),
        )
    toolbox = memory.get("toolbox") if isinstance(memory.get("toolbox"), dict) else {}
    return assemble_context_index(
        paths=memory.get("active_paths") or [],
        hubs=memory.get("hub_nodes") or [],
        tools=toolbox.get("recent_tools") or [],
        issues=[],
    )


def _like_contains(term: str) -> str:
    escaped = (
        term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    )
    return f"%{escaped}%"


def _pattern_address(kind: str, description: str) -> str:
    """Stable, non-rowid address. Fetch via get_patterns(type=kind)."""
    k = (kind or "knowledge_gap").strip() or "knowledge_gap"
    digest = hashlib.sha256(f"{k}\n{description or ''}".encode("utf-8")).hexdigest()[:12]
    return f"pattern:{k}:{digest}"


_RESOLVE_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._/-]{2,}", re.I)
_RESOLVE_STOP = frozenset(
    {"the", "and", "for", "with", "from", "this", "that", "into", "pack"}
)


def _resolve_needles(query: str, cwd: Optional[str]) -> List[str]:
    """Tokenize query/cwd so 'neural vault context_index' still hits a path name."""
    out: List[str] = []

    def add(raw: Optional[str]) -> None:
        s = (raw or "").strip().lower()
        if s and s not in out:
            out.append(s)

    if cwd:
        add(cwd)
        add(cwd.rstrip("/").rsplit("/", 1)[-1])
    q = (query or "").strip()
    if q:
        add(q)
        for tok in _RESOLVE_TOKEN_RE.findall(q.lower()):
            if tok not in _RESOLVE_STOP:
                add(tok)
    return out


async def build_resolve_context(query: str, cwd: Optional[str] = None) -> dict:
    """Match paths / toolbox / notes / neighbors by address only. No bodies."""
    query = (query or "").strip()
    cwd = (cwd or "").strip() or None
    empty = {"paths": [], "tools": [], "notes": [], "neighbors": []}
    if not query and not cwd:
        return empty

    needles = _resolve_needles(query, cwd)

    def _matches(*parts: Optional[str]) -> bool:
        blob = " ".join(p for p in parts if isinstance(p, str) and p).lower()
        return any(n in blob for n in needles)

    paths: List[dict] = []
    for p in read_query("SELECT name, note_ids FROM paths"):
        name = p.get("name") or ""
        if _matches(name):
            paths.append({"name": name, "n": _path_note_count(p.get("note_ids"))})
        if len(paths) >= _RESOLVE_CONTEXT_LIMIT:
            break

    tools: List[dict] = []
    for t in read_query("SELECT * FROM toolbox WHERE status != 'broken'"):
        if _matches(
            t.get("id"),
            t.get("name"),
            t.get("pack"),
            t.get("repos"),
            t.get("when_task"),
        ):
            tid = t.get("id")
            if tid:
                tools.append({"id": tid})
        if len(tools) >= _RESOLVE_CONTEXT_LIMIT:
            break

    notes: List[dict] = []
    like_src = (query or "").strip()
    if not like_src and cwd:
        like_src = cwd.rstrip("/").rsplit("/", 1)[-1]
    if like_src:
        clause, clause_params = access_clause()
        note_rows = _notes_query(
            "SELECT id FROM notes WHERE title LIKE ? ESCAPE '\\' "
            "AND retracted_at IS NULL AND COALESCE(review_status, 'approved') = 'approved' AND (" + clause + ") "
            "ORDER BY strength DESC LIMIT ?",
            "SELECT id FROM notes WHERE title LIKE ? ESCAPE '\\' "
            "ORDER BY strength DESC LIMIT ?",
            (_like_contains(like_src), *clause_params, _RESOLVE_CONTEXT_LIMIT),
        )
        notes = [{"id": n["id"]} for n in note_rows if n.get("id")]

    neighbors: List[dict] = []
    if notes:
        nid = notes[0]["id"]
        n_rows = read_query(
            """SELECT target_id AS id FROM links WHERE source_id = ?
               UNION
               SELECT source_id AS id FROM links WHERE target_id = ?
               LIMIT ?""",
            (nid, nid, _RESOLVE_CONTEXT_LIMIT * 8),
        )
        for row in n_rows:
            neighbor_id = row.get("id")
            if not neighbor_id or neighbor_id == nid:
                continue
            if _visible_note_row(neighbor_id, "id") is None:
                continue
            neighbors.append({"id": neighbor_id})
            if len(neighbors) >= _RESOLVE_CONTEXT_LIMIT:
                break

    return {
        "paths": paths,
        "tools": tools,
        "notes": notes,
        "neighbors": neighbors,
    }


async def build_working_memory(personality: Optional[Dict] = None) -> dict:
    """Assemble complete working memory context.

    Queries personality (lazy import to avoid circular deps), paths, links,
    toolbox, sessions, and patterns tables.

    *personality*: pass a precomputed ``personality_summary()`` result to
    avoid a second full scan of the personality table (session_start already
    loads it for the top-level response). When omitted, this function fetches
    it once for callers that need it (refresh-working-memory, etc.).
    """
    # Personality summary (top confidence facets per domain)
    # Lazy import inside function body to break circular dependency.
    if personality is None:
        from brain.api.personality import personality_summary  # noqa: E402

        personality = await personality_summary()

    # Keep the graph aggregation and related SQLite reads on a worker.
    # Each request retains its own identity and visibility filters.
    return await asyncio.to_thread(_working_memory_snapshot, personality)


def _working_memory_snapshot(personality) -> dict:
    # Active paths (recently recalled)
    paths = read_query(
        """SELECT name, note_ids, recall_count FROM paths
           WHERE last_recalled IS NOT NULL
           ORDER BY last_recalled DESC LIMIT 5"""
    )

    # Hub nodes (highest sum of inbound effective_strength among visible approved notes)
    hubs = _notes_query(
        """SELECT l.target_id AS note_id, SUM(l.effective_strength) AS hub_score
           FROM links l
           JOIN notes n ON n.id = l.target_id
           WHERE n.retracted_at IS NULL
             AND COALESCE(n.review_status, 'approved') = 'approved'
           GROUP BY l.target_id
           ORDER BY hub_score DESC
           LIMIT 10""",
        """SELECT target_id AS note_id, SUM(effective_strength) AS hub_score
           FROM links
           GROUP BY target_id
           ORDER BY hub_score DESC
           LIMIT 10""",
        (),
    )
    # Bulk-fetch hub titles in ONE query (was N individual lookups).
    hub_previews = []
    if hubs:
        hub_ids = [h["note_id"] for h in hubs]
        placeholders = ",".join("?" for _ in hub_ids)
        access_cols = ""
        if current_employee_identity() is not None:
            access_cols = (
                ", sensitivity, publication_state, project_ids, division, "
                "reader_grants, valid_until"
            )
        note_rows = _notes_query(
            f"SELECT id, title, category{access_cols} FROM notes WHERE id IN ({placeholders}) AND retracted_at IS NULL AND COALESCE(review_status, 'approved') = 'approved'",
            f"SELECT id, title, category FROM notes WHERE id IN ({placeholders})",
            tuple(hub_ids),
        )
        notes_by_id = {n["id"]: n for n in note_rows if row_allowed(n)}
        for h in hubs:
            note = notes_by_id.get(h["note_id"])
            if note:
                hub_previews.append(
                    {
                        "id": note["id"],
                        "title": note["title"],
                        "category": note["category"],
                        "hub_score": h["hub_score"],
                    }
                )

    # Session topics can name subjects the employee cannot read.
    recent_topics = []
    if current_employee_identity() is None:
        recent = read_query(
            """SELECT topics FROM sessions
               WHERE ended_at IS NOT NULL
               ORDER BY started_at DESC LIMIT 5"""
        )
        all_topics = []
        for r in recent:
            all_topics.extend(json.loads(r["topics"] or "[]"))
        recent_topics = list(dict.fromkeys(all_topics))[:15]

    # Toolbox summary (recently used, known anti-patterns)
    recent_tools = read_query(
        "SELECT id, name, category FROM toolbox "
        "WHERE last_used IS NOT NULL ORDER BY last_used DESC LIMIT 10"
    )
    anti_patterns = read_query(
        "SELECT id, name, description FROM toolbox "
        "WHERE category = 'anti_pattern' AND status = 'active' LIMIT 5"
    )

    # Flagged lint issues. Keep full description for working_memory; never
    # UPDATE/shorten patterns.description. context_index gets id + title≤160.
    issues = read_query(
        """SELECT rowid AS id, type, description FROM patterns
           WHERE type IN ('contradiction', 'knowledge_gap')
             AND confidence > 0.6 AND times_surfaced < 3
           LIMIT 5"""
    )

    path_dicts = []
    for row in paths:
        item = dict(row)
        if current_employee_identity() is not None:
            visible_ids = [
                note_id
                for note_id in _note_ids_of(item.get("note_ids"))
                if _visible_note_row(note_id, "id")
            ]
            if not visible_ids:
                continue
            item["note_ids"] = json.dumps(visible_ids)
        path_dicts.append(item)
    tool_dicts = [dict(t) for t in recent_tools]
    return {
        "personality": personality,
        "active_paths": path_dicts,
        "hub_nodes": hub_previews,
        "recent_topics": recent_topics,
        "toolbox": {
            "recent_tools": tool_dicts,
            "anti_patterns": [dict(a) for a in anti_patterns],
        },
        "flagged_issues": [i["description"] for i in issues],
        "context_index": assemble_context_index(
            paths=path_dicts,
            hubs=hub_previews,
            tools=tool_dicts,
            issues=issues,
        ),
    }
