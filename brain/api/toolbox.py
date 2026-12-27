# brain/api/toolbox.py
"""Toolbox -- procedural memory for skills, MCPs, tools, workarounds."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel

from brain.database import read_query, write_query
from brain.utils.embeddings import embed, cosine_similarity

router = APIRouter(prefix="/toolbox", tags=["toolbox"])

# A resolved toolbox key (the part after `skill:` / `mcp_server:`) must be a
# clean slug. Validating before it ever reaches a SQL LIKE prevents an attacker-
# or bug-supplied tool name from injecting LIKE wildcards (e.g. `mcp__%__x`
# normalizing to `%`, which would match unrelated rows).
_TOOLBOX_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


def _like_escape(s: str) -> str:
    """Escape SQL LIKE metacharacters (used with `ESCAPE '\\'`)."""
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _normalize_mcp_server(server: str) -> str:
    """Map an MCP namespace segment to the catalog's server key.

    Cloud-connector namespaces embed a `claude_ai_` prefix and Title_Case the
    server (`claude_ai_Neural_Vault`); the catalog stores lower-kebab keys
    (`neural-vault`, `local-agents`). Normalize so both the current
    `mcp__claude_ai_Neural_Vault__*` and legacy `mcp__neural-vault__*` names map
    to the same key.
    """
    s = (server or "").strip()
    if s.lower().startswith("claude_ai_"):
        s = s[len("claude_ai_"):]
    return s.replace("_", "-").lower()


def match_tool_to_toolbox_id(tool_name: str, tool_input: Optional[dict] = None) -> Optional[str]:
    """Map a live tool-call name to a candidate toolbox entry id.

    Toolbox ids are catalog-shaped (`skill:<name>`, `mcp_server:<server>`,
    `connector:<plugin>`), but tool CALLS arrive as `Skill` (+skill input) or
    `mcp__<server>__<tool>`. The previous tracker keyed on an outdated
    `neural-vault` substring and missed the current
    `mcp__claude_ai_Neural_Vault__*` namespace entirely, so use_count never moved.
    Returns a best-effort candidate id (resolved against the DB by the caller) or
    None for tool calls that don't correspond to a catalog entry (Bash/Read/etc).
    """
    tool_input = tool_input or {}
    name = (tool_name or "").strip()
    if not name:
        return None

    # Skill invocations: tool_name 'Skill', with the skill under skill/name/command.
    if name.lower() == "skill":
        skill = tool_input.get("skill") or tool_input.get("name") or tool_input.get("command")
        key = str(skill).strip().lower() if skill else ""
        if _TOOLBOX_KEY_RE.match(key):
            return f"skill:{key}"
        return None

    # MCP tool calls: mcp__<server>__<tool>.
    if name.startswith("mcp__"):
        rest = name[len("mcp__"):]
        server = rest.split("__", 1)[0]
        key = _normalize_mcp_server(server)
        if _TOOLBOX_KEY_RE.match(key):
            return f"mcp_server:{key}"

    return None


@router.get("/lookup")
async def toolbox_lookup(query: str, limit: int = 10):
    """Semantic search across toolbox entries."""
    query_vec = embed(query)
    rows = read_query("SELECT * FROM toolbox WHERE status != 'broken'")
    scored = []
    for r in rows:
        text = (
            f"{r['name']} {r['description'] or ''} {r['usage_pattern'] or ''} "
            f"{r['notes'] or ''} {r.get('pack') or ''} {r.get('when_task') or ''}"
        )
        entry_vec = embed(text)
        sim = cosine_similarity(query_vec, entry_vec)
        scored.append((sim, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {**dict(r), "relevance": score}
        for score, r in scored[:limit]
    ]


@router.get("/status")
async def toolbox_status(category: Optional[str] = None):
    """List tools by category with status."""
    if category:
        rows = read_query(
            "SELECT * FROM toolbox WHERE category = ? ORDER BY use_count DESC",
            (category,)
        )
    else:
        rows = read_query(
            "SELECT * FROM toolbox ORDER BY category, use_count DESC"
        )
    return [dict(r) for r in rows]


@router.post("/update")
async def toolbox_update(id: str, field: str, value: str):
    """Update a specific field on a toolbox entry."""
    allowed = {"description", "usage_pattern", "status", "notes"}
    if field not in allowed:
        return {"error": f"Cannot update field: {field}"}
    write_query(f"UPDATE toolbox SET {field} = ? WHERE id = ?", (value, id))
    return {"status": "updated", "id": id, "field": field}


class FailureReport(BaseModel):
    id: str
    error: str
    session_id: Optional[str] = None

@router.post("/report-failure")
async def toolbox_report_failure(report: FailureReport):
    """Log a tool failure for learning."""
    now = datetime.now(timezone.utc).isoformat()
    existing = read_query(
        "SELECT failure_modes, success_rate, use_count FROM toolbox WHERE id = ?",
        (report.id,)
    )
    if not existing:
        return {"error": "Tool not found"}

    failures = json.loads(existing[0]["failure_modes"] or "[]")
    failures.append({"error": report.error, "session_id": report.session_id, "at": now})
    failures = failures[-20:]  # Keep last 20

    use_count = existing[0]["use_count"] or 1
    fail_count = len(failures)
    new_rate = max(0.0, 1.0 - (fail_count / max(use_count, 1)))

    write_query(
        "UPDATE toolbox SET failure_modes = ?, success_rate = ? WHERE id = ?",
        (json.dumps(failures), new_rate, report.id)
    )
    return {"status": "recorded", "new_success_rate": new_rate}


@router.post("/record-use")
async def toolbox_record_use(id: str):
    """Record successful use of a tool."""
    now = datetime.now(timezone.utc).isoformat()
    write_query(
        "UPDATE toolbox SET use_count = use_count + 1, last_used = ? WHERE id = ?",
        (now, id)
    )
    return {"status": "recorded"}


class ToolUseReport(BaseModel):
    tool_name: str
    tool_input: Optional[dict] = None


@router.post("/record-use-by-tool")
async def toolbox_record_use_by_tool(report: ToolUseReport):
    """Increment use_count for the toolbox entry a live tool-call maps to.

    This is the counting path that was missing: nothing ever called
    /toolbox/record-use, so every entry read uses:0. A PostToolUse hook posts
    each tool_name here; we resolve it to a catalog id via the current-namespace
    matcher and bump the counter. No-op (recorded:false) for tool calls with no
    catalog entry, so it is safe to fire on every tool call.
    """
    candidate = match_tool_to_toolbox_id(report.tool_name, report.tool_input)
    if not candidate:
        return {"matched": None, "recorded": False}

    # Exact id first. Then, for an mcp_server candidate that is actually
    # catalogued as a connector, match `connector:<key>` or `connector:<key>@source`.
    # The '@' delimiter is load-bearing: a short key like `git` must NOT bump
    # `connector:github...`. The key is charset-validated upstream and any LIKE
    # metachars are escaped, so this can't be turned into a wildcard match.
    row = read_query("SELECT id FROM toolbox WHERE id = ?", (candidate,))
    if not row and candidate.startswith("mcp_server:"):
        key = candidate.split(":", 1)[1]
        row = read_query(
            "SELECT id FROM toolbox WHERE id = ? OR id LIKE ? ESCAPE '\\' "
            "ORDER BY use_count DESC LIMIT 1",
            (f"connector:{key}", f"connector:{_like_escape(key)}@%"),
        )
    if not row:
        return {"matched": candidate, "recorded": False}

    matched_id = row[0]["id"]
    now = datetime.now(timezone.utc).isoformat()
    write_query(
        "UPDATE toolbox SET use_count = use_count + 1, last_used = ? WHERE id = ?",
        (now, matched_id),
    )
    return {"matched": matched_id, "recorded": True}


@router.get("/suggest")
async def toolbox_suggest(task_description: str, limit: int = 5):
    """Given a task, suggest the best tools/skills/approach."""
    results = await toolbox_lookup(task_description, limit=limit * 2)
    # Filter to active, high success rate. success_rate is a nullable column, so
    # r.get("success_rate", 0) can still be None (key present) and None > 0.5
    # raises TypeError — coerce with `or 0` (same NULL-column class as the
    # description crash).
    suggestions = [
        r for r in results
        if r.get("status") == "active" and (r.get("success_rate") or 0) > 0.5
    ][:limit]

    # Also find relevant workarounds
    workarounds = read_query(
        "SELECT * FROM toolbox WHERE category = 'workaround' AND status = 'active'"
    )
    relevant_wa = []
    task_vec = embed(task_description)
    for w in workarounds:
        text = f"{w['name']} {w['description'] or ''}"
        sim = cosine_similarity(task_vec, embed(text))
        if sim > 0.3:
            relevant_wa.append({**dict(w), "relevance": sim})

    return {
        "tools": suggestions,
        "workarounds": sorted(relevant_wa, key=lambda x: x["relevance"], reverse=True)[:3]
    }
