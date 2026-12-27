"""Map MCP clientInfo.name → session source tag.

Web/cowork/chat clients often call session_start() with the tool default
``source="cli"``, which the brain then files as Claude Code. Infer the
real surface from the initialize payload when the caller left a placeholder.
An explicit non-placeholder source (e.g. ``grok-laptop``) always wins.
"""
from __future__ import annotations

from typing import Any, Optional

# Values the tool/auto-start path uses when the caller did not name a surface.
PLACEHOLDER_SOURCES = frozenset({"", "cli", "mcp", "unknown", "auto"})

# Specific prefixes first. (name_lower, source_tag)
_CLIENT_RULES: tuple[tuple[str, str], ...] = (
    ("openai-codex", "codex"),
    ("codex", "codex"),
    ("claude-code", "claude-code"),
    ("claude code", "claude-code"),
    ("claude-ai", "claude-web"),
    ("claude.ai", "claude-web"),
    ("cowork", "cowork"),
    ("chatgpt", "chatgpt"),
    ("cursor", "cursor"),
    ("windsurf", "windsurf"),
    ("opencode", "opencode"),
    ("gemini", "gemini"),
    ("grok-cli", "grok"),
    ("grok-code", "grok"),
    ("grok tui", "grok"),
    ("grok.com", "grok-web"),
    ("grok-web", "grok-web"),
)


def infer_source_from_client_name(client_name: str) -> Optional[str]:
    name = (client_name or "").strip().lower()
    if not name:
        return None
    for needle, tag in _CLIENT_RULES:
        if needle in name:
            return tag
    if name == "grok" or name.startswith("grok"):
        return "grok"
    if "claude" in name:
        return "claude-web"
    return None


def resolve_session_source(explicit: Optional[str], client_name: str = "") -> str:
    """Pick the session source tag.

    Explicit non-placeholder values win (machine-qualified tags like
    grok-laptop). Otherwise infer from MCP clientInfo.name.
    """
    explicit_s = (explicit or "").strip()
    if explicit_s.lower() not in PLACEHOLDER_SOURCES:
        return explicit_s
    inferred = infer_source_from_client_name(client_name)
    if inferred:
        return inferred
    return explicit_s or "mcp"


def client_info_name(ctx: Any) -> str:
    """Best-effort extract of initialize clientInfo.name from a FastMCP Context."""
    if ctx is None:
        return ""
    try:
        session = getattr(ctx, "session", None)
        if session is None:
            rc = getattr(ctx, "request_context", None)
            session = getattr(rc, "session", None) if rc is not None else None
        params = getattr(session, "client_params", None)
        info = getattr(params, "clientInfo", None) or getattr(params, "client_info", None)
        if info is None and isinstance(params, dict):
            info = params.get("clientInfo") or params.get("client_info")
        if info is None:
            return ""
        name = getattr(info, "name", None)
        if name is None and isinstance(info, dict):
            name = info.get("name")
        return (name or "").strip()
    except Exception:
        return ""
