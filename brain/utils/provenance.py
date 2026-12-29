# brain/utils/provenance.py
"""Canonicalization of writing-agent identity (notes.provenance).

Writer labels can include a machine or task suffix. Normalize new notes
to an agent name so exact author filters work across devices. Older rows
may still need a prefix match on the stored provenance.

sessions.source is stored verbatim; only the DERIVED notes.provenance (and
the provenance:<value> tag written alongside it) is canonicalized.

Pure stdlib — safe to import from scripts and the repair tooling.
"""
from __future__ import annotations

import logging
import re
from typing import Optional

logger = logging.getLogger("provenance")

# claude / claude-code, with an optional machine suffix (-laptop,
# -workstation, ...). Does NOT match claude-mem / claude-web / claude-mcp —
# those are distinct writers, handled explicitly before this pattern runs.
_CLAUDE_CODE_RE = re.compile(r"^claude(-code)?(-[a-z0-9._-]+)?$")

# Known single-word writers that pass through unchanged (no machine suffixes
# were ever observed for these). "claude-mcp" and "unknown" are the server's
# own sentinels (undeclared MCP client / anonymous write) — canonical by
# definition, so they must not trip the unknown-value warning on every write;
# /lint/run reports 'unknown' separately via unattributed_notes.
_VERBATIM = {"hermes", "telegram", "cowork", "healthcheck", "recorder", "claude-mcp", "unknown"}


def canonicalize_provenance(value: Optional[str], warn: bool = True) -> Optional[str]:
    """Collapse a provenance value to its canonical agent name.

    Mapping rules, in order:
      claude-mem            -> claude-mem   (NOT claude-code)
      claude-web            -> claude-web
      claude[-code][-<machine>] -> claude-code
      codex[-anything]      -> codex
      grok[-anything]       -> grok
      gemini[-anything]     -> gemini
      cron-*                -> unchanged (job identity is the point)
      hermes|telegram|cowork|healthcheck|recorder|claude-mcp|unknown -> unchanged
      empty/whitespace-only -> None (blank is not an identity)
      anything else         -> unchanged, logged at warning level

    None and empty/whitespace-only values normalize to None — blank strings
    are not an identity, and passing them through verbatim used to leak the
    raw spaces into the provenance column and a malformed `provenance:   `
    tag. Callers' `or`-fallbacks then apply their own sentinel. Set
    warn=False for read-side consumers (e.g. lint counting) that would
    otherwise spam the log.
    """
    if value is None:
        return None
    v = value.strip()
    if not v:
        return None
    if v == "claude-mem":
        return "claude-mem"
    if v == "claude-web":
        return "claude-web"
    if v in _VERBATIM:
        return v
    if v.startswith(("claude-mem-", "claude-web-", "claude-mcp-")):
        if warn:
            logger.warning("non-canonical provenance value passed through: %r", value)
        return v
    if _CLAUDE_CODE_RE.match(v):
        return "claude-code"
    if v == "codex" or v.startswith("codex-"):
        return "codex"
    if v == "grok" or v.startswith("grok-"):
        return "grok"
    if v == "gemini" or v.startswith("gemini-"):
        return "gemini"
    if v.startswith("cron-"):
        return v
    if v in _VERBATIM:
        return v
    if warn:
        logger.warning("non-canonical provenance value passed through: %r", value)
    return v


def sync_provenance_tags(tags, provenance: Optional[str]):
    """Rewrite every provenance:* tag to the canonical column value and dedupe."""
    if not provenance:
        return list(tags or [])
    canonical_tag = f"provenance:{provenance}"
    out = []
    for t in tags or []:
        if isinstance(t, str) and t.lower().startswith("provenance:"):
            t = canonical_tag
        if t not in out:
            out.append(t)
    if canonical_tag not in out:
        out.append(canonical_tag)
    return out
