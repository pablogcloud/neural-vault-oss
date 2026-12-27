"""Unit tests for brain.utils.provenance.canonicalize_provenance.

Check writer name normalization without a database or running server.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from brain.utils.provenance import canonicalize_provenance, sync_provenance_tags  # noqa: E402


@pytest.mark.parametrize(
    "value,expected",
    [
        # audit-mandated edge cases
        ("codex-laptop-example-completion-audit", "codex"),
        ("claude-workstation", "claude-code"),
        ("claude-mem", "claude-mem"),          # NOT claude-code
        ("cron-example-server", "cron-example-server"),  # cron-* keeps job identity
        # machine-suffix collapse per agent family
        ("codex", "codex"),
        ("codex-laptop", "codex"),
        ("grok", "grok"),
        ("grok-laptop", "grok"),
        ("gemini", "gemini"),
        ("gemini-workstation", "gemini"),
        # claude family
        ("claude", "claude-code"),
        ("claude-code", "claude-code"),
        ("claude-code-laptop", "claude-code"),
        ("claude-web", "claude-web"),
        # verbatim single-word writers
        ("hermes", "hermes"),
        ("telegram", "telegram"),
        ("cowork", "cowork"),
        ("healthcheck", "healthcheck"),
        # server-side sentinels: canonical by definition, pass through
        ("claude-mcp", "claude-mcp"),
        ("unknown", "unknown"),
    ],
)
def test_mapping(value, expected):
    assert canonicalize_provenance(value) == expected


def test_unknown_value_unchanged_and_warned(caplog):
    with caplog.at_level(logging.WARNING, logger="provenance"):
        assert canonicalize_provenance("mystery-agent-9000") == "mystery-agent-9000"
    assert any("mystery-agent-9000" in r.message for r in caplog.records)


def test_unknown_value_quiet_mode(caplog):
    """warn=False is the read-side (lint) mode: no log spam."""
    with caplog.at_level(logging.WARNING, logger="provenance"):
        assert canonicalize_provenance("mystery-agent-9000", warn=False) == "mystery-agent-9000"
    assert not caplog.records


def test_none_and_blank_normalize_to_none():
    """Blank is not an identity: empty/whitespace-only values normalize to
    None so raw spaces can never land in the column or a provenance: tag."""
    assert canonicalize_provenance(None) is None
    assert canonicalize_provenance("") is None
    assert canonicalize_provenance("   ") is None


def test_claude_mem_suffix_is_not_machine_suffix():
    """claude-mem-anything is NOT the claude-code family; unchanged + warned."""
    assert canonicalize_provenance("claude-mem-x", warn=False) == "claude-mem-x"


def test_idempotent():
    for v in ("codex-laptop", "claude-workstation", "cron-example-server", "hermes"):
        once = canonicalize_provenance(v, warn=False)
        assert canonicalize_provenance(once, warn=False) == once


def test_sync_provenance_tags_rewrites_conflicting_suffix_tags():
    tags = sync_provenance_tags(
        ["kind:unsorted", "provenance:grok-laptop", "Provenance:codex"],
        "grok",
    )
    assert tags.count("provenance:grok") == 1
    assert "provenance:grok-laptop" not in tags
    assert "Provenance:codex" not in tags
    assert "kind:unsorted" in tags
