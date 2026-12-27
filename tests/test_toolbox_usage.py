# tests/test_toolbox_usage.py
"""Toolbox usage tracker: current-namespace matcher + record-use-by-tool.

toolbox_status reported uses:0 for all 126 entries because nothing ever bumped
use_count, and the one namespace-aware matcher keyed on an outdated
'neural-vault' substring that the current mcp__claude_ai_Neural_Vault__* names
don't contain. These tests pin the matcher against representative live tool
names and verify the counter endpoint resolves + bumps the right entry.
"""
from __future__ import annotations

import asyncio

import pytest

from brain.api import toolbox as tb
from brain.api.toolbox import match_tool_to_toolbox_id


@pytest.mark.parametrize("tool_name,tool_input,expected", [
    # Current primary vault namespace (Title_Case + claude_ai_ prefix).
    ("mcp__claude_ai_Neural_Vault__search", None, "mcp_server:neural-vault"),
    # Legacy vault namespace.
    ("mcp__neural-vault__search", None, "mcp_server:neural-vault"),
    # A catalogued MCP server that IS in the toolbox.
    ("mcp__local-agents__batch_process", None, "mcp_server:local-agents"),
    ("mcp__claude_ai_Supabase__execute_sql", None, "mcp_server:supabase"),
    # Skills arrive via the Skill tool with the name in skill/name/command.
    ("Skill", {"skill": "gsd-debug"}, "skill:gsd-debug"),
    ("Skill", {"name": "impeccable"}, "skill:impeccable"),
    ("skill", {"command": "printing-press"}, "skill:printing-press"),
    # Non-catalog tool calls map to nothing.
    ("Bash", {"command": "ls"}, None),
    ("Read", None, None),
    ("Skill", {}, None),
    ("", None, None),
    # Hostile / injection inputs must NOT produce a LIKE-wildcard candidate.
    ("mcp__%__x", None, None),          # normalizes to '%' -> rejected
    ("mcp___x__y", None, None),         # empty server segment -> rejected
    ("Skill", {"skill": "a%b"}, None),  # wildcard in skill name -> rejected
    ("Skill", {"skill": "../etc"}, None),
    ("Skill", {"skill": "has space"}, None),
])
def test_matcher_current_namespaces(tool_name, tool_input, expected):
    assert match_tool_to_toolbox_id(tool_name, tool_input) == expected


def test_record_use_by_tool_bumps_exact_skill(monkeypatch):
    writes = []

    def fake_read(sql, params=()):
        s = " ".join(sql.split())
        if "WHERE id = ?" in s and params and params[0] == "skill:gsd-debug":
            return [{"id": "skill:gsd-debug"}]
        return []

    monkeypatch.setattr(tb, "read_query", fake_read)
    monkeypatch.setattr(tb, "write_query", lambda sql, params=(): writes.append((sql, params)))

    out = asyncio.run(tb.toolbox_record_use_by_tool(
        tb.ToolUseReport(tool_name="Skill", tool_input={"skill": "gsd-debug"})))

    assert out == {"matched": "skill:gsd-debug", "recorded": True}
    assert any("use_count = use_count + 1" in w[0] for w in writes)
    assert any(w[1][-1] == "skill:gsd-debug" for w in writes)


def test_record_use_by_tool_connector_suffix_fallback(monkeypatch):
    """mcp__codex__* -> mcp_server:codex -> connector:codex@openai-codex via LIKE."""
    writes = []

    def fake_read(sql, params=()):
        s = " ".join(sql.split())
        if "LIKE ?" in s and params and params[0].startswith("connector:codex"):
            return [{"id": "connector:codex@openai-codex"}]
        return []

    monkeypatch.setattr(tb, "read_query", fake_read)
    monkeypatch.setattr(tb, "write_query", lambda sql, params=(): writes.append((sql, params)))

    out = asyncio.run(tb.toolbox_record_use_by_tool(
        tb.ToolUseReport(tool_name="mcp__codex__run", tool_input=None)))

    assert out == {"matched": "connector:codex@openai-codex", "recorded": True}
    assert writes


def test_record_use_by_tool_noop_for_unknown(monkeypatch):
    monkeypatch.setattr(tb, "read_query", lambda *a, **k: [])
    monkeypatch.setattr(tb, "write_query",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not write")))

    out = asyncio.run(tb.toolbox_record_use_by_tool(
        tb.ToolUseReport(tool_name="Bash", tool_input={"command": "ls"})))

    assert out == {"matched": None, "recorded": False}


def test_record_use_by_tool_matched_but_absent(monkeypatch):
    """Known namespace but no catalog row: report the candidate, don't write."""
    monkeypatch.setattr(tb, "read_query", lambda *a, **k: [])
    monkeypatch.setattr(tb, "write_query",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not write")))

    out = asyncio.run(tb.toolbox_record_use_by_tool(
        tb.ToolUseReport(tool_name="mcp__neural-vault__search")))

    assert out == {"matched": "mcp_server:neural-vault", "recorded": False}


def test_connector_fallback_is_delimiter_aware(monkeypatch):
    """A short key (git) must NOT bump a longer connector (connector:github...).

    The connector LIKE must use the '@' delimiter, so `connector:git@%` cannot
    match `connector:github@...`.
    """
    seen = []

    def fake_read(sql, params=()):
        seen.append((" ".join(sql.split()), params))
        return []  # DB has connector:github but neither connector:git nor connector:git@*

    monkeypatch.setattr(tb, "read_query", fake_read)
    monkeypatch.setattr(tb, "write_query",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not write")))

    out = asyncio.run(tb.toolbox_record_use_by_tool(
        tb.ToolUseReport(tool_name="mcp__git__status")))

    assert out == {"matched": "mcp_server:git", "recorded": False}
    like_params = [p for s, p in seen if "LIKE" in s]
    assert like_params, "expected a connector LIKE fallback query"
    all_params = [x for p in like_params for x in p]
    assert "connector:git@%" in all_params          # delimiter-aware
    assert "connector:git%" not in all_params        # NOT a bare prefix


def test_matcher_escapes_are_moot_because_key_is_validated():
    # Defense in depth: even if a wildcard slipped through, the escape helper neutralizes it.
    assert tb._like_escape("a%b_c") == r"a\%b\_c"


def test_toolbox_suggest_tolerates_null_success_rate(monkeypatch):
    """success_rate is nullable; the filter must not raise on a NULL row."""
    async def fake_lookup(task, limit=10):
        return [
            {"name": "a", "category": "skill", "status": "active",
             "success_rate": None, "description": "d"},
            {"name": "b", "category": "skill", "status": "active",
             "success_rate": 0.9, "description": "d"},
        ]

    monkeypatch.setattr(tb, "toolbox_lookup", fake_lookup)
    monkeypatch.setattr(tb, "read_query", lambda *a, **k: [])   # no workarounds
    monkeypatch.setattr(tb, "embed", lambda t: [0.0, 0.0])

    out = asyncio.run(tb.toolbox_suggest("do a thing"))

    names = {t["name"] for t in out["tools"]}
    assert names == {"b"}   # NULL success_rate excluded without crashing; 0.9 kept
