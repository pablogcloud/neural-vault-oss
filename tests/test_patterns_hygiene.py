# tests/test_patterns_hygiene.py
"""get_patterns hygiene: schema-field filter (write + read) and size cap.

A common failure is to rank schema field names as strategies. Check that
  - the write path rejects degenerate patterns so they stop accumulating,
  - the read path filters any already-polluted rows,
  - the response is size-capped so it can't blow the MCP tool-result limit.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from brain.api import patterns as patterns_mod
from brain.api.patterns import (
    _PATTERNS_CHAR_CAP,
    _cap_patterns,
    _is_degenerate_pattern,
    get_patterns,
    record_pattern,
)


@pytest.mark.parametrize("desc", [
    "conf", "hits", "rule", "session", "tags", "confidence", "evidence",
    "type", "origin", "status", "id",            # bare schema field names
    "a", "of", "xy",                             # too short
    "", "   ", "``", None,                       # empty / whitespace / quotes
    # Negative controls for schema fields presented as concepts.
    "Identifying core concepts (conf, hits, rule, session) and covering them systematically.",
    "Covering related concepts (conf, hits, rule, session) in a single session.",
    "Identifying and defining core domain concepts (conf, hits, rule, session) early.",
    "Grouping related concepts (conf, hits, rule, tags) into a topic area.",
])
def test_degenerate_rejected(desc):
    assert _is_degenerate_pattern(desc) is True


@pytest.mark.parametrize("desc", [
    "Topic 'billing-app' appeared in 5 recent sessions",
    "File `brain/api/toolbox.py` touched 3 times in session",
    "Keyword 'notebook' appeared 8 times across artifacts",
    "always run tests before pushing to main",
    "playwright",           # distinctive single word, not a schema field
    "prefer Tailwind utilities over custom CSS",
    # a lone schema word in prose (not a comma-list) must NOT trip the filter
    "Reviewing the session summary before ending helped",
    # a legit parenthetical that isn't schema fields
    "Batching edits (frontend, backend) in one pass kept context tight",
])
def test_real_patterns_kept(desc):
    assert _is_degenerate_pattern(desc) is False


@pytest.mark.parametrize("topic", [
    "turn", "tool_use", "tool_result", "command",   # transcript / tool-call plumbing
    "users", "projects", "owner",                    # filesystem-path / identity constants
])
def test_structural_recurring_topics_rejected(topic):
    # The exact junk that saturated get_patterns at confidence 1.00.
    desc = f"Topic '{topic}' appeared in 17 recent sessions"
    assert _is_degenerate_pattern(desc) is True


@pytest.mark.parametrize("topic", [
    "event", "events",                          # transcript plumbing
    "conf", "hits", "rule", "session", "chars", "type", "reason", "truncated",  # schema fields
    "bd0f", "efe02", "a9af2ba6-2ce4", "d58ef345",  # UUID/hex identifier fragments
])
def test_schema_and_identifier_recurring_topics_rejected(topic):
    # Same noise class as the structural tokens, surfaced after their purge.
    desc = f"Topic '{topic}' appeared in 26 recent sessions"
    assert _is_degenerate_pattern(desc) is True


@pytest.mark.parametrize("topic", [
    # ported from the hook JSON_KEY_DENYLIST (source-of-truth consistency)
    "session_id", "payload", "message", "content", "status", "code", "error",
    # explicit approved residual set (compound telemetry + foreign stopwords)
    "args_size", "duration_s", "file_path", "rule_id", "rule_injected", "head_500",
    "con", "para", "que",
])
def test_hook_denylist_and_residual_recurring_topics_rejected(topic):
    desc = f"Topic '{topic}' appeared in 20 recent sessions"
    assert _is_degenerate_pattern(desc) is True


@pytest.mark.parametrize("topic", [
    "project-alpha", "billing-app", "notebook",
    "EDITOR", "weaver", "release_notes", "vault_health",
    "inventory", "verde", "orchard", "project-alpha-v2", "project-alpha_v2", "contract-monitor",
    "billing-app_worker",  # snake_case legit — not caught by any exact set
    # intentionally EXCLUDED from purge (borderline-legit) -> must stay kept
    "worker", "bash", "git", "app", "service",
    # sibling of args_size left out of the approved list -> stays kept
    "args_summary",
    "face", "cafe",       # all-hex LETTERS but no digit -> not an identifier -> kept
])
def test_legit_recurring_topics_kept(topic):
    desc = f"Topic '{topic}' appeared in 5 recent sessions"
    assert _is_degenerate_pattern(desc) is False


def test_degenerate_write_is_quarantined_not_dropped(monkeypatch):
    """A degenerate-looking write must be quarantined (recoverable), never dropped.

    The filter is aggressive on purpose, so a legitimate lesson that discusses
    the schema fields must survive the write path retrievably rather than being
    silently discarded.
    """
    writes = []
    monkeypatch.setattr(patterns_mod, "read_query", lambda *a, **k: [])  # new row
    monkeypatch.setattr(patterns_mod, "write_query",
                        lambda sql, params=(): writes.append((" ".join(sql.split()), params)))

    legit = "verify conf, hits, rule before changing the judge output"
    out = asyncio.run(record_pattern(type="lesson_rule", description=legit, confidence=0.5))

    assert out.get("quarantined") is True
    assert "skipped" not in out
    # It was written, with status quarantined — not dropped.
    assert any("INSERT INTO patterns" in s and "quarantined" in s for s, _ in writes)


def test_degenerate_reinforce_does_not_bump_confidence(monkeypatch):
    """An existing degenerate row is quarantined without a confidence bump."""
    writes = []
    monkeypatch.setattr(patterns_mod, "read_query", lambda *a, **k: [{"type": "strategy"}])
    monkeypatch.setattr(patterns_mod, "write_query",
                        lambda sql, params=(): writes.append(" ".join(sql.split())))

    asyncio.run(record_pattern(type="strategy", description="conf", confidence=1.0))

    assert any("UPDATE patterns SET status = 'quarantined'" in s for s in writes)
    assert not any("confidence" in s for s in writes)


def test_quarantined_patterns_are_retrievable(monkeypatch):
    monkeypatch.setattr(
        patterns_mod, "read_query",
        lambda sql, params=(): [{"type": "lesson_rule", "description": "verify conf, hits, rule",
                                 "status": "quarantined", "confidence": 0.5}],
    )
    out = asyncio.run(patterns_mod.get_quarantined_patterns())
    assert len(out) == 1
    assert out[0]["status"] == "quarantined"


def test_record_pattern_writes_real(monkeypatch):
    writes = []
    monkeypatch.setattr(patterns_mod, "read_query", lambda *a, **k: [])
    monkeypatch.setattr(patterns_mod, "write_query",
                        lambda sql, params=(): writes.append(sql))

    asyncio.run(record_pattern(
        type="recurring_topic",
        description="Topic 'project-alpha' appeared in 4 recent sessions",
        confidence=0.4,
    ))
    assert any("INSERT INTO patterns" in s for s in writes)


def test_get_patterns_filters_and_caps(monkeypatch):
    # 300 degenerate schema-field rows + 400 real, oversized rows.
    rows = []
    for f in ["conf", "hits", "rule", "session", "tags"]:
        for i in range(60):
            rows.append({"type": "strategy", "description": f, "confidence": 1.0,
                         "evidence": "[]", "times_surfaced": 0,
                         "created_at": "t", "last_seen": "t"})
    for i in range(400):
        rows.append({
            "type": "recurring_topic",
            "description": f"Topic 'project-{i}' appeared in {i % 9 + 2} sessions",
            "confidence": 0.9 - (i % 5) * 0.01,
            "evidence": json.dumps([{"k": "v" * 50}]),
            "times_surfaced": 0, "created_at": "t", "last_seen": "t",
        })
    monkeypatch.setattr(patterns_mod, "read_query", lambda *a, **k: rows)

    out = asyncio.run(get_patterns())

    # zero schema-field lines
    descs = {r["description"] for r in out}
    assert descs.isdisjoint({"conf", "hits", "rule", "session", "tags"})
    # size-capped
    assert len(json.dumps(out, ensure_ascii=False, indent=2)) <= _PATTERNS_CHAR_CAP
    # kept the strongest (confidence-DESC) real patterns
    assert all(r["type"] == "recurring_topic" for r in out)
    assert len(out) >= 1


def test_cap_patterns_keeps_at_least_one():
    huge = [{"description": "x" * 50000, "type": "t", "confidence": 1.0}]
    assert len(_cap_patterns(huge)) == 1  # never drop everything
