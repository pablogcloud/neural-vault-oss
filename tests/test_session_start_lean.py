# tests/test_session_start_lean.py
"""Unit tests for the lean session_start payload.

These run without a live server: the brain DB access functions are monkeypatched
with canned rows so we can assert the assembled payload's invariants directly.

Covers:
  (i)   no duplicate personality inside working_memory
  (ii)  junk priorities are filtered out at read time
  (iii) the hard server-side size guard
"""
from __future__ import annotations

import ast
import asyncio
import inspect
import json
from pathlib import Path

import pytest

from brain.api import memory as memory_mod
from brain.api import personality as personality_mod
from brain.api import sessions as sessions_mod
from brain.api.memory import CONTEXT_INDEX_TITLE_MAX
from brain.api.personality import (
    _clean_priorities,
    _is_junk_priority,
)
from brain.api.sessions import (
    _SESSION_START_CHAR_CAP,
    _SESSION_START_UNAVAILABLE,
    _enforce_payload_cap,
    _serialized_len,
    session_start,
)
from brain.models import (
    CALLER_SOURCE_UNKNOWN,
    CONTINUATION_ID_MAX_LEN,
    CONTINUATION_SUMMARY_MAX_LEN,
    CONTINUATION_TOPIC_MAX_LEN,
    CONTINUATION_TOPICS_MAX,
    SessionStart,
    normalize_caller_source,
)


# ---------------------------------------------------------------------------
# Priority junk filter
# ---------------------------------------------------------------------------

JUNK_KEYS = [
    "active_topic_que",       # spanish stopword
    "active_topic_los",       # spanish stopword
    "active_topic_sed",       # shell
    "active_topic_usr",       # path fragment
    "active_topic_con",       # < 4 chars after prefix
    "active_topic_del",       # < 4 chars
    "active_topic_mjs",       # < 4 chars / ext
    "active_topic_couldn",    # scrape artifact
    "active_topic_ponytail",  # junk
    "active_topic_tabid",     # junk
    "active_topic_head_500",  # numeric suffix
    "active_topic_args_size", # size suffix
    "active_topic_mcp__claude_ai_neural_vault__se",  # tool-name fragment
    "active_topic_ssion_end",                        # split identifier
    "active_topic_users-owner",                      # path
    "active_topic_500",       # numeric only
    "active_topic_args_summary",  # bash-arg scrape artifact
    "active_topic_work",      # generic noun
    "active_topic_skills",    # generic noun
    "active_topic_projects",  # generic noun
    "active_topic_users",     # path fragment
    "active_topic_owner",     # own name, not a priority
]

REAL_KEYS = [
    "active_topic_billing-app",
    "active_topic_project-alpha",
    "active_topic_neural-vault-auth",
    "active_topic_clickup-import",
]


@pytest.mark.parametrize("key", JUNK_KEYS)
def test_junk_priority_detected(key):
    assert _is_junk_priority({"key": key, "value": "Working on x"}) is True


@pytest.mark.parametrize("key", REAL_KEYS)
def test_real_priority_kept(key):
    assert _is_junk_priority({"key": key, "value": "Working on x"}) is False


# Genuine multi-word priorities carry spaces/dots; they must survive (regression
# guard against an over-eager space/dot drop rule).
@pytest.mark.parametrize("key", [
    "active_topic_finance.example.com CRM",
    "active_topic_proyeccion ventas unit-b 2026",
    "active_topic_Privada Arkhé",
    "active_topic_bank-reconcile-2026",
    "active_topic_neural_vault",
])
def test_multiword_priority_kept(key):
    assert _is_junk_priority({"key": key, "value": "x"}) is False


# Path fragments whose every hyphen/underscore segment is junk get dropped.
@pytest.mark.parametrize("key", [
    "active_topic_users-owner",
    "active_topic_duration_s",
    "active_topic_vault_health",
])
def test_split_junk_dropped(key):
    assert _is_junk_priority({"key": key, "value": "x"}) is True


def test_clean_priorities_filters_and_caps():
    facets = [
        {"key": k, "value": "Working on x", "confidence": 1.0, "_last": "2026-07-03"}
        for k in JUNK_KEYS
    ] + [
        {"key": k, "value": "Working on x", "confidence": 0.9, "_last": "2026-07-01"}
        for k in REAL_KEYS
    ]
    cleaned = _clean_priorities(facets, limit=10)
    kept_keys = {f["key"] for f in cleaned}
    assert kept_keys == set(REAL_KEYS)
    assert len(cleaned) <= 10
    # Recency helper must not leak into the output.
    assert all("_last" not in f for f in cleaned)


def test_clean_priorities_empty_when_all_junk():
    facets = [
        {"key": k, "value": "Working on x", "confidence": 1.0, "_last": "2026-07-03"}
        for k in JUNK_KEYS
    ]
    assert _clean_priorities(facets) == []


def test_clean_priorities_caps_at_limit():
    # Non-junk base slug so every item survives the filter and we exercise the cap.
    facets = [
        {"key": f"active_topic_widget-{i:03d}", "value": "x",
         "confidence": 0.5, "_last": f"2026-07-{i % 28 + 1:02d}"}
        for i in range(50)
    ]
    assert len(_clean_priorities(facets, limit=10)) == 10


def _all_keys(obj):
    keys = set()
    if isinstance(obj, dict):
        keys.update(obj)
        for v in obj.values():
            keys.update(_all_keys(v))
    elif isinstance(obj, list):
        for v in obj:
            keys.update(_all_keys(v))
    return keys


# ---------------------------------------------------------------------------
# Size guard
# ---------------------------------------------------------------------------

def test_size_guard_noop_when_small():
    resp = {"session_id": "abc", "personality": {"identity": [{"key": "name"}]}}
    out = _enforce_payload_cap(resp)
    assert "_truncated" not in out
    assert _serialized_len(out) <= _SESSION_START_CHAR_CAP


def test_size_guard_truncates_oversized():
    resp = {
        "session_id": "abc",
        "personality": {"identity": [{"key": "name", "value": "Owner"}], "priorities": []},
        "working_memory": {
            "active_paths": [],
            "hub_nodes": [{"id": f"n{i}", "title": "x" * 200} for i in range(200)],
            "recent_topics": ["topic-" + "y" * 50 for _ in range(200)],
            "toolbox": {"recent_tools": [], "anti_patterns": []},
            "flagged_issues": [],
        },
        "recent_sessions": [{"id": f"s{i}", "summary": "z" * 300} for i in range(50)],
    }
    assert _serialized_len(resp) > _SESSION_START_CHAR_CAP
    out = _enforce_payload_cap(resp)
    assert out.get("_truncated") is True
    assert _serialized_len(out) <= _SESSION_START_CHAR_CAP


def test_size_guard_caps_oversized_nonlist_personality():
    """Top-level personality scalar/blob must not defeat the absolute char cap."""
    sentinel = "SENTINEL_PERSONALITY_TAIL_SHOULD_NOT_LEAK"
    wm = {
        "recent_topics": ["vault"],
        "hub_nodes": [{"id": "h1", "title": "hub"}],
        "active_paths": [],
        "flagged_issues": [],
    }
    recent = [{"id": "s1", "summary": "prior closed session"}]
    resp = {
        "session_id": "abc123def456",
        "personality": {"identity_blob": ("P" * 20000) + sentinel},
        "working_memory": wm,
        "recent_sessions": recent,
    }
    assert _serialized_len(resp) > _SESSION_START_CHAR_CAP
    out = _enforce_payload_cap(resp)
    assert out.get("session_id") == "abc123def456"
    assert out.get("_truncated") is True
    assert isinstance(out.get("personality"), dict)
    assert out["personality"].get("_truncated") is True
    # Personality-only overflow must preserve unrelated small context blocks.
    assert out.get("working_memory") == wm
    assert out.get("recent_sessions") == recent
    blob = json.dumps(out, ensure_ascii=False, indent=2)
    assert len(blob) <= _SESSION_START_CHAR_CAP
    assert sentinel not in blob
    assert "P" * 100 not in blob


def test_size_guard_multi_block_pathological_falls_back():
    """When multiple blocks are pathological, keep the minimal structural floor."""
    sentinel_p = "SENTINEL_MULTI_PERSONALITY"
    sentinel_w = "SENTINEL_MULTI_WORKING"
    sentinel_r = "SENTINEL_MULTI_RECENT"
    resp = {
        "session_id": "multi-block-sid",
        "personality": {"identity_blob": ("P" * 20000) + sentinel_p},
        "working_memory": {"blob": ("W" * 20000) + sentinel_w},
        "recent_sessions": [{"id": "r1", "summary": ("R" * 20000) + sentinel_r}],
    }
    assert _serialized_len(resp) > _SESSION_START_CHAR_CAP
    out = _enforce_payload_cap(resp)
    assert out.get("session_id") == "multi-block-sid"
    assert out.get("_truncated") is True
    assert out.get("personality") == {"_truncated": True}
    assert out.get("working_memory") == {"_truncated": True}
    assert out.get("recent_sessions") == []
    blob = json.dumps(out, ensure_ascii=False, indent=2)
    assert len(blob) <= _SESSION_START_CHAR_CAP
    assert sentinel_p not in blob
    assert sentinel_w not in blob
    assert sentinel_r not in blob


def test_size_guard_caps_oversized_working_memory_toolbox_only():
    """Toolbox-only overflow replaces working_memory before destroying other blocks."""
    sentinel = "SENTINEL_TOOLBOX_TAIL_SHOULD_NOT_LEAK"
    personality = {"identity": [{"key": "name", "value": "Owner"}], "priorities": []}
    recent = [{"id": "s1", "summary": "prior closed session", "topics": ["vault"]}]
    resp = {
        "session_id": "wm-toolbox-only",
        "personality": personality,
        "working_memory": {
            "recent_topics": ["vault", "continuation"],
            "hub_nodes": [{"id": "h1", "title": "hub"}],
            "active_paths": [],
            "flagged_issues": [],
            "toolbox": {
                "recent_tools": [
                    {"name": f"tool-{i}", "blob": ("T" * 3000) + sentinel}
                    for i in range(8)
                ],
                "anti_patterns": [("A" * 4000) + sentinel for _ in range(4)],
            },
        },
        "recent_sessions": recent,
    }
    assert _serialized_len(resp) > _SESSION_START_CHAR_CAP
    out = _enforce_payload_cap(resp)
    assert out.get("session_id") == "wm-toolbox-only"
    assert out.get("_truncated") is True
    assert out.get("working_memory") == {"_truncated": True}
    # Working-memory-only overflow must preserve personality and recent_sessions.
    assert out.get("personality") == personality
    assert out.get("recent_sessions") == recent
    blob = json.dumps(out, ensure_ascii=False, indent=2)
    assert len(blob) <= _SESSION_START_CHAR_CAP
    assert sentinel not in blob
    assert "T" * 100 not in blob


def test_size_guard_caps_oversized_context_index_only():
    """context_index-only overflow must preserve personality / WM / recent."""
    sentinel = "SENTINEL_CONTEXT_INDEX_TAIL_SHOULD_NOT_LEAK"
    personality = {"identity": [{"key": "name", "value": "Owner"}], "priorities": []}
    wm = {
        "recent_topics": ["vault"],
        "hub_nodes": [{"id": "h1", "title": "hub"}],
        "active_paths": [],
        "flagged_issues": [],
        "toolbox": {"recent_tools": [], "anti_patterns": []},
    }
    recent = [{"id": "s1", "summary": "prior closed session"}]
    resp = {
        "session_id": "ci-only",
        "personality": personality,
        "working_memory": wm,
        "recent_sessions": recent,
        "context_index": {
            "paths": [{"name": f"p{i}", "n": 1} for i in range(20)],
            "flagged_issues": [
                {
                    "id": f"iss-{i}",
                    "title": ("T" * 200) + sentinel,
                    "kind": "knowledge_gap",
                }
                for i in range(40)
            ],
            "tools": [{"id": f"tool-{i}"} for i in range(20)],
            "hubs": [{"id": f"h{i}", "title": "hub"} for i in range(20)],
        },
    }
    assert _serialized_len(resp) > _SESSION_START_CHAR_CAP
    out = _enforce_payload_cap(resp)
    assert out.get("session_id") == "ci-only"
    assert out.get("_truncated") is True
    assert out.get("personality") == personality
    assert out.get("working_memory") == wm
    assert out.get("recent_sessions") == recent
    assert "body" not in _all_keys(out.get("context_index") or {})
    blob = json.dumps(out, ensure_ascii=False, indent=2)
    assert len(blob) <= _SESSION_START_CHAR_CAP
    assert sentinel not in blob


# ---------------------------------------------------------------------------
# End-to-end endpoint assembly (DB monkeypatched)
# ---------------------------------------------------------------------------

def _fake_read_query(sql, params=()):
    s = " ".join(sql.split())
    if "FROM personality WHERE confidence > 0.3" in s:
        rows = [
            {"domain": "identity", "key": "name", "value": "Owner",
             "confidence": 0.5, "last_reinforced": "2026-01-01"},
        ]
        for k in JUNK_KEYS:
            rows.append({"domain": "priorities", "key": k,
                         "value": "Working on x", "confidence": 1.0,
                         "last_reinforced": "2026-07-03"})
        for k in REAL_KEYS:
            rows.append({"domain": "priorities", "key": k,
                         "value": "Working on x", "confidence": 0.9,
                         "last_reinforced": "2026-07-01"})
        return rows
    if "FROM paths WHERE last_recalled" in s:
        return [{"name": "test-estimador",
                 "note_ids": json.dumps(["a", "b"]), "recall_count": 3}]
    if "FROM links" in s:
        return []
    if "FROM notes WHERE id" in s:
        return []
    if "SELECT topics FROM sessions" in s:
        return [{"topics": json.dumps(["billing-app", "project-alpha"])}]
    if "FROM toolbox" in s:
        return []
    if "FROM patterns" in s:
        return []
    if "id, source, topics, summary FROM sessions" in s:
        return [{"id": "abc123def456", "source": "test",
                 "topics": json.dumps(["x"]), "summary": "prior session"}]
    return []


@pytest.fixture
def patched_db(monkeypatch):
    monkeypatch.setattr(sessions_mod, "read_query", _fake_read_query)
    monkeypatch.setattr(sessions_mod, "write_query", lambda *a, **k: None)
    monkeypatch.setattr(personality_mod, "read_query", _fake_read_query)
    monkeypatch.setattr(memory_mod, "read_query", _fake_read_query)
    monkeypatch.setattr(memory_mod, "write_query", lambda *a, **k: None)


def test_session_start_payload_is_lean(patched_db):
    resp = asyncio.run(session_start(SessionStart(source="test")))

    # (i) personality present once, NOT duplicated inside working_memory
    assert "personality" in resp
    assert "personality" not in resp["working_memory"]

    # (ii) junk priorities filtered, real ones kept, capped
    priorities = resp["personality"]["priorities"]
    kept = {p["key"] for p in priorities}
    assert kept == set(REAL_KEYS)
    assert len(priorities) <= 10
    assert all("_last" not in p for p in priorities)

    # trailing instruction field dropped
    assert "instruction" not in resp

    # working_memory keeps its distinct fields
    for field in ("active_paths", "hub_nodes", "recent_topics",
                  "toolbox", "flagged_issues"):
        assert field in resp["working_memory"]

    # Expand-contract: existing top-level keys remain; context_index is additive.
    for key in ("session_id", "personality", "working_memory", "recent_sessions"):
        assert key in resp
    assert "context_index" in resp
    assert "context_index" not in resp["working_memory"]
    ci = resp["context_index"]
    for field in ("paths", "flagged_issues", "tools", "hubs"):
        assert field in ci
    assert ci["paths"] == [{"name": "test-estimador", "n": 2}]
    blob_ci = json.dumps(ci)
    assert '"body"' not in blob_ci
    assert "body" not in _all_keys(ci)

    # (iii) lean in the common case, and always under the hard cap
    size = _serialized_len(resp)
    assert size < 3000, f"expected <3000 chars, got {size}"
    assert size <= _SESSION_START_CHAR_CAP
    assert "_truncated" not in resp
    assert "identity_warning" not in resp


def test_session_start_anonymous_source_warns_and_keeps_context_index(patched_db):
    warned = asyncio.run(session_start(SessionStart(source="cli")))
    assert "identity_warning" in warned
    assert "context_index" in warned
    assert "paths" in warned["context_index"]
    named = asyncio.run(session_start(SessionStart(source="grok-laptop")))
    assert "identity_warning" not in named
    assert "context_index" in named


def test_session_start_flagged_issues_full_in_wm_address_in_index(monkeypatch):
    """Money-risk essays stay full-length in WM; context_index is id/title/kind only."""
    essay = (
        "BLOCKED: ACME has no verified estimación (unit-a) or invoice/remisión format. "
        + ("OPEN QUESTION " * 40)
    )
    assert len(essay) > CONTEXT_INDEX_TITLE_MAX

    def fake_read(sql, params=()):
        s = " ".join(sql.split())
        if "FROM personality WHERE confidence > 0.3" in s:
            return [
                {"domain": "identity", "key": "name", "value": "Owner",
                 "confidence": 0.5, "last_reinforced": "2026-01-01"},
            ]
        if "FROM paths WHERE last_recalled" in s:
            return [{"name": "acme-doc-kit", "note_ids": "[]", "recall_count": 0}]
        if "FROM links" in s or "FROM notes" in s:
            return []
        if "SELECT topics FROM sessions" in s:
            return [{"topics": json.dumps(["estimacion"])}]
        if "FROM toolbox" in s:
            return [{"id": "mcp_server:local-agents", "name": "local-agents",
                     "category": "mcp_server"}]
        if "FROM patterns" in s:
            return [
                {"id": 99, "type": "knowledge_gap", "description": essay},
            ]
        if "id, source, topics, summary FROM sessions" in s:
            return []
        return []

    monkeypatch.setattr(sessions_mod, "read_query", fake_read)
    monkeypatch.setattr(sessions_mod, "write_query", lambda *a, **k: None)
    monkeypatch.setattr(personality_mod, "read_query", fake_read)
    monkeypatch.setattr(memory_mod, "read_query", fake_read)
    monkeypatch.setattr(memory_mod, "write_query", lambda *a, **k: None)

    resp = asyncio.run(session_start(SessionStart(source="test")))
    assert essay in resp["working_memory"]["flagged_issues"]
    assert resp["working_memory"]["flagged_issues"][0] == essay
    fi = resp["context_index"]["flagged_issues"]
    assert len(fi) == 1
    assert fi[0]["id"].startswith("pattern:knowledge_gap:")
    assert fi[0]["id"] != "99"
    assert fi[0]["kind"] == "knowledge_gap"
    assert fi[0]["title"] == essay[:CONTEXT_INDEX_TITLE_MAX]
    assert len(fi[0]["title"]) <= CONTEXT_INDEX_TITLE_MAX
    assert "body" not in _all_keys(resp["context_index"])
    assert "description" not in _all_keys(resp["context_index"])
    assert resp["context_index"]["tools"] == [{"id": "mcp_server:local-agents"}]
    for key in ("session_id", "personality", "working_memory", "recent_sessions"):
        assert key in resp
    assert _serialized_len(resp) <= _SESSION_START_CHAR_CAP


def test_session_start_http_caps_oversized_personality(monkeypatch):
    """Real POST /sessions/start must stay under the indent=2 MCP size cap."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    sentinel = "SENTINEL_HTTP_PERSONALITY_TAIL_SHOULD_NOT_LEAK"
    huge = ("Q" * 20000) + sentinel
    ordinary_wm = {
        "recent_topics": ["vault", "continuation"],
        "hub_nodes": [{"id": "n1", "title": "hub"}],
        "active_paths": [],
        "flagged_issues": [],
        "toolbox": {"recent_tools": [], "anti_patterns": []},
    }
    ordinary_recent_rows = [
        {
            "id": "abc123def456",
            "source": "cli",
            "summary": "prior session",
            "topics": json.dumps(["x"]),
        }
    ]
    expected_recent = [
        {
            "id": "abc123def456",
            "source": "cli",
            "summary": "prior session",
            "topics": ["x"],
            "unknown_fields": [],
        }
    ]

    async def fake_personality_summary():
        return {"identity_blob": huge}

    async def fake_build_working_memory(personality=None):
        return dict(ordinary_wm)

    def fake_read(sql, params=()):
        s = " ".join(sql.split())
        if "id, source, topics, summary FROM sessions" in s:
            return list(ordinary_recent_rows)
        return []

    monkeypatch.setattr(sessions_mod, "write_query", lambda *a, **k: None)
    monkeypatch.setattr(sessions_mod, "read_query", fake_read)
    monkeypatch.setattr(personality_mod, "personality_summary", fake_personality_summary)
    monkeypatch.setattr(memory_mod, "build_working_memory", fake_build_working_memory)

    app = FastAPI()
    app.include_router(sessions_mod.router)
    client = TestClient(app)
    r = client.post("/sessions/start", json={"source": "test"})
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data.get("session_id"), str) and data["session_id"]
    assert data.get("_truncated") is True
    assert data.get("personality") == {"_truncated": True}
    # Ordinary WM / recent sessions survive a personality-only overflow.
    assert data.get("working_memory") == ordinary_wm
    assert data.get("recent_sessions") == expected_recent
    blob = json.dumps(data, ensure_ascii=False, indent=2)
    assert len(blob) <= _SESSION_START_CHAR_CAP
    assert sentinel not in blob
    assert "Q" * 100 not in blob


def test_session_start_http_multi_block_pathological_floor(monkeypatch):
    """Multi-block pathological overflow keeps session_id/shape under the cap."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    sentinel_p = "SENTINEL_HTTP_MULTI_PERSONALITY"
    sentinel_w = "SENTINEL_HTTP_MULTI_WORKING"

    async def fake_personality_summary():
        return {"identity_blob": ("P" * 20000) + sentinel_p}

    async def fake_build_working_memory(personality=None):
        return {"blob": ("W" * 20000) + sentinel_w}

    def fake_read(sql, params=()):
        s = " ".join(sql.split())
        if "id, source, topics, summary FROM sessions" in s:
            return [
                {
                    "id": "r1",
                    "source": "test",
                    "topics": json.dumps(["x"]),
                    "summary": "R" * 20000 + "SENTINEL_HTTP_MULTI_RECENT",
                }
            ]
        return []

    monkeypatch.setattr(sessions_mod, "write_query", lambda *a, **k: None)
    monkeypatch.setattr(sessions_mod, "read_query", fake_read)
    monkeypatch.setattr(personality_mod, "personality_summary", fake_personality_summary)
    monkeypatch.setattr(memory_mod, "build_working_memory", fake_build_working_memory)

    app = FastAPI()
    app.include_router(sessions_mod.router)
    client = TestClient(app)
    r = client.post("/sessions/start", json={"source": "test"})
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data.get("session_id"), str) and data["session_id"]
    assert data.get("_truncated") is True
    assert data.get("personality") == {"_truncated": True}
    assert data.get("working_memory") == {"_truncated": True}
    assert data.get("recent_sessions") == []
    blob = json.dumps(data, ensure_ascii=False, indent=2)
    assert len(blob) <= _SESSION_START_CHAR_CAP
    assert sentinel_p not in blob
    assert sentinel_w not in blob
    assert "SENTINEL_HTTP_MULTI_RECENT" not in blob


def test_session_start_http_caps_oversized_toolbox_working_memory(monkeypatch):
    """Real POST /sessions/start preserves personality/recent on toolbox overflow."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    sentinel = "SENTINEL_HTTP_TOOLBOX_TAIL_SHOULD_NOT_LEAK"
    ordinary_personality = {
        "identity": [{"key": "name", "value": "Owner"}],
        "priorities": [{"key": "active_topic_vault", "value": "ship"}],
    }
    ordinary_recent_rows = [
        {
            "id": "abc123def456",
            "source": "cli",
            "summary": "prior session",
            "topics": json.dumps(["x"]),
        }
    ]
    expected_recent = [
        {
            "id": "abc123def456",
            "source": "cli",
            "summary": "prior session",
            "topics": ["x"],
            "unknown_fields": [],
        }
    ]

    async def fake_personality_summary():
        return dict(ordinary_personality)

    async def fake_build_working_memory(personality=None):
        return {
            "recent_topics": ["vault"],
            "hub_nodes": [{"id": "n1", "title": "hub"}],
            "active_paths": [],
            "flagged_issues": [],
            "toolbox": {
                "recent_tools": [
                    {"name": f"tool-{i}", "blob": ("T" * 3000) + sentinel}
                    for i in range(8)
                ],
                "anti_patterns": [("A" * 4000) + sentinel for _ in range(4)],
            },
        }

    def fake_read(sql, params=()):
        s = " ".join(sql.split())
        if "id, source, topics, summary FROM sessions" in s:
            return list(ordinary_recent_rows)
        return []

    monkeypatch.setattr(sessions_mod, "write_query", lambda *a, **k: None)
    monkeypatch.setattr(sessions_mod, "read_query", fake_read)
    monkeypatch.setattr(personality_mod, "personality_summary", fake_personality_summary)
    monkeypatch.setattr(memory_mod, "build_working_memory", fake_build_working_memory)

    app = FastAPI()
    app.include_router(sessions_mod.router)
    client = TestClient(app)
    r = client.post("/sessions/start", json={"source": "test"})
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data.get("session_id"), str) and data["session_id"]
    assert data.get("_truncated") is True
    assert data.get("working_memory") == {"_truncated": True}
    assert data.get("personality") == ordinary_personality
    assert data.get("recent_sessions") == expected_recent
    blob = json.dumps(data, ensure_ascii=False, indent=2)
    assert len(blob) <= _SESSION_START_CHAR_CAP
    assert sentinel not in blob


def _json_dumps_call_has_ensure_ascii_false(call: ast.Call) -> bool:
    func = call.func
    if not (
        isinstance(func, ast.Attribute)
        and func.attr == "dumps"
        and isinstance(func.value, ast.Name)
        and func.value.id == "json"
    ):
        return False
    has_ensure_ascii_false = False
    for kw in call.keywords:
        if kw.arg == "indent":
            return False
        if kw.arg == "ensure_ascii":
            if isinstance(kw.value, ast.Constant) and kw.value.value is False:
                has_ensure_ascii_false = True
            else:
                return False
    return has_ensure_ascii_false


def _session_start_compact_ensure_ascii_false_from_source(src: str) -> bool:
    """Bind compact ensure_ascii=False to the exact session_start def only."""
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "session_start":
            for child in ast.walk(node):
                if isinstance(child, ast.Return) and isinstance(child.value, ast.Call):
                    if _json_dumps_call_has_ensure_ascii_false(child.value):
                        return True
            return False
    return False


def test_session_start_cap_binds_mcp_compact_serializer():
    """Cap measure (indent=2) is conservative vs exact MCP session_start compact dumps."""
    mcp_src = (
        Path(__file__).resolve().parents[1] / "brain" / "mcp_server.py"
    ).read_text()
    assert _session_start_compact_ensure_ascii_false_from_source(mcp_src)

    tree = ast.parse(mcp_src)
    ss = next(
        n
        for n in tree.body
        if isinstance(n, ast.AsyncFunctionDef) and n.name == "session_start"
    )
    ss_segment = ast.get_source_segment(mcp_src, ss)
    assert ss_segment is not None
    assert "return json.dumps(result, ensure_ascii=False)" in ss_segment
    # Return call itself must be compact (no indent kw) — comments may mention indent=2.
    ret_dumps = [
        child.value
        for child in ast.walk(ss)
        if isinstance(child, ast.Return) and isinstance(child.value, ast.Call)
        and _json_dumps_call_has_ensure_ascii_false(child.value)
    ]
    assert len(ret_dumps) == 1
    assert all(kw.arg != "indent" for kw in ret_dumps[0].keywords)

    # Sibling tools with ensure_ascii=False must not satisfy the exact-fn guard.
    ascii_default_ss = ss_segment.replace(
        "return json.dumps(result, ensure_ascii=False)",
        "return json.dumps(result)",
        1,
    )
    assert ascii_default_ss != ss_segment
    sibling_keep = "\n\n".join(
        seg
        for n in tree.body
        if isinstance(n, ast.AsyncFunctionDef)
        and n.name != "session_start"
        and (seg := ast.get_source_segment(mcp_src, n))
        and "return json.dumps(result, ensure_ascii=False)" in seg
    )
    assert sibling_keep
    assert not _session_start_compact_ensure_ascii_false_from_source(
        ascii_default_ss + "\n\n" + sibling_keep
    )

    meas_src = inspect.getsource(sessions_mod._serialized_len)
    assert "ensure_ascii=False" in meas_src
    assert "indent=2" in meas_src

    # Behavioral: indent=2 measure is conservative (char count) vs compact MCP.
    payload = {"summary": "字🎯vault", "topics": ["continuación", "東京"]}
    measured = _serialized_len(payload)
    compact = len(json.dumps(payload, ensure_ascii=False))
    ascii_escaped = len(json.dumps(payload, ensure_ascii=True))
    assert measured >= compact
    assert measured > compact  # indent whitespace expands non-trivial payloads
    assert compact < ascii_escaped


# ---------------------------------------------------------------------------
# Legacy recent-row normalization + no-orphan failure boundaries (R13)
# ---------------------------------------------------------------------------

_LONE_SURROGATE = "\ud800"
_SURROGATE_LEAK_NEEDLES = (_LONE_SURROGATE, "\\ud800", "ud800")


def test_session_start_normalizes_poisoned_legacy_recent_row(monkeypatch):
    """POST /sessions/start bounds surrogate/oversize newest row; one insert after cap."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    leak_suffix = "LEAK-RECENT-SUFFIX-sk-live-example"
    poison_id = ("I" * CONTINUATION_ID_MAX_LEN) + leak_suffix
    poison_summary = ("S" * CONTINUATION_SUMMARY_MAX_LEN) + leak_suffix
    poison_topics = [
        f"T{i}-" + ("x" * CONTINUATION_TOPIC_MAX_LEN) + leak_suffix
        for i in range(CONTINUATION_TOPICS_MAX + 3)
    ]
    poison_topics[0] = _LONE_SURROGATE + "TOPIC-LEAK"
    # Newest-first ordering: poisoned row first, then a valid older row.
    recent_rows = [
        {
            "id": poison_id,
            "source": "cli" + _LONE_SURROGATE + "SRC",
            "topics": json.dumps([_LONE_SURROGATE + "x", "vault"], ensure_ascii=True),
            "summary": "sum" + _LONE_SURROGATE + "mary" + leak_suffix,
        },
        {
            "id": "ok-older",
            "source": "cli",
            "topics": json.dumps(["continuation"]),
            "summary": "ordinary prior session",
        },
        # Oversize-only row (scalars OK) still gets truncation markers.
        {
            "id": "oversize-ok",
            "source": "web",
            "topics": json.dumps(poison_topics[1:], ensure_ascii=True),
            "summary": poison_summary,
        },
    ]
    inserts = []

    async def fake_personality_summary():
        return {"identity": [{"key": "name", "value": "Owner"}]}

    async def fake_build_working_memory(personality=None):
        return {
            "recent_topics": ["vault"],
            "hub_nodes": [],
            "active_paths": [],
            "flagged_issues": [],
            "toolbox": {"recent_tools": [], "anti_patterns": []},
        }

    def fake_read(sql, params=()):
        s = " ".join(sql.split())
        if "id, source, topics, summary FROM sessions" in s:
            return list(recent_rows)
        return []

    def fake_write(sql, params=()):
        s = " ".join(sql.split())
        inserts.append((s, params))
        return 1

    monkeypatch.setattr(sessions_mod, "read_query", fake_read)
    monkeypatch.setattr(sessions_mod, "write_query", fake_write)
    monkeypatch.setattr(personality_mod, "personality_summary", fake_personality_summary)
    monkeypatch.setattr(memory_mod, "build_working_memory", fake_build_working_memory)

    app = FastAPI()
    app.include_router(sessions_mod.router)
    client = TestClient(app)
    r = client.post("/sessions/start", json={"source": "test"})
    assert r.status_code == 200
    data = r.json()
    blob = json.dumps(data, ensure_ascii=False)
    blob.encode("utf-8")
    assert len(json.dumps(data, ensure_ascii=False, indent=2)) <= _SESSION_START_CHAR_CAP

    recent = data["recent_sessions"]
    assert len(recent) == 3
    assert recent[0]["id"] == poison_id[:CONTINUATION_ID_MAX_LEN]
    assert recent[0]["source"] == CALLER_SOURCE_UNKNOWN
    assert recent[0]["summary"] is None
    assert recent[0]["topics"] == []
    assert "summary" in recent[0]["unknown_fields"]
    assert "topics" in recent[0]["unknown_fields"]
    assert "id_truncated" in recent[0]["unknown_fields"]

    assert recent[1] == {
        "id": "ok-older",
        "source": "cli",
        "summary": "ordinary prior session",
        "topics": ["continuation"],
        "unknown_fields": [],
    }

    assert recent[2]["id"] == "oversize-ok"
    assert recent[2]["source"] == "web"
    assert recent[2]["summary"] == poison_summary[:CONTINUATION_SUMMARY_MAX_LEN]
    assert len(recent[2]["topics"]) <= CONTINUATION_TOPICS_MAX
    assert all(len(t) <= CONTINUATION_TOPIC_MAX_LEN for t in recent[2]["topics"])
    assert "summary_truncated" in recent[2]["unknown_fields"]
    assert "topics_truncated" in recent[2]["unknown_fields"]

    for needle in _SURROGATE_LEAK_NEEDLES:
        assert needle not in blob
    assert leak_suffix not in blob
    assert "sk-live-example" not in blob
    assert "TOPIC-LEAK" not in blob

    # Exactly one session insert, and only after safe response construction.
    session_inserts = [w for w in inserts if "INSERT INTO sessions" in w[0]]
    assert len(session_inserts) == 1
    assert session_inserts[0][1][0] == data["session_id"]
    assert session_inserts[0][1][1] == "test"


def test_session_start_memory_error_does_not_insert(monkeypatch):
    """MemoryError during context construction must not create a session row."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    writes = []

    async def boom_personality():
        raise MemoryError("simulated oom in personality_summary")

    def spy_write(sql, params=()):
        writes.append((" ".join(sql.split()), params))
        raise AssertionError("write_query must not run after MemoryError")

    monkeypatch.setattr(sessions_mod, "write_query", spy_write)
    monkeypatch.setattr(sessions_mod, "read_query", lambda *a, **k: [])
    monkeypatch.setattr(personality_mod, "personality_summary", boom_personality)
    monkeypatch.setattr(
        memory_mod,
        "build_working_memory",
        lambda **k: (_ for _ in ()).throw(AssertionError("memory must not run")),
    )

    app = FastAPI()
    app.include_router(sessions_mod.router)
    client = TestClient(app, raise_server_exceptions=True)
    with pytest.raises(MemoryError):
        client.post("/sessions/start", json={"source": "test"})
    assert writes == []


def test_session_start_db_error_does_not_insert(monkeypatch):
    """Representative DB failure while loading recent rows must not insert."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    writes = []

    async def fake_personality_summary():
        return {"identity": []}

    async def fake_build_working_memory(personality=None):
        return {
            "recent_topics": [],
            "hub_nodes": [],
            "active_paths": [],
            "flagged_issues": [],
            "toolbox": {"recent_tools": [], "anti_patterns": []},
        }

    def boom_read(sql, params=()):
        s = " ".join(sql.split())
        if "id, source, topics, summary FROM sessions" in s:
            raise RuntimeError("simulated sqlite operational failure")
        return []

    def spy_write(sql, params=()):
        writes.append((" ".join(sql.split()), params))
        raise AssertionError("write_query must not run after DB failure")

    monkeypatch.setattr(sessions_mod, "read_query", boom_read)
    monkeypatch.setattr(sessions_mod, "write_query", spy_write)
    monkeypatch.setattr(personality_mod, "personality_summary", fake_personality_summary)
    monkeypatch.setattr(memory_mod, "build_working_memory", fake_build_working_memory)

    app = FastAPI()
    app.include_router(sessions_mod.router)
    client = TestClient(app, raise_server_exceptions=True)
    with pytest.raises(RuntimeError, match="simulated sqlite"):
        client.post("/sessions/start", json={"source": "test"})
    assert writes == []


def test_session_start_missing_module_returns_unavailable_marker(monkeypatch):
    """ImportError for optional personality module yields fixed _unavailable."""
    import sys

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    inserts = []

    async def fake_build_working_memory(personality=None):
        assert personality == _SESSION_START_UNAVAILABLE
        return {
            "recent_topics": [],
            "hub_nodes": [],
            "active_paths": [],
            "flagged_issues": [],
            "toolbox": {"recent_tools": [], "anti_patterns": []},
        }

    def fake_read(sql, params=()):
        return []

    def fake_write(sql, params=()):
        inserts.append((" ".join(sql.split()), params))
        return 1

    monkeypatch.setitem(sys.modules, "brain.api.personality", None)
    monkeypatch.setattr(sessions_mod, "read_query", fake_read)
    monkeypatch.setattr(sessions_mod, "write_query", fake_write)
    monkeypatch.setattr(memory_mod, "build_working_memory", fake_build_working_memory)

    app = FastAPI()
    app.include_router(sessions_mod.router)
    client = TestClient(app)
    r = client.post("/sessions/start", json={"source": "test"})
    assert r.status_code == 200
    data = r.json()
    assert data["personality"] == _SESSION_START_UNAVAILABLE
    assert data["personality"] != {}
    assert len([w for w in inserts if "INSERT INTO sessions" in w[0]]) == 1
    assert normalize_caller_source("test") == "test"
