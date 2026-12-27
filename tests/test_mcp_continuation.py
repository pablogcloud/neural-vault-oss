"""MCP continuation_status / continuation_query wire to the REST contract."""
from __future__ import annotations

import asyncio
import json
import sys
import types

import pytest

# Local synthetic mcp.server.fastmcp — mirrors repository monkeypatch patterns.
# Must be installed before importing brain.mcp_server; no user-home dependency.
if "mcp.server.fastmcp" not in sys.modules:
    _mcp = types.ModuleType("mcp")
    _mcp_server = types.ModuleType("mcp.server")
    _fastmcp = types.ModuleType("mcp.server.fastmcp")

    class FastMCP:
        def __init__(self, *args, **kwargs):
            pass

        def tool(self, *args, **kwargs):
            def deco(fn):
                return fn

            return deco

    _fastmcp.FastMCP = FastMCP
    sys.modules["mcp"] = _mcp
    sys.modules["mcp.server"] = _mcp_server
    sys.modules["mcp.server.fastmcp"] = _fastmcp

import brain.mcp_server as m  # noqa: E402


def _capture_api():
    seen = []

    async def fake(method, path, **kwargs):
        seen.append(
            {
                "method": method,
                "path": path,
                "json": kwargs.get("json"),
                "params": kwargs.get("params"),
            }
        )
        if path.endswith("/status"):
            return {
                "schema_version": "continuation.v1",
                "health": "empty",
                "counts": {"closed": 0, "gaps": 0},
                "latest_closed_at": None,
                "warnings": ["No closed sessions available for continuation."],
            }
        return {
            "schema_version": "continuation.v1",
            "health": "ready",
            "items": [],
            "warnings": [],
        }

    return fake, seen


def test_continuation_status_uses_client_source(monkeypatch):
    fake, seen = _capture_api()
    monkeypatch.setattr(m, "_api", fake)
    monkeypatch.setattr(
        m,
        "_current_client_name",
        lambda: "grok-cli",
    )

    async def boom(*a, **k):
        raise AssertionError("_ensure_session must not run for continuation_status")

    monkeypatch.setattr(m, "_ensure_session", boom)

    out = json.loads(asyncio.run(m.continuation_status()))
    assert out["schema_version"] == "continuation.v1"
    assert out["health"] == "empty"
    assert set(out["counts"].keys()) >= {"closed", "gaps"}
    assert "closed_session_count" not in out
    assert seen[0]["method"] == "GET"
    assert seen[0]["path"] == "/sessions/continuation/status"
    assert seen[0]["params"]["caller_source"] == "grok"


def test_continuation_query_posts_bounded_body(monkeypatch):
    fake, seen = _capture_api()
    monkeypatch.setattr(m, "_api", fake)
    monkeypatch.setattr(m, "_current_client_name", lambda: "claude-ai")

    async def boom(*a, **k):
        raise AssertionError("_ensure_session must not run for continuation_query")

    monkeypatch.setattr(m, "_ensure_session", boom)

    out = json.loads(asyncio.run(m.continuation_query(limit=3)))
    assert out["schema_version"] == "continuation.v1"
    assert "items" in out
    assert "sessions" not in out
    assert seen[0]["method"] == "POST"
    assert seen[0]["path"] == "/sessions/continuation/query"
    body = seen[0]["json"]
    assert body["schema_version"] == "continuation.v1"
    assert body["limit"] == 3
    assert body["caller_source"] == "claude-web"
    assert "search" not in body


def test_continuation_query_rejects_out_of_range_and_non_integer(monkeypatch):
    fake, seen = _capture_api()
    monkeypatch.setattr(m, "_api", fake)
    monkeypatch.setattr(m, "_current_client_name", lambda: "codex")

    for bad in (0, 9, -1, 99, True, False, 3.5, "5", None, "8"):
        seen.clear()
        with pytest.raises(ValueError, match="1..8"):
            asyncio.run(m.continuation_query(limit=bad))
        assert seen == []


def test_continuation_query_accepts_bounds_one_and_eight(monkeypatch):
    fake, seen = _capture_api()
    monkeypatch.setattr(m, "_api", fake)
    monkeypatch.setattr(m, "_current_client_name", lambda: "codex")

    for ok in (1, 8):
        seen.clear()
        out = json.loads(asyncio.run(m.continuation_query(limit=ok)))
        assert out["schema_version"] == "continuation.v1"
        assert seen[0]["json"]["limit"] == ok
        assert seen[0]["json"]["caller_source"] == "codex"


def test_continuation_docstrings_cover_contract_semantics():
    status_doc = m.continuation_status.__doc__ or ""
    query_doc = m.continuation_query.__doc__ or ""
    for doc in (status_doc, query_doc):
        assert "continuation" in doc.lower()
        assert "1" in doc and "8" in doc or "bounded" in doc.lower() or "Limit" in doc
        assert "provider-local" in doc or "local memory" in doc or "prior work" in doc
        assert "fresh" in doc.lower() or "mandatory" in doc.lower()
    assert "gaps_present" in query_doc or "unknown_fields" in query_doc
    assert "newest" in query_doc.lower() or "historical" in query_doc.lower()
    assert "opaque id" in query_doc.lower() or "opaque" in query_doc.lower()
