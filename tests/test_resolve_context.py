"""resolve_context returns addresses only — never note bodies."""
from __future__ import annotations

import asyncio
import json
import sys
import types

from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain.api import memory as memory_mod
from brain.api.memory import build_resolve_context

# Local synthetic mcp.server.fastmcp — mirrors test_mcp_continuation.py.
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

        def get_context(self):
            raise RuntimeError("no synthetic MCP context installed")

    _fastmcp.FastMCP = FastMCP
    sys.modules["mcp"] = _mcp
    sys.modules["mcp.server"] = _mcp_server
    sys.modules["mcp.server.fastmcp"] = _fastmcp

import brain.mcp_server as m  # noqa: E402


def _assert_no_bodies(obj):
    forbidden = {"body", "snippet", "content", "description", "value"}
    if isinstance(obj, dict):
        assert not (forbidden & set(obj)), f"forbidden keys in {obj!r}"
        for v in obj.values():
            _assert_no_bodies(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_no_bodies(v)


def _fake_read(sql, params=()):
    s = " ".join(sql.split())
    if "FROM paths" in s:
        return [
            {"name": "neural-vault-playbook", "note_ids": json.dumps(["n1", "n2"])},
            {"name": "unrelated", "note_ids": "[]"},
        ]
    if "FROM toolbox" in s:
        return [
            {
                "id": "mcp_server:local-agents",
                "name": "local-agents",
                "pack": "mcp_server",
                "repos": "neural-vault",
                "when_task": "batch offload",
                "description": "SHOULD NOT APPEAR IN OUTPUT",
                "body": "LEAK",
            }
        ]
    if "FROM notes" in s:
        assert "body" not in s.lower()
        return [{"id": "hub_neural_vault"}]
    if "FROM links" in s:
        return [{"id": "neighbor_a"}, {"id": "hub_neural_vault"}]
    return []


def test_resolve_context_fixture_has_no_body_keys(monkeypatch):
    monkeypatch.setattr(memory_mod, "read_query", _fake_read)
    out = asyncio.run(build_resolve_context("neural", cwd="neural-vault"))
    assert out["paths"] == [{"name": "neural-vault-playbook", "n": 2}]
    assert {"id": "mcp_server:local-agents"} in out["tools"]
    assert {"id": "hub_neural_vault"} in out["notes"]
    assert {"id": "neighbor_a"} in out["neighbors"]
    _assert_no_bodies(out)
    blob = json.dumps(out, ensure_ascii=False)
    assert "body" not in blob.lower()
    assert "SHOULD NOT APPEAR" not in blob
    assert "LEAK" not in blob
    assert len(blob) < 2000


def test_resolve_context_http_payload_small(monkeypatch):
    monkeypatch.setattr(memory_mod, "read_query", _fake_read)
    app = FastAPI()
    app.include_router(memory_mod.router)
    client = TestClient(app)
    r = client.post(
        "/memory/resolve-context",
        json={"query": "neural", "cwd": "/home/dev/Projects/neural-vault"},
    )
    assert r.status_code == 200
    data = r.json()
    _assert_no_bodies(data)
    assert set(data) == {"paths", "tools", "notes", "neighbors"}
    assert len(json.dumps(data)) < 2000


def test_resolve_context_tokenizes_multiword_query(monkeypatch):
    monkeypatch.setattr(memory_mod, "read_query", _fake_read)
    out = asyncio.run(
        build_resolve_context("neural vault context_index toolbox pack")
    )
    assert out["paths"] == [{"name": "neural-vault-playbook", "n": 2}]
    assert {"id": "mcp_server:local-agents"} in out["tools"]
    _assert_no_bodies(out)


def test_resolve_context_cwd_basename_queries_notes(monkeypatch):
    monkeypatch.setattr(memory_mod, "read_query", _fake_read)
    out = asyncio.run(
        build_resolve_context("", cwd="/home/dev/Projects/neural-vault")
    )
    assert {"id": "hub_neural_vault"} in out["notes"]


def test_resolve_context_cwd_basename_matches_path(monkeypatch):
    monkeypatch.setattr(memory_mod, "read_query", _fake_read)
    out = asyncio.run(
        build_resolve_context("", cwd="/home/dev/Projects/neural-vault")
    )
    assert out["paths"] == [{"name": "neural-vault-playbook", "n": 2}]


def test_resolve_context_empty_query(monkeypatch):
    monkeypatch.setattr(memory_mod, "read_query", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("no DB on empty query")
    ))
    out = asyncio.run(build_resolve_context("  "))
    assert out == {"paths": [], "tools": [], "notes": [], "neighbors": []}


def test_mcp_resolve_context_wraps_api(monkeypatch):
    posted = {}

    async def fake_api(method, path, **kwargs):
        posted["method"] = method
        posted["path"] = path
        posted["json"] = kwargs.get("json")
        return {
            "paths": [{"name": "x", "n": 0}],
            "tools": [{"id": "skill:impeccable"}],
            "notes": [{"id": "n1"}],
            "neighbors": [],
        }

    monkeypatch.setattr(m, "_api", fake_api)
    raw = asyncio.run(m.resolve_context("impeccable", cwd="/tmp"))
    data = json.loads(raw)
    assert posted["method"] == "POST"
    assert posted["path"] == "/memory/resolve-context"
    assert posted["json"] == {"query": "impeccable", "cwd": "/tmp"}
    _assert_no_bodies(data)
    assert "body" not in raw
