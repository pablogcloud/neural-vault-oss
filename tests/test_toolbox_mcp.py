# tests/test_toolbox_mcp.py
"""Regression tests for the toolbox MCP formatting layer.

toolbox_lookup/toolbox_suggest crashed with "NoneType is not subscriptable" on
any result whose top hits had a NULL `description` column: dict(row) carries the
column through as None (key present), so `.get("description", "")` returned None
and None[:100] raised. These tests pin the fix — a NULL description must render
as an empty string, never crash.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import brain.mcp_server as m


class _ClientSession:
    def __init__(self, client_name: str = ""):
        self.client_params = SimpleNamespace(
            clientInfo=SimpleNamespace(name=client_name)
        )


def _install_context(monkeypatch, client_name: str = ""):
    m._session_states.clear()
    context = SimpleNamespace(session=_ClientSession(client_name))
    monkeypatch.setattr(m.mcp, "get_context", lambda: context)
    return context


def _fake_api(rows):
    async def fake(method, path, **kwargs):
        if path == "/sessions/start":
            return {"session_id": "test-sess"}
        if path == "/toolbox/lookup":
            return rows
        if path == "/toolbox/suggest":
            return {"tools": rows, "workarounds": rows}
        return {}
    return fake


def test_toolbox_lookup_survives_null_description(monkeypatch):
    rows = [
        # The exact shape that crashed: description present but NULL.
        {"id": "skill:x", "name": "alpha", "category": "skill",
         "status": "active", "description": None, "notes": None},
        {"id": "skill:y", "name": "beta", "category": "skill",
         "status": None, "description": "has text", "notes": "a note"},
    ]
    monkeypatch.setattr(m, "_api", _fake_api(rows))
    _install_context(monkeypatch)

    out = asyncio.run(m.toolbox_lookup("playwright"))

    assert isinstance(out, str)
    assert "**alpha**" in out          # NULL-description row still rendered
    assert "**beta**" in out
    assert "has text" in out
    assert "None[" not in out


def test_toolbox_suggest_survives_null_description(monkeypatch):
    rows = [
        {"name": "gamma", "category": "skill", "description": None},
        {"name": "delta", "category": "mcp", "description": "desc"},
    ]
    monkeypatch.setattr(m, "_api", _fake_api(rows))

    out = asyncio.run(m.toolbox_suggest("do a thing"))

    assert isinstance(out, str)
    assert "**gamma**" in out
    assert "**delta**" in out


def test_session_start_posts_inferred_web_source(monkeypatch):
    posted = {}

    async def fake_api(method, path, **kwargs):
        posted["json"] = kwargs.get("json")
        return {"session_id": "web-sess", "personality": {}}

    monkeypatch.setattr(m, "_api", fake_api)
    _install_context(monkeypatch, "claude-ai")

    out = json.loads(asyncio.run(m.session_start()))
    assert out["session_id"] == "web-sess"
    assert posted["json"]["source"] == "claude-web"


def test_session_start_keeps_explicit_machine_source(monkeypatch):
    posted = {}

    async def fake_api(method, path, **kwargs):
        posted["json"] = kwargs.get("json")
        return {"session_id": "mac-sess"}

    monkeypatch.setattr(m, "_api", fake_api)
    _install_context(monkeypatch, "claude-ai")

    asyncio.run(m.session_start(source="grok-laptop"))
    assert posted["json"]["source"] == "grok-laptop"
