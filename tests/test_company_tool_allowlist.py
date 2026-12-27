"""Profile keys do not see or call the nine admin MCP tools."""
from __future__ import annotations

import asyncio
import json
import sys
import types

import pytest

try:
    import mcp.server.fastmcp  # noqa: F401  # real SDK when this env has it
except ImportError:
    pass

if "mcp.server.fastmcp" not in sys.modules:
    _mcp = types.ModuleType("mcp")
    _mcp_server = types.ModuleType("mcp.server")
    _fastmcp = types.ModuleType("mcp.server.fastmcp")

    class FastMCP:
        def __init__(self, *args, **kwargs):
            self.kwargs = kwargs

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
from brain.auth_company import AuthContext  # noqa: E402


DENIED = (
    "update_personality",
    "about_user",
    "get_personality",
    "decide_taxonomy_proposal",
    "run_lint",
    "flush_ingest_batch",
    "judge_session",
    "extract_session_insights",
    "refresh_working_memory",
)


def _resolve(token):
    if token == "admin-token":
        return AuthContext(role="admin")
    if token == "cvk_profile":
        return AuthContext(role="profile", profile=types.SimpleNamespace(slug="member-a-chatgpt"))
    return None


def test_nine_tools_hidden_and_denied_for_profile(monkeypatch):
    monkeypatch.setenv("COMPANY_VAULT", "1")
    monkeypatch.setattr("brain.auth_company.resolve_auth", _resolve)
    calls = []

    async def fake_api(method, path, **kwargs):
        calls.append(path)
        return []

    monkeypatch.setattr(m, "_api", fake_api)
    visible = set(m.visible_tool_names("profile"))
    admin = set(m.visible_tool_names("admin"))
    assert len(DENIED) == 9
    token = m._mcp_bearer.set("cvk_profile")
    try:
        for name in DENIED:
            assert name not in visible
            assert name in admin
            raw = asyncio.run(getattr(m, name)())
            body = json.loads(raw)
            assert body["error"] == "connector_replaced"
            assert body["new_connector_url"] == m.NEW_MCP_URL
    finally:
        m._mcp_bearer.reset(token)
    assert calls == []


def test_admin_still_calls_update_personality(monkeypatch):
    monkeypatch.setenv("COMPANY_VAULT", "1")
    monkeypatch.setattr("brain.auth_company.resolve_auth", _resolve)
    calls = []

    async def fake_api(method, path, **kwargs):
        calls.append((method, path, kwargs.get("headers")))
        return {"ok": True}

    monkeypatch.setattr(m, "_api", fake_api)
    token = m._mcp_bearer.set("admin-token")
    try:
        raw = asyncio.run(m.update_personality("identity", "name", "ACME"))
    finally:
        m._mcp_bearer.reset(token)
    assert json.loads(raw)["ok"] is True
    assert calls[0][1] == "/personality/update"
    assert "update_personality" in m.visible_tool_names("admin")


def test_company_api_forwards_bearer(monkeypatch):
    monkeypatch.setenv("COMPANY_VAULT", "1")
    seen = {}

    class FakeResponse:
        def json(self):
            return {"ok": True}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, path, json=None, params=None, headers=None):
            seen["headers"] = headers
            seen["path"] = path
            return FakeResponse()

    monkeypatch.setattr(m.httpx, "AsyncClient", FakeClient)
    token = m._mcp_bearer.set("admin-token")
    try:
        result = asyncio.run(m._api("POST", "/personality/update", json={"key": "name"}))
    finally:
        m._mcp_bearer.reset(token)
    assert result["ok"] is True
    assert seen["headers"]["Authorization"] == "Bearer admin-token"

    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    seen.clear()
    asyncio.run(m._api("POST", "/personality/update", json={"key": "name"}))
    assert seen["headers"] is None


def test_personal_mode_does_not_deny_tools(monkeypatch):
    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    for name in DENIED:
        assert m.profile_tool_denial(name) is None
        assert name in m.visible_tool_names("profile")
    text = m.active_instructions()
    assert "Neural Vault" in text
    assert "organization Neural Vault" not in text


def test_company_instructions_come_from_the_versioned_file(monkeypatch):
    monkeypatch.setenv("COMPANY_VAULT", "1")
    text = m.active_instructions()
    assert text.startswith("version: 2026-08-14.1")
    assert "organization Neural Vault" in text
    assert "session_start" in text
