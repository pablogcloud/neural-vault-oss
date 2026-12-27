# tests/test_param_aliases.py
"""Server-side parameter aliases for the two most-mis-keyed capture tools.

session_insight must accept the insight text as `content` OR `insight`;
record_lesson must accept the rule text as `lesson` OR `content`. Sessions
repeatedly guess the wrong key, and dropping the write is worse than tolerating
the alias.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import brain.mcp_server as m
from brain.api.sessions import InsightRequest


class _ClientSession:
    pass


def _install_started_context(monkeypatch, session_id: str = "s1"):
    m._session_states.clear()
    context = SimpleNamespace(session=_ClientSession())
    monkeypatch.setattr(m.mcp, "get_context", lambda: context)
    _, state = m._context_session_state()
    state.session_id = session_id
    state.start_result = {"session_id": session_id}
    return context


# ---------------------------------------------------------------------------
# Server API model (direct HTTP payload boundary)
# ---------------------------------------------------------------------------

def test_insight_request_accepts_insight_alias():
    r = InsightRequest.model_validate({"insight": "found it", "tags": ["a"]})
    assert r.content == "found it"
    assert r.tags == ["a"]


def test_insight_request_accepts_content():
    r = InsightRequest.model_validate({"content": "canonical"})
    assert r.content == "canonical"


def test_insight_request_content_wins_when_both():
    r = InsightRequest.model_validate({"content": "c", "insight": "i"})
    assert r.content == "c"


# ---------------------------------------------------------------------------
# MCP tool layer (where sessions actually pass the wrong kwarg)
# ---------------------------------------------------------------------------

def _capture_api():
    seen = {}

    async def fake(method, path, **kwargs):
        seen["method"] = method
        seen["path"] = path
        seen["json"] = kwargs.get("json")
        seen["params"] = kwargs.get("params")
        return {"ok": True}

    return fake, seen


def test_session_insight_accepts_insight_kwarg(monkeypatch):
    fake, seen = _capture_api()
    monkeypatch.setattr(m, "_api", fake)
    _install_started_context(monkeypatch)

    asyncio.run(m.session_insight(insight="via alias"))
    assert seen["json"]["content"] == "via alias"


def test_session_insight_accepts_content_kwarg(monkeypatch):
    fake, seen = _capture_api()
    monkeypatch.setattr(m, "_api", fake)
    _install_started_context(monkeypatch)

    asyncio.run(m.session_insight(content="canonical"))
    assert seen["json"]["content"] == "canonical"


def test_session_insight_missing_both_is_error(monkeypatch):
    async def must_not_call(*a, **k):
        raise AssertionError("_api should not be called when text is missing")

    monkeypatch.setattr(m, "_api", must_not_call)

    out = json.loads(asyncio.run(m.session_insight()))
    assert "error" in out


def test_record_lesson_accepts_content_kwarg(monkeypatch):
    fake, seen = _capture_api()
    monkeypatch.setattr(m, "_api", fake)

    asyncio.run(m.record_lesson(content="always branch before committing"))
    assert seen["params"]["description"] == "always branch before committing"
    assert seen["params"]["type"] == "lesson_rule"


def test_record_lesson_accepts_lesson_kwarg(monkeypatch):
    fake, seen = _capture_api()
    monkeypatch.setattr(m, "_api", fake)

    asyncio.run(m.record_lesson(lesson="prefer editing over creating"))
    assert seen["params"]["description"] == "prefer editing over creating"


def test_record_lesson_missing_both_is_error(monkeypatch):
    async def must_not_call(*a, **k):
        raise AssertionError("_api should not be called when text is missing")

    monkeypatch.setattr(m, "_api", must_not_call)
    out = json.loads(asyncio.run(m.record_lesson()))
    assert "error" in out
