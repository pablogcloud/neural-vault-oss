"""Brain sessions are isolated by the exact FastMCP protocol session."""
from __future__ import annotations

import asyncio
import gc
import json
import sys
import types
import weakref

import pytest


# The deterministic test environment intentionally omits the MCP runtime.  Keep
# this synthetic FastMCP local to the MCP-layer tests, matching the existing
# continuation test pattern.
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


class _ClientSession:
    def __init__(self, client_name: str = "cursor"):
        self.client_params = types.SimpleNamespace(
            clientInfo=types.SimpleNamespace(name=client_name)
        )


def _select_context(monkeypatch, client_session: _ClientSession) -> None:
    context = types.SimpleNamespace(session=client_session)
    monkeypatch.setattr(m.mcp, "get_context", lambda: context)


@pytest.fixture(autouse=True)
def _clear_context_states():
    m._session_states.clear()
    yield
    m._session_states.clear()


def test_two_contexts_are_isolated_and_repeat_start_is_idempotent(monkeypatch):
    starts = []
    writes = []

    async def fake_api(method, path, **kwargs):
        if path == "/sessions/start":
            session_id = f"brain-{len(starts) + 1}"
            starts.append((session_id, kwargs["json"]["source"]))
            return {"session_id": session_id}
        writes.append(path)
        return {"ok": True}

    monkeypatch.setattr(m, "_api", fake_api)
    client_a = _ClientSession("cursor")
    client_b = _ClientSession("grok")

    _select_context(monkeypatch, client_a)
    start_a = json.loads(asyncio.run(m.session_start()))

    _select_context(monkeypatch, client_b)
    start_b = json.loads(asyncio.run(m.session_start()))

    _select_context(monkeypatch, client_a)
    repeat_a = json.loads(asyncio.run(m.session_start()))
    asyncio.run(m.session_insight(content="belongs to A"))

    assert start_a["session_id"] == repeat_a["session_id"] == "brain-1"
    assert start_b["session_id"] == "brain-2"
    assert starts == [("brain-1", "cursor"), ("brain-2", "grok")]
    assert writes == ["/sessions/brain-1/insight"]


def test_concurrent_first_calls_create_one_brain_session(monkeypatch):
    start_count = 0

    async def fake_api(method, path, **kwargs):
        nonlocal start_count
        assert path == "/sessions/start"
        start_count += 1
        await asyncio.sleep(0.01)
        return {"session_id": "brain-shared"}

    monkeypatch.setattr(m, "_api", fake_api)
    _select_context(monkeypatch, _ClientSession())

    async def start_concurrently():
        return await asyncio.gather(
            m.session_start(),
            m.session_start(),
            m._ensure_session(),
        )

    results = asyncio.run(start_concurrently())

    assert start_count == 1
    assert json.loads(results[0])["session_id"] == "brain-shared"
    assert json.loads(results[1])["session_id"] == "brain-shared"
    assert results[2] == "brain-shared"


def test_end_clears_only_successful_context_and_new_context_is_independent(monkeypatch):
    starts = []
    paths = []

    async def fake_api(method, path, **kwargs):
        if path == "/sessions/start":
            session_id = f"brain-{len(starts) + 1}"
            starts.append(session_id)
            return {"session_id": session_id}
        paths.append(path)
        if path.endswith("/end"):
            return {"status": "closed", "session_id": path.split("/")[2]}
        return {"ok": True}

    monkeypatch.setattr(m, "_api", fake_api)
    client_a = _ClientSession()
    client_b = _ClientSession()
    client_c = _ClientSession()

    _select_context(monkeypatch, client_a)
    asyncio.run(m.session_start())
    _select_context(monkeypatch, client_b)
    asyncio.run(m.session_start())

    _select_context(monkeypatch, client_a)
    asyncio.run(m.session_end(summary="done"))

    _select_context(monkeypatch, client_b)
    asyncio.run(m.session_insight(content="B remains open"))

    _select_context(monkeypatch, client_c)
    start_c = json.loads(asyncio.run(m.session_start()))

    _select_context(monkeypatch, client_a)
    start_a_again = json.loads(asyncio.run(m.session_start()))

    assert paths == [
        "/sessions/brain-1/end",
        "/sessions/brain-2/insight",
    ]
    assert start_c["session_id"] == "brain-3"
    assert start_a_again["session_id"] == "brain-4"


@pytest.mark.parametrize("failure_mode", ["exception", "error-response"])
def test_failed_close_retains_context_mapping(monkeypatch, failure_mode):
    starts = 0
    insight_paths = []

    async def fake_api(method, path, **kwargs):
        nonlocal starts
        if path == "/sessions/start":
            starts += 1
            return {"session_id": "brain-retained"}
        if path.endswith("/end"):
            if failure_mode == "exception":
                raise RuntimeError("close failed")
            return {"error": "close failed"}
        insight_paths.append(path)
        return {"ok": True}

    monkeypatch.setattr(m, "_api", fake_api)
    _select_context(monkeypatch, _ClientSession())

    asyncio.run(m.session_start())
    if failure_mode == "exception":
        with pytest.raises(RuntimeError, match="close failed"):
            asyncio.run(m.session_end())
    else:
        asyncio.run(m.session_end())
    repeated = json.loads(asyncio.run(m.session_start()))
    asyncio.run(m.session_insight(content="still here"))

    assert repeated["session_id"] == "brain-retained"
    assert starts == 1
    assert insight_paths == ["/sessions/brain-retained/insight"]


def test_failed_close_can_retry_then_release_exact_context_mapping(monkeypatch):
    starts = []
    close_attempts = 0

    async def fake_api(method, path, **kwargs):
        nonlocal close_attempts
        if path == "/sessions/start":
            session_id = f"brain-{len(starts) + 1}"
            starts.append(session_id)
            return {"session_id": session_id}
        if path == "/sessions/brain-1/end":
            close_attempts += 1
            if close_attempts == 1:
                return {"error": "transient close failure"}
            return {"status": "closed", "session_id": "brain-1"}
        raise AssertionError(f"unexpected API path: {path}")

    monkeypatch.setattr(m, "_api", fake_api)
    client_session = _ClientSession()
    _select_context(monkeypatch, client_session)

    first = json.loads(asyncio.run(m.session_start()))
    failed_close = json.loads(asyncio.run(m.session_end()))
    assert m._session_states[client_session].session_id == "brain-1"
    retained = json.loads(asyncio.run(m.session_start()))
    successful_close = json.loads(asyncio.run(m.session_end()))
    assert client_session not in m._session_states
    replacement = json.loads(asyncio.run(m.session_start()))

    assert first["session_id"] == retained["session_id"] == "brain-1"
    assert failed_close == {"error": "transient close failure"}
    assert successful_close == {"status": "closed", "session_id": "brain-1"}
    assert replacement["session_id"] == "brain-2"
    assert starts == ["brain-1", "brain-2"]
    assert close_attempts == 2


def test_taxonomy_proposal_auto_starts_exact_context_session(monkeypatch):
    calls = []

    async def fake_api(method, path, **kwargs):
        calls.append((method, path, kwargs.get("json")))
        if path == "/sessions/start":
            return {"session_id": "brain-taxonomy"}
        if path == "/taxonomy/proposals":
            return {"id": 17, "status": "pending"}
        raise AssertionError(f"unexpected API path: {path}")

    monkeypatch.setattr(m, "_api", fake_api)
    _select_context(monkeypatch, _ClientSession("codex"))

    result = json.loads(
        asyncio.run(
            m.propose_taxonomy_change(
                proposed_value="subject:project-x",
                evidence_note_ids=["note-1"],
            )
        )
    )

    assert result == {"id": 17, "status": "pending"}
    assert calls == [
        ("POST", "/sessions/start", {"source": "codex"}),
        (
            "POST",
            "/taxonomy/proposals",
            {
                "proposed_value": "subject:project-x",
                "current_value": None,
                "evidence_note_ids": ["note-1"],
                "confidence": 0.5,
                "proposer_session_id": "brain-taxonomy",
            },
        ),
    ]


def test_context_state_is_weakly_held(monkeypatch):
    async def fake_api(method, path, **kwargs):
        return {"session_id": "brain-weak"}

    monkeypatch.setattr(m, "_api", fake_api)
    client_session = _ClientSession()
    client_ref = weakref.ref(client_session)
    selected = {"context": types.SimpleNamespace(session=client_session)}
    monkeypatch.setattr(m.mcp, "get_context", lambda: selected["context"])
    asyncio.run(m.session_start())
    assert len(m._session_states) == 1

    replacement = _ClientSession()
    selected["context"] = types.SimpleNamespace(session=replacement)
    del client_session
    gc.collect()

    assert client_ref() is None
    assert len(m._session_states) == 0


def test_missing_fastmcp_context_has_no_process_global_fallback(monkeypatch):
    called = False

    async def fake_api(method, path, **kwargs):
        nonlocal called
        called = True
        return {"session_id": "must-not-exist"}

    def no_context():
        raise RuntimeError("outside request")

    monkeypatch.setattr(m, "_api", fake_api)
    monkeypatch.setattr(m.mcp, "get_context", no_context)

    with pytest.raises(RuntimeError, match="FastMCP request session"):
        asyncio.run(m.session_start())
    assert called is False
    assert not hasattr(m, "_current_session_id")


def test_continuation_tools_do_not_create_context_state(monkeypatch):
    paths = []

    async def fake_api(method, path, **kwargs):
        paths.append(path)
        return {"schema_version": "continuation.v1", "items": []}

    monkeypatch.setattr(m, "_api", fake_api)
    _select_context(monkeypatch, _ClientSession("claude-ai"))

    asyncio.run(m.continuation_status())
    asyncio.run(m.continuation_query())

    assert paths == [
        "/sessions/continuation/status",
        "/sessions/continuation/query",
    ]
    assert len(m._session_states) == 0
