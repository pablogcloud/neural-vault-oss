"""Repair gates for COMPANY_VAULT mode.

Protocol tests use the installed mcp SDK. They do not stub FastMCP.
"""
from __future__ import annotations

import asyncio
import importlib.metadata
import importlib.util
import json
import logging
import sqlite3
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

ROOT = Path(__file__).resolve().parents[1]
ADMIN = "admin-test-token"
PROFILE = "cvk_profilekeyvalue"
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
_ACCEPT = "application/json, text/event-stream"


def _profile():
    from brain.profiles import AgentProfile

    return AgentProfile(
        id="p1",
        slug="member-a-chatgpt",
        display_name="Member A",
        employee_email="member-a@example.com",
        surface="chatgpt",
        key_prefix=PROFILE[:12],
        active=True,
    )


def _resolve_profile(raw):
    if raw == PROFILE:
        return _profile()
    return None


def _company(monkeypatch):
    monkeypatch.setenv("COMPANY_VAULT", "1")
    monkeypatch.setenv("VAULT_API_TOKEN", ADMIN)
    monkeypatch.setattr("brain.profiles.resolve_profile_by_key", _resolve_profile)


def _request(method: str, path: str, role: str = "profile") -> Request:
    from brain.auth_company import AuthContext

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": b"",
        "headers": [],
        "client": ("127.0.0.1", 9),
        "server": ("test", 80),
    }
    request = Request(scope)
    profile = _profile() if role == "profile" else None
    request.state.auth = AuthContext(role=role, profile=profile)
    return request


def _init_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.executescript((ROOT / "brain" / "schema.sql").read_text(encoding="utf-8"))
    cols = {row[1] for row in conn.execute("PRAGMA table_info(patterns)")}
    if "origin" not in cols:
        conn.execute("ALTER TABLE patterns ADD COLUMN origin TEXT DEFAULT 'unknown'")
    if "status" not in cols:
        conn.execute("ALTER TABLE patterns ADD COLUMN status TEXT DEFAULT 'active'")
    conn.commit()
    conn.close()


def _bind_db(monkeypatch, path: Path) -> None:
    from brain.database import _invalidate_connection

    monkeypatch.setattr("brain.config.DB_PATH", path)
    monkeypatch.setattr("brain.database.DB_PATH", path)
    monkeypatch.setattr("brain.migrate.DB_PATH", path)
    _invalidate_connection()


@pytest.fixture
def vault_db(tmp_path, monkeypatch):
    path = tmp_path / "brain.db"
    _init_db(path)
    _bind_db(monkeypatch, path)
    yield path
    from brain.database import _invalidate_connection

    _invalidate_connection()


def _counts(path: Path) -> tuple[int, int]:
    conn = sqlite3.connect(path)
    notes = conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
    patterns = conn.execute("SELECT COUNT(*) FROM patterns").fetchone()[0]
    conn.close()
    return notes, patterns


def _insert_note(path: Path, note_id: str, title: str, body: str, tags: list, strength: float = 6.0):
    now = "2026-11-01T00:00:00+00:00"
    conn = sqlite3.connect(path)
    conn.execute(
        """INSERT INTO notes
             (id, title, category, body, tags, strength, created_at, updated_at)
           VALUES (?, ?, 'general', ?, ?, ?, ?, ?)""",
        (note_id, title, body, json.dumps(tags), strength, now, now),
    )
    conn.execute(
        "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
        (note_id, title, body, json.dumps(tags)),
    )
    conn.commit()
    conn.close()


def _insert_link(path: Path, source: str, target: str):
    conn = sqlite3.connect(path)
    conn.execute(
        """INSERT INTO links (source_id, target_id, relation, created_at, provenance)
           VALUES (?, ?, 'related_to', '2026-11-01T00:00:00+00:00', 'manual')""",
        (source, target),
    )
    conn.commit()
    conn.close()


def _rpc(method: str, rpc_id: int, params: dict | None = None) -> dict:
    body = {"jsonrpc": "2.0", "id": rpc_id, "method": method}
    if params is not None:
        body["params"] = params
    return body


def _headers(token: str | None = None, session_id: str | None = None) -> dict:
    headers = {"Accept": _ACCEPT, "Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if session_id is not None:
        headers["mcp-session-id"] = session_id
    return headers


def _tool_names(payload: dict) -> set[str]:
    tools = payload["result"]["tools"]
    return {item["name"] for item in tools}


async def _open_session(client: httpx.AsyncClient, token: str) -> str:
    started = await client.post(
        "/",
        json=_rpc(
            "initialize",
            1,
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "repair", "version": "0"},
            },
        ),
        headers=_headers(token),
    )
    assert started.status_code == 200, started.text
    session_id = started.headers.get("mcp-session-id")
    assert session_id
    noted = await client.post(
        "/",
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        headers=_headers(token, session_id),
    )
    assert noted.status_code in {200, 202}, noted.text
    return session_id


async def _protocol(monkeypatch):
    import brain.mcp_server as mcp_mod

    _company(monkeypatch)
    calls = []

    def read_query(sql, params=()):
        calls.append(sql)
        return [
            {
                "id": "n1",
                "title": "SENTINEL_TITLE",
                "category": "general",
                "body": "SENTINEL_BODY",
                "strength": 1,
                "retracted_at": None,
            }
        ]

    monkeypatch.setattr("brain.database.read_query", read_query)
    mcp_mod.mcp._session_manager = None
    app = mcp_mod.build_company_mcp_app()
    transport = httpx.ASGITransport(app=app)
    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://mcp") as client:
                denied = await client.post(
                    "/",
                    json=_rpc(
                        "tools/call",
                        2,
                        {"name": "read_note", "arguments": {"note_id": "n1"}},
                    ),
                    headers=_headers("not-a-real-token"),
                )
                assert denied.status_code == 401, denied.text
                assert "SENTINEL_TITLE" not in denied.text
                assert calls == []

                missing = await client.post(
                    "/",
                    json=_rpc(
                        "tools/call",
                        3,
                        {"name": "preview_notes", "arguments": {"note_ids": ["n1"]}},
                    ),
                    headers=_headers(),
                )
                assert missing.status_code == 401, missing.text
                assert "SENTINEL_TITLE" not in missing.text
                assert calls == []

                admin_session = await _open_session(client, ADMIN)
                read = await client.post(
                    "/",
                    json=_rpc(
                        "tools/call",
                        4,
                        {"name": "read_note", "arguments": {"note_id": "n1"}},
                    ),
                    headers=_headers(ADMIN, admin_session),
                )
                assert read.status_code == 200, read.text
                assert "SENTINEL_TITLE" in read.text
                assert calls

                calls.clear()
                swapped = await client.post(
                    "/",
                    json=_rpc(
                        "tools/call",
                        5,
                        {"name": "read_note", "arguments": {"note_id": "n1"}},
                    ),
                    headers=_headers(PROFILE, admin_session),
                )
                assert swapped.status_code == 404, swapped.text
                assert "Session not found" in swapped.text
                assert "SENTINEL_TITLE" not in swapped.text
                assert calls == []

                profile_session = await _open_session(client, PROFILE)
                listed = await client.post(
                    "/",
                    json=_rpc("tools/list", 6),
                    headers=_headers(PROFILE, profile_session),
                )
                assert listed.status_code == 200, listed.text
                names = _tool_names(listed.json())
                assert not (set(DENIED) & names)
                assert "read_note" in names

                admin_list_session = await _open_session(client, ADMIN)
                admin_listed = await client.post(
                    "/",
                    json=_rpc("tools/list", 7),
                    headers=_headers(ADMIN, admin_list_session),
                )
                assert admin_listed.status_code == 200, admin_listed.text
                admin_names = _tool_names(admin_listed.json())
                assert "update_personality" in admin_names
                assert set(DENIED) <= admin_names
    finally:
        mcp_mod.mcp._session_manager = None


def test_protocol_auth_tools_list_and_bearer_substitution(monkeypatch):
    """Findings 1, 3, 4, and the tools/list half of 19. Real SDK, no stub."""
    assert importlib.metadata.version("mcp") == "1.29.0"
    asyncio.run(asyncio.wait_for(_protocol(monkeypatch), 30))


def test_profile_middleware_returns_403_for_admin_operations(monkeypatch):
    """Finding 2. Profile key is 403 at the REST gate, before the handler."""
    _company(monkeypatch)
    from brain.auth_company import configure_company_vault

    app = FastAPI()
    configure_company_vault(app)
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {PROFILE}"}
    checks = [
        ("POST", "/personality/update", {"domain": "identity", "key": "k", "value": "v"}),
        ("GET", "/personality/", None),
        ("GET", "/personality/summary", None),
        ("POST", "/personality/decay", None),
        ("POST", "/lint/run", {}),
        ("POST", "/memory/refresh-working-memory", None),
        ("POST", "/sessions/x/judge", None),
        ("POST", "/sessions/x/extract-insights", {}),
        ("POST", "/taxonomy/proposals/1/decide", {"status": "accepted"}),
        ("POST", "/ingest/flush-batch", {}),
    ]
    for method, path, body in checks:
        if method == "GET":
            response = client.get(path, headers=headers)
        else:
            response = client.post(path, headers=headers, json=body)
        assert response.status_code == 401, path
    # Reads the profile is allowed to attempt stay off the admin list.
    assert client.get("/memory/working-memory", headers=headers).status_code != 403
    assert client.get("/memory/recall-path/day", headers=headers).status_code != 403
    assert client.post(
        "/sessions/start",
        headers=headers,
        json={"source": "member-a-chatgpt"},
    ).status_code != 403


def test_profile_request_is_403_inside_each_admin_operation(monkeypatch):
    """Finding 2. The operation itself returns 403. The middleware is not the only gate."""
    _company(monkeypatch)
    touched = []

    def spy(*_args, **_kwargs):
        touched.append("db")
        return []

    async def spy_memory():
        touched.append("memory")
        return {}

    monkeypatch.setattr("brain.api.personality.read_query", spy)
    monkeypatch.setattr("brain.api.personality.write_query", spy)
    monkeypatch.setattr("brain.api.lint.read_query", spy)
    monkeypatch.setattr("brain.api.memory.build_working_memory", spy_memory)
    monkeypatch.setattr("brain.api.sessions.read_query", spy)
    monkeypatch.setattr("brain.api.taxonomy.read_query", spy)
    monkeypatch.setattr("brain.api.taxonomy.write_query", spy)
    monkeypatch.setattr("brain.api.ingest.read_query", spy)
    monkeypatch.setattr("brain.api.ingest.write_query", spy)

    from brain.api.ingest import FlushBatchRequest, flush_ingest_batch
    from brain.api.lint import run_lint
    from brain.api.memory import refresh_working_memory
    from brain.api.personality import (
        decay_stale_facets,
        get_personality,
        personality_summary_http,
        update_personality,
    )
    from brain.api.sessions import ExtractInsightsRequest, extract_session_insights, judge_session
    from brain.api.taxonomy import TaxonomyDecision, decide_proposal
    from brain.auth_company import _current_request
    from brain.models import PersonalityUpdate

    async def _call(fn):
        request = _request("POST", "/admin-op")
        token = _current_request.set(request)
        try:
            await fn()
        finally:
            _current_request.reset(token)

    calls = [
        ("get_personality", lambda: get_personality()),
        ("personality_summary_http", lambda: personality_summary_http()),
        (
            "update_personality",
            lambda: update_personality(
                PersonalityUpdate(domain="identity", key="k", value="v")
            ),
        ),
        ("decay_stale_facets", lambda: decay_stale_facets()),
        ("run_lint", lambda: run_lint()),
        ("refresh_working_memory", lambda: refresh_working_memory()),
        ("judge_session", lambda: judge_session("x")),
        (
            "extract_session_insights",
            lambda: extract_session_insights("x", ExtractInsightsRequest()),
        ),
        (
            "decide_proposal",
            lambda: decide_proposal(1, TaxonomyDecision(status="accepted")),
        ),
        ("flush_ingest_batch", lambda: flush_ingest_batch(FlushBatchRequest())),
    ]
    for name, fn in calls:
        touched.clear()
        with pytest.raises(HTTPException) as caught:
            asyncio.run(_call(fn))
        assert caught.value.status_code == 403, name
        assert touched == [], name


def test_personality_summary_stays_available_to_internal_callers(monkeypatch):
    monkeypatch.setenv("COMPANY_VAULT", "1")
    monkeypatch.setattr("brain.api.personality.read_query", lambda *_a, **_k: [])
    from brain.api.personality import personality_summary

    assert asyncio.run(personality_summary()) == {}


def test_record_lesson_company_posts_capture_body_only(monkeypatch):
    """Findings 5 and 6. One capture call. The text is not a query parameter."""
    _company(monkeypatch)
    import brain.mcp_server as mcp_mod

    calls = []

    async def fake_api(method, path, **kwargs):
        calls.append((method, path, kwargs))
        return {"note_id": "n1", "written": True}

    monkeypatch.setattr(mcp_mod, "_api", fake_api)
    text = asyncio.run(
        mcp_mod.record_lesson(
            lesson="always run the suite before you ship",
            session_id="s-open",
            confidence=0.7,
        )
    )
    assert "n1" in text
    assert len(calls) == 1
    method, path, kwargs = calls[0]
    assert method == "POST"
    assert path == "/lessons/capture"
    assert kwargs.get("params") in (None, {})
    assert kwargs["json"]["content"] == "always run the suite before you ship"
    assert "description" not in (kwargs.get("params") or {})


def _lesson_app(monkeypatch):
    _company(monkeypatch)
    from brain.auth_company import configure_company_vault

    app = FastAPI()
    configure_company_vault(app)
    return TestClient(app, raise_server_exceptions=False)


def _session(path: Path, session_id: str, source: str, ended: str | None):
    conn = sqlite3.connect(path)
    conn.execute(
        """INSERT INTO sessions (id, source, started_at, ended_at)
           VALUES (?, ?, '2026-11-01T00:00:00+00:00', ?)""",
        (session_id, source, ended),
    )
    conn.commit()
    conn.close()


def _capture(client: TestClient, session_id: str, content: str):
    return client.post(
        "/lessons/capture",
        headers={"Authorization": f"Bearer {PROFILE}"},
        json={
            "content": content,
            "kind": "lesson",
            "session_id": session_id,
            "applies_to": "general",
            "confidence": 0.6,
        },
    )


def test_capture_closed_or_foreign_session_writes_nothing(vault_db, monkeypatch):
    """Finding 5. 409 and 403 happen before any pattern or note row."""
    _session(vault_db, "s-closed", "member-a-chatgpt", "2026-11-02T00:00:00+00:00")
    _session(vault_db, "s-other", "someone-else", None)
    client = _lesson_app(monkeypatch)
    closed = _capture(client, "s-closed", "always run the suite before you ship")
    assert closed.status_code == 409, closed.text
    foreign = _capture(client, "s-other", "always run the suite before you ship")
    assert foreign.status_code == 403, foreign.text
    assert _counts(vault_db) == (0, 0)


def test_capture_open_session_writes_pattern_and_note(vault_db, monkeypatch):
    _session(vault_db, "s-open", "member-a-chatgpt", None)
    client = _lesson_app(monkeypatch)
    response = _capture(client, "s-open", "always run the suite before you ship")
    assert response.status_code == 200, response.text
    assert _counts(vault_db) == (1, 1)
    conn = sqlite3.connect(vault_db)
    description = conn.execute("SELECT description FROM patterns").fetchone()[0]
    conn.close()
    assert description == "always run the suite before you ship"


def test_capture_rolls_back_pattern_when_note_write_fails(vault_db, monkeypatch):
    """Finding 5. A note failure leaves no pattern row."""
    _session(vault_db, "s-open", "member-a-chatgpt", None)

    def boom(**_kwargs):
        raise RuntimeError("note write failed")

    monkeypatch.setattr("brain.api.lessons._write_note", boom)
    client = _lesson_app(monkeypatch)
    response = _capture(client, "s-open", "always run the suite before you ship")
    assert response.status_code == 500
    assert _counts(vault_db) == (0, 0)


def test_httpx_log_hides_cvk_key_in_description(monkeypatch, caplog):
    """Finding 6. The formatted httpx line does not contain the key."""
    monkeypatch.setenv("COMPANY_VAULT", "1")
    from brain.log_mask import install_log_mask

    install_log_mask()
    logging.getLogger("httpx").setLevel(logging.INFO)

    def handler(_request):
        return httpx.Response(204)

    with caplog.at_level(logging.INFO, logger="httpx"):
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            client.post(
                "http://brain.local/patterns/record",
                params={"description": "cvk_supersecretkey"},
            )
    assert "cvk_supersecretkey" not in caplog.text
    assert "cvk_<redacted>" in caplog.text


def test_merge_portal_ref_tags_uses_pm_knowledge_value():
    from brain.api.ingest import merge_portal_ref_tags

    tags = merge_portal_ref_tags(
        ["subject:obra"],
        {"source_ref": "pm-knowledge:item-1", "pm_knowledge_id": "item-1"},
    )
    assert tags == [
        "subject:obra",
        "source_ref:pm-knowledge:item-1",
        "pm_knowledge_id:item-1",
    ]


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_retract_hides_note_from_every_read_path(vault_db, monkeypatch):
    """Retract by source_ref and by note id. The note leaves every read path."""
    _company(monkeypatch)
    from brain.api.ingest import merge_portal_ref_tags
    from brain.database import read_query

    portal_ref = "pm-knowledge:item-9"
    secret_tags = merge_portal_ref_tags([], {"source_ref": portal_ref, "pm_knowledge_id": "item-9"})
    _insert_note(
        vault_db,
        "secret",
        "Secret retractsentinelword",
        "body retractsentinelword",
        secret_tags,
    )
    _insert_note(vault_db, "byid", "By id title", "by id body", [])
    _insert_note(vault_db, "keeper", "Keeper title", "keeper body stays", [])
    _insert_note(vault_db, "other", "Other title", "other body stays", [])
    _insert_link(vault_db, "keeper", "secret")
    _insert_link(vault_db, "keeper", "other")
    from brain.portal_contract import backfill_portal_identity

    conn = sqlite3.connect(vault_db)
    conn.row_factory = sqlite3.Row
    backfill_portal_identity(conn)
    conn.commit()
    conn.row_factory = None
    conn.execute(
        """INSERT INTO paths
             (name, note_ids, search_query, recall_count, created_at, last_recalled)
           VALUES ('shift', ?, '', 0, '2026-11-01T00:00:00+00:00', '2026-11-01T00:00:00+00:00')""",
        (json.dumps(["keeper", "secret"]),),
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr("brain.api.search.embed", lambda _text: [0.0])
    monkeypatch.setattr("brain.api.search._vec_knn", lambda _conn, _emb, _k: [])

    from brain.api.memory import notes_by_category, recall_path, working_memory
    from brain.api.notes import get_note
    from brain.api.search import graph_neighbors, search
    from brain.mcp_server import _mcp_bearer, preview_notes, read_note
    from brain.models import SearchRequest

    before = asyncio.run(search(SearchRequest(query="retractsentinelword")))
    assert any(item.note_id == "secret" for item in before)

    from brain.auth_company import configure_company_vault

    app = FastAPI()
    configure_company_vault(app)
    client = TestClient(app)
    admin = {"Authorization": f"Bearer {ADMIN}"}
    profile = {"Authorization": f"Bearer {PROFILE}"}

    denied = client.post(
        "/admin/notes/retract",
        headers=profile,
        json={"note_ids": ["secret"], "source_refs": [], "reason": "portal veto"},
    )
    assert denied.status_code == 401

    legacy = client.post(
        "/admin/notes/retract",
        headers=admin,
        json={"note_ids": [], "source_refs": [portal_ref], "reason": "portal veto"},
    )
    assert legacy.status_code == 422, legacy.text
    legacy_id = client.post(
        "/admin/notes/retract",
        headers=admin,
        json={"note_ids": ["secret"], "source_refs": [], "reason": "portal veto"},
    )
    assert legacy_id.status_code == 422, legacy_id.text

    by_ref = client.post(
        "/admin/notes/retract",
        headers=admin,
        json={"source_ref": portal_ref, "generation": 1, "reason": "veto"},
    )
    assert by_ref.status_code == 200, by_ref.text
    assert by_ref.json()["retracted"] == 1

    again = client.post(
        "/admin/notes/retract",
        headers=admin,
        json={"source_ref": portal_ref, "generation": 1, "reason": "veto"},
    )
    assert again.status_code == 200
    reason = sqlite3.connect(vault_db).execute(
        "SELECT retract_reason FROM notes WHERE id = 'secret'"
    ).fetchone()[0]
    assert reason == "veto"

    by_id = client.post(
        "/admin/notes/retract",
        headers=admin,
        json={"note_ids": ["byid"], "source_refs": [], "reason": "drop this id"},
    )
    assert by_id.json() == {"retracted": 1, "note_ids": ["byid"]}
    repeat_id = client.post(
        "/admin/notes/retract",
        headers=admin,
        json={"note_ids": ["byid"], "source_refs": [], "reason": "drop this id"},
    )
    assert repeat_id.json() == {"retracted": 1, "note_ids": ["byid"]}

    after = asyncio.run(search(SearchRequest(query="retractsentinelword")))
    assert [item.note_id for item in after] == []

    token = _mcp_bearer.set(ADMIN)
    try:
        assert "not found" in asyncio.run(read_note("secret")).lower()
        preview = asyncio.run(preview_notes(["secret", "keeper"]))
    finally:
        _mcp_bearer.reset(token)
    assert "Secret" not in preview
    assert "Keeper title" in preview

    assert asyncio.run(graph_neighbors("secret")) == []
    neighbor_ids = {row["note_id"] for row in asyncio.run(graph_neighbors("keeper"))}
    assert "secret" not in neighbor_ids
    assert "other" in neighbor_ids

    recalled = asyncio.run(recall_path("shift"))
    assert [note["id"] for note in recalled["notes"]] == ["keeper"]

    memory = asyncio.run(working_memory())
    assert "secret" not in {hub["id"] for hub in memory["hub_nodes"]}

    listed = asyncio.run(notes_by_category("general"))
    listed_ids = {note["id"] for note in listed["notes"]}
    assert "secret" not in listed_ids
    assert "byid" not in listed_ids
    assert "keeper" in listed_ids

    with pytest.raises(HTTPException) as missing:
        asyncio.run(get_note("secret"))
    assert missing.value.status_code == 404
    assert asyncio.run(get_note("keeper"))["id"] == "keeper"

    # /viewer has no data route. It reads this export and GET /notes/{id}.
    canonical = _load_script("regen_graph_canonical.py")
    graph = canonical.build_graph(read_query)
    exported = {node["id"] for node in graph["nodes"]}
    assert "secret" not in exported
    assert "byid" not in exported
    assert "keeper" in exported
    legacy = _load_script("regen_graph.py")
    raw = sqlite3.connect(vault_db)
    legacy_ids = {row[0] for row in legacy.note_rows(raw.cursor())}
    raw.close()
    assert "secret" not in legacy_ids
    assert "keeper" in legacy_ids

    chunks = sqlite3.connect(vault_db).execute(
        "SELECT COUNT(*) FROM chunks WHERE note_id IN ('secret', 'byid')"
    ).fetchone()[0]
    assert chunks == 0
