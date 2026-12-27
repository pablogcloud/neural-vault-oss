"""Company session gate: 409, 403, and provenance stamping."""
from __future__ import annotations

import asyncio
import json

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from brain.api.sessions import InsightRequest, require_open_session, session_insight
from brain.auth_company import AuthContext, _current_request
from brain.profiles import AgentProfile


def _profile() -> AgentProfile:
    return AgentProfile(
        id="p1",
        slug="member-a-chatgpt",
        display_name="Member A",
        employee_email="member-a@example.com",
        surface="chatgpt",
        key_prefix="cvk_test",
        active=True,
    )


def _request(auth: AuthContext) -> Request:
    request = Request({"type": "http", "method": "POST", "path": "/sessions/s/insight", "headers": []})
    request.state.auth = auth
    return request


def test_missing_unknown_and_closed_are_409():
    request = _request(AuthContext(role="profile", profile=_profile()))

    with pytest.raises(HTTPException) as missing:
        require_open_session(request, "")
    assert missing.value.status_code == 409

    def no_row(sql, params=()):
        return []

    # Patched below per case. Unknown first.
    import brain.api.sessions as sessions

    original = sessions.read_query
    sessions.read_query = no_row
    try:
        with pytest.raises(HTTPException) as unknown:
            require_open_session(request, "missing")
        assert unknown.value.status_code == 409
        assert unknown.value.detail == "session not found"

        def closed(sql, params=()):
            return [{"id": "s1", "source": "member-a-chatgpt", "ended_at": "2026-01-01T00:00:00+00:00"}]

        sessions.read_query = closed
        with pytest.raises(HTTPException) as ended:
            require_open_session(request, "s1")
        assert ended.value.status_code == 409
        assert ended.value.detail == "session closed"
    finally:
        sessions.read_query = original


def test_other_profile_is_403(monkeypatch):
    monkeypatch.setenv("COMPANY_VAULT", "1")

    def row(sql, params=()):
        return [{"id": "s1", "source": "member-b-chatgpt", "ended_at": None}]

    monkeypatch.setattr("brain.api.sessions.read_query", row)
    request = _request(AuthContext(role="profile", profile=_profile()))
    with pytest.raises(HTTPException) as mismatch:
        require_open_session(request, "s1")
    assert mismatch.value.status_code == 403


def test_matching_profile_passes(monkeypatch):
    monkeypatch.setenv("COMPANY_VAULT", "1")

    def row(sql, params=()):
        return [{"id": "s1", "source": "member-a-chatgpt", "ended_at": None}]

    monkeypatch.setattr("brain.api.sessions.read_query", row)
    request = _request(AuthContext(role="profile", profile=_profile()))
    sess = require_open_session(request, "s1")
    assert sess["source"] == "member-a-chatgpt"


def test_insight_stamps_provenance_and_session(monkeypatch, tmp_path):
    from brain import database as db
    from tests.test_company_vault_repair import _bind_db, _init_db

    monkeypatch.setenv("COMPANY_VAULT", "1")
    path = tmp_path / "session.db"
    _init_db(path)
    _bind_db(monkeypatch, path)
    db.write_query("INSERT INTO sessions(id, source, started_at) VALUES (?,?,?)",
                   ("s1", "member-a-chatgpt", "2026-01-01T00:00:00Z"))

    request = _request(AuthContext(role="profile", profile=_profile()))
    token = _current_request.set(request)
    try:
        result = asyncio.run(
            session_insight("s1", InsightRequest(content="A company lesson note", tags=["ops"]))
        )
        records = db.read_query("SELECT tags, provenance FROM notes")
        queued = db.read_query("SELECT priority FROM ingest_queue")
    finally:
        _current_request.reset(token)
        db._invalidate_connection()

    assert result["status"] == "queued_priority"
    assert result["note"]["provenance"] == "member-a-chatgpt"
    assert queued == [{"priority": 1}]
    assert len(records) == 1
    tags = json.loads(records[0]["tags"])
    assert "provenance:member-a-chatgpt" in tags
    assert "session:s1" in tags
    assert records[0]["provenance"] == "member-a-chatgpt"


def test_personal_insight_does_not_require_a_session(monkeypatch):
    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    monkeypatch.setattr("brain.api.sessions.read_query", lambda *args, **kwargs: [])
    monkeypatch.setattr("brain.api.sessions.write_query", lambda *args, **kwargs: 7)
    result = asyncio.run(
        session_insight("no-such-session", InsightRequest(content="personal note", tags=[]))
    )
    assert result["status"] == "queued_priority"
    assert "note" not in result
