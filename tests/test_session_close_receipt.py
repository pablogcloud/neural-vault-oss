"""Ownership-scoped session close receipt and CLI timeout recovery tests."""
from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain.api import sessions as sessions_api
from brain.auth_company import configure_company_vault
from brain.profiles import AgentProfile


REPO = Path(__file__).resolve().parents[1]
VAULT_PATH = REPO / "bin" / "vault"

ADMIN_TOKEN = "admin-receipt-test-token"
PORTAL_TOKEN = "portal-receipt-test-token"
STAFF_A_KEY = "cvk_staffalpha_receipt_key"
STAFF_B_KEY = "cvk_staffbeta_receipt_key"


def _load_vault(name: str = "vault_cli_close_receipt_under_test"):
    loader = importlib.machinery.SourceFileLoader(name, str(VAULT_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def _profile_a() -> AgentProfile:
    return AgentProfile(
        id="prof-a",
        slug="staff-alpha",
        display_name="Staff Alpha",
        employee_email="alpha@example.com",
        surface="cli",
        key_prefix=STAFF_A_KEY[:12],
        active=True,
    )


def _profile_b() -> AgentProfile:
    return AgentProfile(
        id="prof-b",
        slug="staff-beta",
        display_name="Staff Beta",
        employee_email="beta@example.com",
        surface="cli",
        key_prefix=STAFF_B_KEY[:12],
        active=True,
    )


def _init_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.executescript((REPO / "brain" / "schema.sql").read_text(encoding="utf-8"))
    conn.commit()
    conn.close()


def _bind_db(monkeypatch, path: Path) -> None:
    from brain.database import _invalidate_connection

    monkeypatch.setattr("brain.config.DB_PATH", path)
    monkeypatch.setattr("brain.database.DB_PATH", path)
    monkeypatch.setattr("brain.migrate.DB_PATH", path)
    _invalidate_connection()


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir(parents=True, exist_ok=True)
    db_path = vault_dir / "brain.db"
    _init_db(db_path)
    monkeypatch.setenv("VAULT_DIR", str(vault_dir))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    _bind_db(monkeypatch, db_path)
    yield db_path
    from brain.database import _invalidate_connection

    _invalidate_connection()


def _seed_session(
    db_path: Path,
    session_id: str,
    source: str,
    *,
    ended_at: str | None = None,
    summary: str | None = None,
    topics: str | None = None,
) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """INSERT INTO sessions (id, source, started_at, ended_at, summary, topics)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (session_id, source, "2026-12-28T00:00:00+00:00", ended_at, summary, topics),
    )
    conn.commit()
    conn.close()


def _company_client(monkeypatch) -> TestClient:
    monkeypatch.setenv("COMPANY_VAULT", "1")
    monkeypatch.setenv("VAULT_API_TOKEN", ADMIN_TOKEN)
    monkeypatch.setenv("COMPANY_VAULT_PORTAL_TOKEN", PORTAL_TOKEN)

    profiles = {
        STAFF_A_KEY: _profile_a(),
        STAFF_B_KEY: _profile_b(),
    }
    monkeypatch.setattr(
        "brain.profiles.resolve_profile_by_key",
        lambda raw: profiles.get(raw),
    )

    app = FastAPI()
    app.include_router(sessions_api.router)
    configure_company_vault(app)
    return TestClient(app)


def _personal_client(monkeypatch) -> TestClient:
    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    app = FastAPI()
    app.include_router(sessions_api.router)
    configure_company_vault(app)
    return TestClient(app)


def _wire_vault_to_client(
    vault,
    client: TestClient,
    *,
    timeout_on_end: bool = False,
    skip_commit_on_timeout: bool = False,
    old_server_status: int | None = None,
):
    http_log: list[tuple[str, str, int]] = []

    def fake_request(method, path, cfg, params=None, body=None, idempotent=True):
        if path.endswith("/capture-status"):
            assert method == "GET" and params == {"receipt": "close"} and body is None
            if old_server_status == 200:  # Legacy handler ignored the option.
                params = None
        if old_server_status in {404, 405} and path.endswith("/capture-status"):
            http_log.append((method, path, old_server_status))
            raise vault.VaultError(
                f"Server error ({old_server_status}): not supported",
                status_code=old_server_status,
            )
        if timeout_on_end and skip_commit_on_timeout and method == "POST" and path.endswith("/end"):
            http_log.append((method, path, 0))
            raise vault.VaultTimeout("Timed out before commit. Write status unknown.")

        headers = {"Authorization": f"Bearer {cfg['token']}"} if cfg.get("token") else {}
        resp = client.request(method, path, params=params, json=body, headers=headers)
        http_log.append((method, path, resp.status_code))
        if timeout_on_end and method == "POST" and path.endswith("/end") and resp.status_code == 200:
            raise vault.VaultTimeout("Timed out after commit. Write status unknown.")
        if resp.status_code >= 400:
            raise vault.VaultError(
                f"Server error ({resp.status_code}): {resp.text[:200]}",
                status_code=resp.status_code,
            )
        return resp.json()

    vault._request = fake_request
    return http_log


def test_staff_owner_timeout_recovers_via_end_receipt_without_duplicate_write(
    isolated_db, tmp_path, monkeypatch, capsys
):
    client = _company_client(monkeypatch)
    sid = "sess-staff-recover-01"
    _seed_session(isolated_db, sid, "staff-alpha")

    vault = _load_vault()
    vault.SESSION_STATE_DIR = str(tmp_path / "cache")
    cache_file = vault._save_session("staff-cli", sid, "staff-alpha")
    http_log = _wire_vault_to_client(vault, client, timeout_on_end=True)

    args = SimpleNamespace(
        session=None,
        provenance="staff-cli",
        summary="Wrapped up delivery checklist",
        topics="alpha, beta",
    )
    cfg = {"base_url": "http://testserver", "token": STAFF_A_KEY}

    vault.cmd_session_end(args, cfg)

    out = capsys.readouterr().out
    assert f"session {sid}: closed" in out
    assert not os.path.exists(cache_file)
    assert http_log == [
        ("POST", f"/sessions/{sid}/end", 200),
        ("GET", f"/sessions/{sid}/capture-status", 200),
    ]
    # Confirm raw session read is still denied for the staff key.
    raw = client.get(
        f"/sessions/{sid}",
        headers={"Authorization": f"Bearer {STAFF_A_KEY}"},
    )
    assert raw.status_code == 401
    # Confirm capture-status.v1 contract is preserved.
    cap = client.get(
        f"/sessions/{sid}/capture-status",
        headers={"Authorization": f"Bearer {STAFF_A_KEY}"},
    )
    assert cap.status_code == 200
    assert cap.json() == {
        "schema_version": "capture-status.v1",
        "session_id": sid,
        "lifecycle_status": "closed",
        "insight_count": 0,
        "artifact_count": 0,
        "capture_count": 0,
        "capture_ready": False,
    }


def _fingerprint(sid, summary, topics):
    data = json.dumps([sid, summary, topics], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def test_receipt_validation_does_not_echo_submitted_content(isolated_db, monkeypatch):
    client = _company_client(monkeypatch)
    _seed_session(isolated_db, "validation", "staff-alpha", ended_at="2026-12-28T01:00:00Z")
    headers = {"Authorization": f"Bearer {STAFF_A_KEY}"}
    for marker in ("summary-marker", "topic-marker", "[]", ""):
        r = client.get("/sessions/validation/capture-status", params={"receipt": marker}, headers=headers)
        assert r.status_code == 422 and r.json() == {"detail": "Invalid receipt type."}
    for payload in ({"summary": {"bad": "summary-marker"}}, {"topics": "topic-marker"},
                    [{"summary": "summary-marker"}], {}, None):
        r = client.post("/sessions/validation/end-receipt", json=payload, headers=headers)
        assert r.status_code in (401, 404, 405)
        assert "summary-marker" not in r.text and "topic-marker" not in r.text


def test_receipt_rejects_malformed_json_without_echo(isolated_db, monkeypatch):
    client = _company_client(monkeypatch)
    response = client.post(
        "/sessions/validation/end-receipt",
        content=b'{"summary": "summary-marker", "topics": [',
        headers={"Authorization": f"Bearer {STAFF_A_KEY}", "Content-Type": "application/json"},
    )
    assert response.status_code in (401, 404, 405)
    assert "summary-marker" not in response.text


def test_middleware_and_handler_enforce_ownership_and_content_free_receipt(
    isolated_db, monkeypatch
):
    client = _company_client(monkeypatch)
    sid = "sess-owned-by-alpha"
    summary, topics = "Confidential close summary", ["first", "second"]
    _seed_session(isolated_db, sid, "staff-alpha", ended_at="2026-12-28T01:00:00Z",
                  summary=summary, topics=json.dumps(topics))
    path = f"/sessions/{sid}/capture-status"
    for url, headers in (
        (path, {"Authorization": f"Bearer {STAFF_A_KEY}"}),
        (f"/p/{STAFF_A_KEY}" + path, {}),
        (path, {"Authorization": f"Bearer {ADMIN_TOKEN}"}),
    ):
        response = client.get(url, params={"receipt": "close"}, headers=headers)
        assert response.status_code == 200
        assert response.json() == {
            "schema_version": "end-receipt.v1", "session_id": sid,
            "lifecycle_status": "closed", "digest": _fingerprint(sid, summary, topics),
        }
        assert "no-store" in response.headers["cache-control"]
        assert "Confidential" not in response.text and "first" not in response.text
    for token, status in ((STAFF_B_KEY, 403), ("", 401), (PORTAL_TOKEN, 401)):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        response = client.get(path, params={"receipt": "close"}, headers=headers)
        assert response.status_code == status
        assert "Confidential" not in response.text and "digest" not in response.text
    for url in (f"/sessions/{sid}", f"/sessions/{sid}/end-receipt", path + "/extra"):
        assert client.get(url, headers={"Authorization": f"Bearer {STAFF_A_KEY}"}).status_code == 401


def test_end_receipt_exact_comparisons_and_read_only_guarantee(isolated_db, monkeypatch):
    client = _company_client(monkeypatch)
    headers = {"Authorization": f"Bearer {STAFF_A_KEY}"}
    vault = _load_vault()
    _wire_vault_to_client(vault, client)
    closed = "2026-12-28T01:00:00Z"
    for sid, ended, summary, raw_topics in [
        ("exact", closed, "Exact café", '["red", "blue", "red"]'),
        ("open", None, "Exact café", '["red", "blue", "red"]'),
        ("empty", closed, None, "[]"),
        ("bad", closed, "ok", "{"),
        ("bad-type", closed, None, '["x", false]'),
    ]:
        _seed_session(isolated_db, sid, "staff-alpha", ended_at=ended, summary=summary, topics=raw_topics)

    def match(sid, summary, topics):
        return vault._confirm_session_end_after_timeout({"token": STAFF_A_KEY}, sid, summary, topics)

    topics = ["red", "blue", "red"]
    assert match("exact", "Exact café", topics)
    assert not match("exact", "Exact café ", topics)
    assert not match("exact", "Exact café", ["blue", "red", "red"])
    assert not match("exact", "Exact café", topics[:2])
    assert not match("open", "Exact café", topics)
    assert match("empty", None, []) and not match("empty", "", [])
    for sid in ("bad", "bad-type", "open"):
        response = client.get(f"/sessions/{sid}/capture-status?receipt=close", headers=headers)
        assert response.status_code == 200 and response.json()["digest"] is None
    assert client.get("/sessions/missing/capture-status?receipt=close", headers=headers).status_code == 404
    with sqlite3.connect(isolated_db) as conn:
        assert conn.execute("SELECT ended_at FROM sessions WHERE id='open'").fetchone()[0] is None
        assert conn.execute("SELECT count(*) FROM notes").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM session_artifacts").fetchone()[0] == 0
    conn.close()


def test_cli_refuses_open_mismatched_wrong_owner_and_preserves_cache(
    isolated_db, tmp_path, monkeypatch
):
    client = _company_client(monkeypatch)
    vault = _load_vault()
    vault.SESSION_STATE_DIR = str(tmp_path / "cache")

    # Case 1: timeout before commit (session still open) -> fails closed, cache kept.
    _seed_session(isolated_db, "sess-still-open", "staff-alpha")
    cache_open = vault._save_session("prov-open", "sess-still-open", "staff-alpha")
    http_log = _wire_vault_to_client(
        vault, client, timeout_on_end=True, skip_commit_on_timeout=True
    )
    with pytest.raises(vault.VaultTimeout):
        vault.cmd_session_end(
            SimpleNamespace(session=None, provenance="prov-open", summary="s", topics="a"),
            {"base_url": "http://testserver", "token": STAFF_A_KEY},
        )
    assert os.path.exists(cache_open)
    assert len([x for x in http_log if x[1].endswith("/end")]) == 1

    # Case 2: closed by another payload (mismatch) -> fails closed, cache kept.
    _seed_session(
        isolated_db,
        "sess-other-close",
        "staff-alpha",
        ended_at="2026-12-28T01:00:00+00:00",
        summary="Other client summary",
        topics=json.dumps(["x", "y"]),
    )
    cache_mismatch = vault._save_session("prov-mis", "sess-other-close", "staff-alpha")
    _wire_vault_to_client(
        vault, client, timeout_on_end=True, skip_commit_on_timeout=True
    )
    with pytest.raises(vault.VaultTimeout):
        vault.cmd_session_end(
            SimpleNamespace(session=None, provenance="prov-mis", summary="My summary", topics="x,y"),
            {"base_url": "http://testserver", "token": STAFF_A_KEY},
        )
    assert os.path.exists(cache_mismatch)

    # Case 3: wrong owner (403 on the receipt query) -> fails closed, cache kept.
    _seed_session(
        isolated_db,
        "sess-beta-owned",
        "staff-beta",
        ended_at="2026-12-28T01:00:00+00:00",
        summary="My summary",
        topics=json.dumps(["x"]),
    )
    cache_wrong_owner = vault._save_session("prov-owner", "sess-beta-owned", "staff-alpha")
    http_log = _wire_vault_to_client(
        vault, client, timeout_on_end=True, skip_commit_on_timeout=True
    )
    with pytest.raises(vault.VaultTimeout):
        vault.cmd_session_end(
            SimpleNamespace(session=None, provenance="prov-owner", summary="My summary", topics="x"),
            {"base_url": "http://testserver", "token": STAFF_A_KEY},
        )
    assert os.path.exists(cache_wrong_owner)
    assert http_log[-1] == ("GET", "/sessions/sess-beta-owned/capture-status", 403)
    assert len(http_log) == 2


@pytest.mark.parametrize(
    "bad_receipt",
    [
        None,
        [],
        "closed",
        {"schema_version": "end-receipt.v1", "session_id": "sess-1", "lifecycle_status": "closed"},
        {
            "schema_version": "end-receipt.v1",
            "session_id": "sess-1",
            "lifecycle_status": "closed",
            "digest": _fingerprint("sess-1", "s", ["t"]),
            "summary": "leaked",
        },
        {
            "schema_version": "capture-status.v1",
            "session_id": "sess-1",
            "lifecycle_status": "closed",
            "digest": _fingerprint("sess-1", "s", ["t"]),
        },
        {
            "schema_version": "end-receipt.v1",
            "session_id": "sess-stale",
            "lifecycle_status": "closed",
            "digest": _fingerprint("sess-1", "s", ["t"]),
        },
        {
            "schema_version": "end-receipt.v1",
            "session_id": "sess-1",
            "lifecycle_status": "open",
            "digest": _fingerprint("sess-1", "s", ["t"]),
        },
        {
            "schema_version": "end-receipt.v1",
            "session_id": "sess-1",
            "lifecycle_status": "closed",
            "digest": 1,
        },
        {
            "schema_version": "end-receipt.v1",
            "session_id": "sess-1",
            "lifecycle_status": "closed",
            "digest": "true",
        },
        {
            "schema_version": "end-receipt.v1",
            "session_id": "sess-1",
            "lifecycle_status": "closed",
            "digest": False,
        },
    ],
)
def test_cli_rejects_malformed_partial_or_stale_receipts(tmp_path, bad_receipt):
    vault = _load_vault()
    vault.SESSION_STATE_DIR = str(tmp_path / "cache")
    cache_file = vault._save_session("prov-bad", "sess-1", "staff-alpha")
    calls = []

    def fake_request(method, path, cfg, params=None, body=None, idempotent=True):
        calls.append((method, path))
        if path.endswith("/end"):
            raise vault.VaultTimeout("ambiguous timeout")
        if path.endswith("/capture-status"):
            return bad_receipt
        raise AssertionError(f"unexpected fallback call: {method} {path}")

    vault._request = fake_request
    with pytest.raises(vault.VaultTimeout):
        vault.cmd_session_end(
            SimpleNamespace(session=None, provenance="prov-bad", summary="s", topics="a"),
            {"base_url": "http://testserver", "token": STAFF_A_KEY},
        )
    assert os.path.exists(cache_file)
    assert calls == [("POST", "/sessions/sess-1/end"), ("GET", "/sessions/sess-1/capture-status")]


def test_cli_rejects_unavailable_receipt_endpoint_without_fallback(tmp_path):
    vault = _load_vault()
    vault.SESSION_STATE_DIR = str(tmp_path / "cache")
    cache_file = vault._save_session("prov-503", "sess-503", "staff-alpha")
    calls = []

    def fake_request(method, path, cfg, params=None, body=None, idempotent=True):
        calls.append((method, path))
        if path.endswith("/end"):
            raise vault.VaultTimeout("ambiguous timeout")
        if path.endswith("/capture-status"):
            raise vault.VaultError("Server error (503): unavailable", status_code=503)
        raise AssertionError(f"unexpected fallback call: {method} {path}")

    vault._request = fake_request
    with pytest.raises(vault.VaultTimeout):
        vault.cmd_session_end(
            SimpleNamespace(session=None, provenance="prov-503", summary="s", topics="a"),
            {"base_url": "http://testserver", "token": STAFF_A_KEY},
        )
    assert os.path.exists(cache_file)
    assert calls == [("POST", "/sessions/sess-503/end"), ("GET", "/sessions/sess-503/capture-status")]


def test_supplied_and_special_session_id_safety_preserves_unrelated_cache(
    isolated_db, tmp_path, monkeypatch, capsys
):
    client = _company_client(monkeypatch)
    cached_sid = "sess-cached-keep"
    explicit_sid = "sess-explicit-close"
    _seed_session(isolated_db, cached_sid, "staff-alpha")
    _seed_session(isolated_db, explicit_sid, "staff-alpha")

    vault = _load_vault()
    vault.SESSION_STATE_DIR = str(tmp_path / "cache")
    cache_file = vault._save_session("prov-sep", cached_sid, "staff-alpha")
    _wire_vault_to_client(vault, client, timeout_on_end=True)

    vault.cmd_session_end(
        SimpleNamespace(
            session=explicit_sid,
            provenance="prov-sep",
            summary="Explicit close",
            topics="one,two",
        ),
        {"base_url": "http://testserver", "token": STAFF_A_KEY},
    )
    assert f"session {explicit_sid}: closed" in capsys.readouterr().out
    assert os.path.exists(cache_file)
    assert vault._read_state(cache_file).get("session_id") == cached_sid

    # Special characters in supplied session ID are quoted as one path segment.
    seen_paths = []

    def fake_request(method, path, cfg, params=None, body=None, idempotent=True):
        seen_paths.append((method, path))
        if path.endswith("/end"):
            raise vault.VaultTimeout("ambiguous timeout")
        return {
            "schema_version": "end-receipt.v1",
            "session_id": "id/with?query#frag",
            "lifecycle_status": "closed",
            "digest": _fingerprint("id/with?query#frag", "Safe quote", ["t1"]),
        }

    vault._request = fake_request
    vault.cmd_session_end(
        SimpleNamespace(
            session="id/with?query#frag",
            provenance="prov-sep",
            summary="Safe quote",
            topics="t1",
        ),
        {"base_url": "http://testserver", "token": STAFF_A_KEY},
    )
    assert seen_paths == [
        ("POST", "/sessions/id%2Fwith%3Fquery%23frag/end"),
        ("GET", "/sessions/id%2Fwith%3Fquery%23frag/capture-status"),
    ]
    assert os.path.exists(cache_file)


@pytest.mark.parametrize("old_status", [200, 404, 405])
def test_old_server_and_admin_personal_compatibility(
    isolated_db, tmp_path, monkeypatch, capsys, old_status
):
    vault = _load_vault()
    vault.SESSION_STATE_DIR = str(tmp_path / "cache")

    # 1. Personal mode on new server recovers via a close receipt.
    p_client = _personal_client(monkeypatch)
    _seed_session(isolated_db, "sess-pers-new", "codex-workstation")
    p_cache = vault._save_session("pers-new", "sess-pers-new", "codex-workstation")
    p_log = _wire_vault_to_client(vault, p_client, timeout_on_end=True)
    vault.cmd_session_end(
        SimpleNamespace(session=None, provenance="pers-new", summary="Personal done", topics="p1,p2"),
        {"base_url": "http://testserver", "token": ""},
    )
    assert not os.path.exists(p_cache)
    assert p_log == [
        ("POST", "/sessions/sess-pers-new/end", 200),
        ("GET", "/sessions/sess-pers-new/capture-status", 200),
    ]

    # 2. Personal mode on old server (status-only response or unsupported status route) falls back to GET /sessions/{id}.
    _seed_session(isolated_db, "sess-pers-old", "codex-workstation")
    p_old_cache = vault._save_session("pers-old", "sess-pers-old", "codex-workstation")
    p_old_log = _wire_vault_to_client(
        vault, p_client, timeout_on_end=True, old_server_status=old_status
    )
    vault.cmd_session_end(
        SimpleNamespace(session=None, provenance="pers-old", summary="Legacy personal", topics="l1,l2"),
        {"base_url": "http://testserver", "token": ""},
    )
    assert not os.path.exists(p_old_cache)
    assert p_old_log == [
        ("POST", "/sessions/sess-pers-old/end", 200),
        ("GET", "/sessions/sess-pers-old/capture-status", old_status),
        ("GET", "/sessions/sess-pers-old", 200),
    ]

    # 3. Admin in company mode on old server falls back to GET /sessions/{id}.
    c_client = _company_client(monkeypatch)
    _seed_session(isolated_db, "sess-admin-old", "admin")
    a_cache = vault._save_session("admin-old", "sess-admin-old", "admin")
    a_log = _wire_vault_to_client(
        vault, c_client, timeout_on_end=True, old_server_status=old_status
    )
    vault.cmd_session_end(
        SimpleNamespace(session=None, provenance="admin-old", summary="Admin close", topics="a1"),
        {"base_url": "http://testserver", "token": ADMIN_TOKEN},
    )
    assert not os.path.exists(a_cache)
    assert a_log == [
        ("POST", "/sessions/sess-admin-old/end", 200),
        ("GET", "/sessions/sess-admin-old/capture-status", old_status),
        ("GET", "/sessions/sess-admin-old", 200),
    ]

    # 4. Staff profile on old server (404/405 then 401 on GET) fails closed, cache preserved.
    _seed_session(isolated_db, "sess-staff-old", "staff-alpha")
    s_cache = vault._save_session("staff-old", "sess-staff-old", "staff-alpha")
    s_log = _wire_vault_to_client(
        vault, c_client, timeout_on_end=True, old_server_status=old_status
    )
    with pytest.raises(vault.VaultTimeout):
        vault.cmd_session_end(
            SimpleNamespace(session=None, provenance="staff-old", summary="Staff old", topics="s1"),
            {"base_url": "http://testserver", "token": STAFF_A_KEY},
        )
    assert os.path.exists(s_cache)
    assert s_log == [
        ("POST", "/sessions/sess-staff-old/end", 200),
        ("GET", "/sessions/sess-staff-old/capture-status", old_status),
        ("GET", "/sessions/sess-staff-old", 401),
    ]
    capsys.readouterr()
