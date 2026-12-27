"""Company auth: profile keys, admin token, path key, log mask."""
from __future__ import annotations

import logging

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from brain.auth_company import configure_company_vault, secrets_equal
from brain.profiles import hash_api_key, resolve_profile_by_key


ADMIN = "admin-test-token"
GOOD = "cvk_goodkey"


def _profile_row(raw: str) -> dict:
    return {
        "id": "p1",
        "slug": "member-a-chatgpt",
        "display_name": "Member A",
        "employee_email": "member-a@example.com",
        "surface": "chatgpt",
        "key_prefix": raw[:12],
        "active": 1,
        "api_key_hash": hash_api_key(raw),
    }


def _patch_profiles(monkeypatch, rows_for_good: bool):
    def read_query(sql, params=()):
        assert "active = 1" in sql
        if rows_for_good and params and params[0] == hash_api_key(GOOD):
            return [_profile_row(GOOD)]
        return []

    monkeypatch.setattr("brain.profiles.read_query", read_query)


def _company_app(monkeypatch):
    monkeypatch.setenv("COMPANY_VAULT", "1")
    monkeypatch.setenv("VAULT_API_TOKEN", ADMIN)
    _patch_profiles(monkeypatch, True)
    app = FastAPI()

    @app.get("/who")
    def who(request: Request):
        auth = request.state.auth
        slug = auth.profile.slug if auth.profile is not None else None
        return {"role": auth.role, "slug": slug}

    @app.get("/sessions/continuation/status")
    def continuation_status(request: Request):
        auth = request.state.auth
        slug = auth.profile.slug if auth.profile is not None else None
        return {"role": auth.role, "slug": slug}

    configure_company_vault(app)
    monkeypatch.setattr("brain.api.profiles.list_profiles", lambda include_inactive=True: [])
    return app


def test_secrets_equal_uses_compare_digest():
    assert secrets_equal("same", "same") is True
    assert secrets_equal("same", "other") is False
    assert secrets_equal("a", "aa") is False


def test_valid_profile_key_ok(monkeypatch):
    client = TestClient(_company_app(monkeypatch))
    response = client.get(
        "/sessions/continuation/status",
        headers={"Authorization": f"Bearer {GOOD}"},
    )
    assert response.status_code == 200
    assert response.json()["role"] == "profile"
    assert response.json()["slug"] == "member-a-chatgpt"


def test_unknown_and_revoked_are_401(monkeypatch):
    monkeypatch.setenv("COMPANY_VAULT", "1")
    monkeypatch.setenv("VAULT_API_TOKEN", ADMIN)
    _patch_profiles(monkeypatch, False)
    assert resolve_profile_by_key("cvk_unknown") is None
    assert resolve_profile_by_key("cvk_revoked") is None
    client = TestClient(_company_app(monkeypatch))
    # Second app rebuilds the patch to allow GOOD. Probe unknown on a fresh client
    # whose lookup returns no row (revoked and unknown are the same SQL miss).
    monkeypatch.setenv("COMPANY_VAULT", "1")
    denied = FastAPI()

    @denied.get("/who")
    def who(request: Request):
        return {"ok": True}

    _patch_profiles(monkeypatch, False)
    configure_company_vault(denied)
    client = TestClient(denied)
    assert client.get("/who", headers={"Authorization": "Bearer cvk_unknown"}).status_code == 401
    assert client.get("/who", headers={"Authorization": "Bearer cvk_revoked"}).status_code == 401


def test_admin_ok_and_profile_cannot_issue_or_ingest(monkeypatch):
    client = TestClient(_company_app(monkeypatch))
    admin = client.get("/profiles/", headers={"Authorization": f"Bearer {ADMIN}"})
    assert admin.status_code == 200
    assert admin.json() == []
    issued = client.post(
        "/profiles/issue",
        headers={"Authorization": f"Bearer {GOOD}"},
        json={"slug": "x", "display_name": "X", "surface": "chatgpt"},
    )
    assert issued.status_code == 401
    ingest = client.post(
        "/ingest/queue",
        headers={"Authorization": f"Bearer {GOOD}"},
        params={"content": "nope"},
    )
    assert ingest.status_code == 401
    workers = client.get("/workers/status", headers={"Authorization": f"Bearer {GOOD}"})
    assert workers.status_code == 401


def test_path_key_sets_bearer(monkeypatch):
    client = TestClient(_company_app(monkeypatch))
    response = client.get(f"/p/{GOOD}/sessions/continuation/status")
    assert response.status_code == 200
    assert response.json()["slug"] == "member-a-chatgpt"


def test_personal_mode_has_no_profile_routes(monkeypatch):
    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    app = FastAPI()
    configure_company_vault(app)
    client = TestClient(app)
    assert client.get("/profiles/").status_code == 404


def test_log_mask_hides_path_key(monkeypatch, caplog):
    monkeypatch.setenv("COMPANY_VAULT", "1")
    from brain.log_mask import install_log_mask

    install_log_mask()
    logger = logging.getLogger("sessions")
    logger.setLevel(logging.INFO)
    with caplog.at_level(logging.INFO, logger="sessions"):
        logger.info("path %s token %s", "/p/cvk_supersecret/search", "Bearer cvk_supersecret")
        logger.info("bare %s", "cvk_supersecret")
    text = caplog.text
    assert "cvk_supersecret" not in text
    assert "/p/<redacted>" in text
    assert "cvk_<redacted>" in text
    assert "Bearer <redacted>" in text
