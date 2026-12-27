"""vault continuation status|query parsing — no secrets, no network."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
VAULT_PATH = REPO / "bin" / "vault"


def _load_vault():
    # bin/vault has no .py suffix; SourceFileLoader is required.
    loader = importlib.machinery.SourceFileLoader(
        "vault_cli_under_test", str(VAULT_PATH)
    )
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


@pytest.fixture
def vault():
    return _load_vault()


def test_parser_has_continuation_status_and_query(vault):
    assert hasattr(vault, "cmd_continuation_status")
    assert hasattr(vault, "cmd_continuation_query")


def test_continuation_status_uses_resolved_source(vault, monkeypatch, capsys):
    seen = {}

    def fake_get(cfg, path, params=None):
        seen["cfg"] = cfg
        seen["path"] = path
        seen["params"] = params
        return {
            "schema_version": "continuation.v1",
            "health": "empty",
            "counts": {"closed": 0, "gaps": 0},
            "latest_closed_at": None,
            "warnings": [],
        }

    monkeypatch.setattr(vault, "api_get", fake_get)
    monkeypatch.setenv("VAULT_PROVENANCE", "grok")
    monkeypatch.setenv("VAULT_MACHINE", "laptop")
    args = SimpleNamespace(source=None, provenance=None)
    cfg = {"base_url": "http://example.invalid", "token": "test-token", "machine": "laptop"}
    vault.cmd_continuation_status(args, cfg)
    out = json.loads(capsys.readouterr().out)
    assert out["schema_version"] == "continuation.v1"
    assert "counts" in out
    assert out["counts"]["closed"] == 0
    assert "closed_session_count" not in out
    assert seen["path"] == "/sessions/continuation/status"
    assert seen["params"]["caller_source"] == "grok-laptop"
    # Must not have attempted load_config / real secrets.
    assert cfg["token"] == "test-token"


def test_continuation_query_posts_limit_and_source(vault, monkeypatch, capsys):
    seen = {}

    def fake_post(cfg, path, body=None, idempotent=True):
        seen["path"] = path
        seen["body"] = body
        seen["idempotent"] = idempotent
        return {
            "schema_version": "continuation.v1",
            "health": "ready",
            "items": [],
            "warnings": [],
        }

    monkeypatch.setattr(vault, "api_post", fake_post)
    args = SimpleNamespace(source="codex-laptop", provenance=None, limit=3)
    cfg = {"base_url": "http://example.invalid", "token": "test-token", "machine": None}
    vault.cmd_continuation_query(args, cfg)
    out = json.loads(capsys.readouterr().out)
    assert out["health"] == "ready"
    assert "items" in out
    assert "sessions" not in out
    assert seen["path"] == "/sessions/continuation/query"
    assert seen["idempotent"] is True
    assert seen["body"] == {
        "schema_version": "continuation.v1",
        "caller_source": "codex-laptop",
        "limit": 3,
    }


def test_continuation_query_rejects_limit_out_of_bounds(vault):
    args = SimpleNamespace(source="x", provenance=None, limit=9)
    cfg = {"base_url": "http://example.invalid", "token": "t", "machine": None}
    with pytest.raises(vault.VaultError):
        vault.cmd_continuation_query(args, cfg)
    args.limit = 0
    with pytest.raises(vault.VaultError):
        vault.cmd_continuation_query(args, cfg)


def test_main_continuation_argv_no_network(vault, monkeypatch, capsys):
    """End-to-end argv parsing without touching secrets or the network."""
    calls = []

    def fake_load():
        return {"base_url": "http://example.invalid", "token": "test-token", "machine": "laptop"}

    def fake_get(cfg, path, params=None):
        calls.append(("GET", path, params))
        return {
            "schema_version": "continuation.v1",
            "health": "ready",
            "counts": {"closed": 1, "gaps": 0},
            "latest_closed_at": "2026-08-28T00:00:00+00:00",
            "warnings": [],
        }

    def fake_post(cfg, path, body=None, idempotent=True):
        calls.append(("POST", path, body))
        return {
            "schema_version": "continuation.v1",
            "health": "ready",
            "items": [
                {
                    "id": "abc",
                    "source": "grok-laptop",
                    "started_at": "2026-08-28T00:00:00+00:00",
                    "ended_at": "2026-08-28T01:00:00+00:00",
                    "summary": "ok",
                    "topics": ["t"],
                    "artifact_count": 0,
                    "completeness": "complete",
                    "unknown_fields": [],
                }
            ],
            "warnings": [],
        }

    monkeypatch.setattr(vault, "load_config", fake_load)
    monkeypatch.setattr(vault, "api_get", fake_get)
    monkeypatch.setattr(vault, "api_post", fake_post)
    monkeypatch.setenv("VAULT_PROVENANCE", "grok")
    monkeypatch.setenv("VAULT_MACHINE", "laptop")

    monkeypatch.setattr(sys, "argv", ["vault", "continuation", "status"])
    vault.main()
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["health"] == "ready"
    assert status_out["counts"]["closed"] == 1
    assert calls[0][0] == "GET"

    monkeypatch.setattr(sys, "argv", ["vault", "continuation", "query", "--limit", "2"])
    vault.main()
    query_out = json.loads(capsys.readouterr().out)
    assert query_out["items"][0]["id"] == "abc"
    assert "session_id" not in query_out["items"][0]
    assert calls[1][0] == "POST"
    assert calls[1][2]["limit"] == 2
    assert "search" not in calls[1][2]
