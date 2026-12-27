"""vault session capture-status parsing and fail-closed validation."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


REPO = Path(__file__).resolve().parents[1]
VAULT_PATH = REPO / "bin" / "vault"
_CAPTURE_STATUS_KEYS = {
    "schema_version",
    "session_id",
    "lifecycle_status",
    "insight_count",
    "artifact_count",
    "capture_count",
    "capture_ready",
}


def _load_vault():
    loader = importlib.machinery.SourceFileLoader(
        "vault_cli_capture_status_under_test", str(VAULT_PATH)
    )
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


@pytest.fixture
def vault():
    return _load_vault()


def _valid_payload(session_id="explicit-session", *, capture_count=0):
    return {
        "schema_version": "capture-status.v1",
        "session_id": session_id,
        "lifecycle_status": "open",
        "insight_count": capture_count,
        "artifact_count": 0,
        "capture_count": capture_count,
        "capture_ready": capture_count > 0,
    }


def test_capture_status_uses_exact_path_and_explicit_session_precedence(
    vault, monkeypatch, capsys
):
    seen = {}

    def fake_get(cfg, path, params=None):
        seen.update(cfg=cfg, path=path, params=params)
        return _valid_payload("explicit-session", capture_count=1)

    monkeypatch.setattr(vault, "api_get", fake_get)
    monkeypatch.setenv("VAULT_SESSION_ID", "environment-session")
    args = SimpleNamespace(session="explicit-session", provenance="grok")
    cfg = {"base_url": "http://example.invalid", "token": "test-token"}

    vault.cmd_session_capture_status(args, cfg)

    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == _CAPTURE_STATUS_KEYS
    assert payload["capture_ready"] is True
    assert seen == {
        "cfg": cfg,
        "path": "/sessions/explicit-session/capture-status",
        "params": None,
    }


def test_capture_status_explicit_provenance_selects_cache_slot(
    vault, monkeypatch, capsys
):
    seen = {}

    def fake_state_path(provenance):
        seen["provenance"] = provenance
        return f"/unused/{provenance}.json"

    def fake_read_state(path):
        seen["state_path"] = path
        return {"session_id": "cached-grok-session"}

    def fake_get(cfg, path, params=None):
        seen["path"] = path
        return _valid_payload("cached-grok-session")

    monkeypatch.delenv("VAULT_SESSION_ID", raising=False)
    monkeypatch.setattr(vault, "_state_path", fake_state_path)
    monkeypatch.setattr(vault, "_read_state", fake_read_state)
    monkeypatch.setattr(vault, "api_get", fake_get)
    args = SimpleNamespace(session=None, provenance="grok")

    vault.cmd_session_capture_status(args, {"token": "test-token"})

    payload = json.loads(capsys.readouterr().out)
    assert payload["session_id"] == "cached-grok-session"
    assert seen == {
        "provenance": "grok",
        "state_path": "/unused/grok.json",
        "path": "/sessions/cached-grok-session/capture-status",
    }


def test_capture_status_environment_session_precedes_cache(
    vault, monkeypatch, capsys
):
    seen = {}

    def fail_if_cache_read(*args, **kwargs):
        raise AssertionError("cache must not be read when VAULT_SESSION_ID is set")

    def fake_get(cfg, path, params=None):
        seen["path"] = path
        return _valid_payload("environment-session")

    monkeypatch.setenv("VAULT_SESSION_ID", "environment-session")
    monkeypatch.setattr(vault, "_read_state", fail_if_cache_read)
    monkeypatch.setattr(vault, "api_get", fake_get)
    args = SimpleNamespace(session=None, provenance="grok")

    vault.cmd_session_capture_status(args, {"token": "test-token"})

    payload = json.loads(capsys.readouterr().out)
    assert payload["session_id"] == "environment-session"
    assert seen["path"] == "/sessions/environment-session/capture-status"


def test_capture_status_quotes_session_id_as_one_path_segment(
    vault, monkeypatch, capsys
):
    seen = {}
    session_id = "id/with?query#fragment%2F"

    def fake_get(cfg, path, params=None):
        seen["path"] = path
        return _valid_payload(session_id)

    monkeypatch.setattr(vault, "api_get", fake_get)
    args = SimpleNamespace(session=session_id, provenance="codex")

    vault.cmd_session_capture_status(args, {"token": "test-token"})

    payload = json.loads(capsys.readouterr().out)
    assert payload["session_id"] == session_id
    assert seen["path"] == (
        "/sessions/id%2Fwith%3Fquery%23fragment%252F/capture-status"
    )


def test_capture_status_main_parses_session_and_provenance(
    vault, monkeypatch, capsys
):
    calls = []

    monkeypatch.setattr(
        vault,
        "load_config",
        lambda: {"base_url": "http://example.invalid", "token": "test-token"},
    )

    def fake_get(cfg, path, params=None):
        calls.append((path, params))
        return _valid_payload("argv-session")

    monkeypatch.setattr(vault, "api_get", fake_get)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vault",
            "session",
            "capture-status",
            "--session",
            "argv-session",
            "--provenance",
            "codex",
        ],
    )

    vault.main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["session_id"] == "argv-session"
    assert calls == [("/sessions/argv-session/capture-status", None)]


def _configure_capture_status_main_transport(vault, monkeypatch):
    monkeypatch.setattr(
        vault,
        "load_config",
        lambda: {"base_url": "https://example.invalid", "token": "test-token"},
    )
    monkeypatch.setattr(vault, "MAX_RETRIES", 0)
    monkeypatch.setattr(
        sys,
        "argv",
        ["vault", "session", "capture-status", "--session", "transport-session"],
    )


def _assert_fixed_capture_status_main_failure(vault, capsys, sentinel):
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"vault: {vault._CAPTURE_STATUS_INVALID_DETAIL}\n"
    assert sentinel not in captured.err
    assert "capture_ready" not in captured.err


@pytest.mark.parametrize("status_code", [400, 404, 500])
def test_capture_status_main_scrubs_hostile_http_error_body(
    vault, monkeypatch, capsys, status_code
):
    sentinel = f"RAW_HTTP_{status_code}_SENTINEL capture_ready=true private-content"
    _configure_capture_status_main_transport(vault, monkeypatch)

    def hostile_http(*args, **kwargs):
        raise vault.urllib.error.HTTPError(
            "https://example.invalid/sessions/transport-session/capture-status",
            status_code,
            "hostile response",
            {},
            io.BytesIO(sentinel.encode()),
        )

    monkeypatch.setattr(vault.urllib.request, "urlopen", hostile_http)

    with pytest.raises(SystemExit) as exc:
        vault.main()

    assert exc.value.code == 1
    _assert_fixed_capture_status_main_failure(vault, capsys, sentinel)


def test_capture_status_main_scrubs_network_error(vault, monkeypatch, capsys):
    sentinel = "RAW_NETWORK_SENTINEL capture_ready=true private-content"
    _configure_capture_status_main_transport(vault, monkeypatch)

    def hostile_network(*args, **kwargs):
        raise vault.urllib.error.URLError(sentinel)

    monkeypatch.setattr(vault.urllib.request, "urlopen", hostile_network)

    with pytest.raises(SystemExit) as exc:
        vault.main()

    assert exc.value.code == 1
    _assert_fixed_capture_status_main_failure(vault, capsys, sentinel)


def test_capture_status_main_scrubs_malformed_json(vault, monkeypatch, capsys):
    sentinel = "RAW_JSON_SENTINEL"
    _configure_capture_status_main_transport(vault, monkeypatch)

    class MalformedResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def read(self):
            return (
                b'{"capture_ready": true, "private": "'
                + sentinel.encode()
            )

    monkeypatch.setattr(
        vault.urllib.request, "urlopen", lambda *args, **kwargs: MalformedResponse()
    )

    with pytest.raises(SystemExit) as exc:
        vault.main()

    assert exc.value.code == 1
    _assert_fixed_capture_status_main_failure(vault, capsys, sentinel)


@pytest.mark.parametrize(
    "server_payload",
    [
        None,
        {},
        {**_valid_payload(), "schema_version": "unexpected.v1"},
        {**_valid_payload(), "lifecycle_status": "unknown"},
        {**_valid_payload(), "insight_count": "0"},
        {**_valid_payload(), "insight_count": True},
        {**_valid_payload(), "artifact_count": -1},
        {**_valid_payload(), "capture_count": 1},
        {**_valid_payload(), "capture_ready": True},
        {**_valid_payload(capture_count=1), "capture_ready": False},
        {**_valid_payload(), "session_id": "different-session"},
        {**_valid_payload(), "content": "RAW_SERVER_SENTINEL"},
    ],
)
def test_capture_status_rejects_malformed_or_unexpected_server_payload(
    vault, monkeypatch, capsys, server_payload
):
    monkeypatch.setattr(vault, "api_get", lambda *a, **k: server_payload)
    args = SimpleNamespace(session="explicit-session", provenance="codex")

    with pytest.raises(vault.VaultError) as exc:
        vault.cmd_session_capture_status(args, {"token": "test-token"})

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "capture-status.v1" in str(exc.value)
    assert "RAW_SERVER_SENTINEL" not in str(exc.value)
    assert "capture_ready" not in captured.out
