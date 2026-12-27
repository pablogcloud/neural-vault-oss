"""Agent-agnostic backend coverage: llm_provider, classification fallback
chain, jev categorization swap, worker readiness, toolbox scanner."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from brain.utils import classification as C
from brain.utils import jev
from brain.utils import llm_provider
from brain.utils.classification import Taxonomy
from brain.utils.llm_provider import ProviderInvocationError
from brain.workers import categorization_worker as CW
from brain.workers import toolbox_scanner as TS

_ENV_KEYS = [
    "INGEST_CLASSIFY_BACKEND", "VAULT_LLM_BACKEND", "VAULT_LLM_FALLBACKS",
    "INGEST_CLASSIFY_FALLBACKS", "VAULT_LLM_BASE_URL", "OPENAI_BASE_URL",
    "VAULT_LLM_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
    "VAULT_ANTHROPIC_BASE_URL", "VAULT_ANTHROPIC_MODEL", "VAULT_LLM_MODEL",
    "VAULT_LLM_TIMEOUT_SECONDS", "VAULT_LLM_COMMAND_JSON",
    "CATEGORIZATION_BACKEND", "JEV_REMOTE_ENABLED", "CATEGORIZATION_ENABLED",
    "JEV_API_KEY", "CLAUDE_BIN", "CLAUDE_MODEL", "CODEX_BIN", "CODEX_MODEL",
    "GEMINI_BIN", "GEMINI_MODEL", "GROK_BIN",
    "VAULT_TOOLBOX_EXTRA_HOOK_FILES", "VAULT_TOOLBOX_EXTRA_RULE_FILES",
    "OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", "JEV_BILLING_BACKOFF_SECONDS", "LOCAL_AGENTS_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def _fake_taxonomy() -> Taxonomy:
    return Taxonomy(
        version=2,
        last_updated="2026-07-05",
        axes={
            "subject": {"primary_eligible": True, "values": {"acme": {}}},
            "kind": {
                "primary_eligible": True,
                "values": {
                    "lesson": {"description": "A reusable lesson"},
                    "solution": {"description": "A worked solution"},
                    "unsorted": {"description": "Genuinely ambiguous"},
                },
            },
        },
        hubs={},
        deprecated={},
        raw_yaml="axes: {}\n",
    )


@pytest.fixture
def _taxonomy(monkeypatch):
    fake = _fake_taxonomy()
    monkeypatch.setattr(C, "load_taxonomy", lambda force=False: fake)
    monkeypatch.setattr(jev, "load_taxonomy", lambda force=False: fake)
    return fake


@pytest.fixture
def _prompts(tmp_path, monkeypatch):
    for attr in ("CLASSIFY_PROMPT_PATH", "SALIENCE_PROMPT_PATH", "COMBINED_PROMPT_PATH"):
        path = tmp_path / f"{attr}.md"
        path.write_text("prompt: {{content}}")
        monkeypatch.setattr(C, attr, path)


def _fake_run(calls, stdout="", returncode=0, stderr=""):
    def run(argv, **kwargs):
        calls.append((list(argv), kwargs))
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)
    return run


_VERDICT = '{"primary_tag": "kind:lesson", "confidence": 0.9}'


# ---------------------------------------------------------------------------
# llm_provider: HTTP backends
# ---------------------------------------------------------------------------

def test_openai_compat_success(monkeypatch):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "hello verdict"}}]
        })

    monkeypatch.setenv("VAULT_LLM_BASE_URL", "http://lite.test/v1")
    monkeypatch.setenv("VAULT_LLM_API_KEY", "sk-test")
    monkeypatch.setenv("VAULT_LLM_MODEL", "my-model")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    text, label = llm_provider.complete_text("hi", backend="openai-compat", client=client)
    assert (text, label) == ("hello verdict", "openai-compat")
    assert seen["url"] == "http://lite.test/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"]["model"] == "my-model"
    assert seen["body"]["temperature"] == 0
    assert seen["body"]["messages"] == [{"role": "user", "content": "hi"}]


def test_openai_compat_optional_key_for_local(monkeypatch):
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "local ok"}}]
        })

    monkeypatch.setenv("VAULT_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    text, label = llm_provider.complete_text("hi", backend="openai-compat", client=client)
    assert (text, label) == ("local ok", "openai-compat")
    assert seen["auth"] is None


def test_openai_compat_http_error_redacts_key(monkeypatch):
    secret = "sk-secret-123"

    def handler(request):
        return httpx.Response(401, json={"error": f"bad key {secret}"})

    monkeypatch.setenv("VAULT_LLM_BASE_URL", "http://lite.test/v1")
    monkeypatch.setenv("VAULT_LLM_API_KEY", secret)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderInvocationError) as excinfo:
        llm_provider.complete_text("hi", backend="openai-compat", client=client)
    assert secret not in str(excinfo.value)
    assert "[REDACTED]" in str(excinfo.value)


def test_anthropic_success_and_redaction(monkeypatch):
    secret = "sk-ant-secret"
    seen = {}

    def handler(request):
        seen["key"] = request.headers.get("x-api-key")
        seen["version"] = request.headers.get("anthropic-version")
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "content": [
                {"type": "text", "text": "a"},
                {"type": "tool_use", "text": "ignored"},
                {"type": "text", "text": "b"},
            ]
        })

    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    text, label = llm_provider.complete_text("hi", backend="anthropic", client=client)
    assert (text, label) == ("ab", "anthropic")
    assert seen["key"] == secret
    assert seen["version"] == "2023-06-01"
    assert seen["url"].endswith("/v1/messages")
    assert seen["body"]["max_tokens"] == 1024
    assert seen["body"]["temperature"] == 0

    def failing(request):
        return httpx.Response(401, json={"error": f"nope {secret}"})

    bad = httpx.Client(transport=httpx.MockTransport(failing))
    with pytest.raises(ProviderInvocationError) as excinfo:
        llm_provider.complete_text("hi", backend="anthropic", client=bad)
    assert secret not in str(excinfo.value)


# ---------------------------------------------------------------------------
# llm_provider: subprocess backends
# ---------------------------------------------------------------------------

def test_claude_cli_argv(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_provider.subprocess, "run", _fake_run(calls, stdout="ok"))
    monkeypatch.setenv("CLAUDE_BIN", "myclaude")
    monkeypatch.setenv("CLAUDE_MODEL", "m1")
    text, label = llm_provider.complete_text("the prompt", backend="claude")
    assert (text, label) == ("ok", "claude")
    argv, kwargs = calls[0]
    assert argv == ["myclaude", "-p", "the prompt", "--model", "m1", "--output-format", "text", "--tools", ""]
    assert kwargs["shell"] is False
    assert kwargs["env"]["CLAUDE_LESSONS_SUBPROCESS"] == "1"


def test_codex_cli_argv_and_stdin(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_provider.subprocess, "run", _fake_run(calls, stdout="ok"))
    monkeypatch.setenv("CODEX_BIN", "mycodex")
    monkeypatch.setenv("CODEX_MODEL", "m2")
    text, label = llm_provider.complete_text("the prompt", backend="codex")
    assert (text, label) == ("ok", "codex")
    argv, kwargs = calls[0]
    assert argv == ["mycodex", "exec", "--skip-git-repo-check", "--sandbox", "read-only", "-m", "m2", "-"]
    assert kwargs["input"] == "the prompt"
    assert kwargs["shell"] is False


def test_gemini_and_grok_cli_argv(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_provider.subprocess, "run", _fake_run(calls, stdout="ok"))
    monkeypatch.setenv("GEMINI_BIN", "mygemini")
    monkeypatch.setenv("GEMINI_MODEL", "g1")
    assert llm_provider.complete_text("p", backend="gemini") == ("ok", "gemini")
    assert calls[-1][0] == ["mygemini", "-p", "p", "-m", "g1"]
    assert calls[-1][1]["shell"] is False

    monkeypatch.setenv("GROK_BIN", "mygrok")
    assert llm_provider.complete_text("p", backend="grok") == ("ok", "grok")
    assert calls[-1][0] == ["mygrok", "-p", "p"]
    assert calls[-1][1]["shell"] is False


def test_command_backend(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_provider.subprocess, "run", _fake_run(calls, stdout="cmd ok"))
    monkeypatch.setenv("VAULT_LLM_COMMAND_JSON", '["my-agent", "--json"]')
    text, label = llm_provider.complete_text("the prompt", backend="command")
    assert (text, label) == ("cmd ok", "command")
    argv, kwargs = calls[0]
    assert argv == ["my-agent", "--json"]
    assert kwargs["input"] == "the prompt"
    assert kwargs["shell"] is False


@pytest.mark.parametrize("raw", ["not json", "[]", "[123]", '{"a": 1}', '["ok", 5]', ""])
def test_command_backend_rejects_invalid_json(monkeypatch, raw):
    monkeypatch.setenv("VAULT_LLM_COMMAND_JSON", raw)
    with pytest.raises(ProviderInvocationError):
        llm_provider.complete_text("p", backend="command")


def test_unsupported_backend_and_supported_list():
    with pytest.raises(ProviderInvocationError):
        llm_provider.complete_text("p", backend="carrier-pigeon")
    supported = llm_provider.list_supported_backends()
    for name in ("openai-compat", "anthropic", "claude", "codex", "gemini", "grok", "command"):
        assert name in supported


def test_resolve_fallback_chain(monkeypatch):
    assert llm_provider.resolve_fallback_chain("grok") == ["grok", "claude"]
    assert llm_provider.resolve_fallback_chain("local-agents") == ["local-agents", "claude"]
    assert llm_provider.resolve_fallback_chain("openai-compat") == ["openai-compat"]
    assert llm_provider.resolve_fallback_chain("claude") == ["claude"]

    monkeypatch.setenv("VAULT_LLM_FALLBACKS", "none")
    assert llm_provider.resolve_fallback_chain("openai-compat") == ["openai-compat"]
    assert llm_provider.resolve_fallback_chain("grok") == ["grok"]

    monkeypatch.setenv("VAULT_LLM_FALLBACKS", "codex,gemini,codex")
    assert llm_provider.resolve_fallback_chain("openai-compat") == [
        "openai-compat", "codex", "gemini",
    ]

    monkeypatch.delenv("VAULT_LLM_FALLBACKS")
    monkeypatch.setenv("INGEST_CLASSIFY_FALLBACKS", "off")
    assert llm_provider.resolve_fallback_chain("grok") == ["grok"]


# ---------------------------------------------------------------------------
# classification: backend walk, stamping, disabled backend, fallbacks
# ---------------------------------------------------------------------------

def test_claude_invocation_error_is_provider_error():
    assert issubclass(C.ClaudeInvocationError, ProviderInvocationError)
    assert issubclass(C.ClaudeInvocationError, RuntimeError)


def test_classify_openai_compat_stamps_backend(monkeypatch, _taxonomy, _prompts):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "openai-compat")

    def fake_complete(prompt, *, backend=None, **kwargs):
        assert backend == "openai-compat"
        return _VERDICT, "openai-compat"

    monkeypatch.setattr(llm_provider, "complete_text", fake_complete)
    result = C.classify("some content", metadata={"source_type": "test"})
    assert result.primary_tag == "kind:lesson"
    assert result.backend == "openai-compat"
    assert result.accepted


def test_classify_codex_via_subprocess(monkeypatch, _taxonomy, _prompts):
    calls = []
    monkeypatch.setattr(llm_provider.subprocess, "run", _fake_run(calls, stdout=_VERDICT))
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "codex")
    monkeypatch.setenv("CODEX_BIN", "codex")
    result = C.classify("some content", metadata={})
    assert result.primary_tag == "kind:lesson"
    assert result.backend == "codex"
    argv, kwargs = calls[0]
    assert argv[:2] == ["codex", "exec"]
    assert "some content" in kwargs["input"]


def test_classify_command_backend(monkeypatch, _taxonomy, _prompts):
    calls = []
    monkeypatch.setattr(llm_provider.subprocess, "run", _fake_run(calls, stdout=_VERDICT))
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "command")
    monkeypatch.setenv("VAULT_LLM_COMMAND_JSON", '["my-agent", "--json"]')
    result = C.classify("some content", metadata={})
    assert result.primary_tag == "kind:lesson"
    assert result.backend == "command"
    assert calls[0][0] == ["my-agent", "--json"]


def test_score_salience_openai_compat(monkeypatch, _taxonomy, _prompts):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "openai-compat")
    monkeypatch.setattr(
        llm_provider, "complete_text",
        lambda prompt, *, backend=None, **kw: ('{"strength": 7.5, "decay_factor": 0.9}', "openai-compat"),
    )
    result = C.score_salience("body", {}, "kind:lesson")
    assert result.scored is True
    assert result.strength == 7.5
    assert result.backend == "openai-compat"


def test_classify_and_score_codex(monkeypatch, _taxonomy, _prompts):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "codex")
    monkeypatch.setenv("CODEX_BIN", "codex")
    raw = '{"primary_tag": "kind:lesson", "confidence": 0.9, "strength": 6.0}'
    monkeypatch.setattr(llm_provider.subprocess, "run", _fake_run([], stdout=raw))
    cls, sal = C.classify_and_score("body", {})
    assert cls.primary_tag == "kind:lesson"
    assert cls.backend == "codex"
    assert sal.scored is True
    assert sal.backend == "codex"


def test_none_backend_skips_llm(monkeypatch, _taxonomy, _prompts):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "none")

    def boom(*a, **k):
        raise AssertionError("LLM must not be called for backend=none")

    monkeypatch.setattr(C, "_run_claude", boom)
    monkeypatch.setattr(C, "_run_cli", boom)
    monkeypatch.setattr(llm_provider, "complete_text", boom)

    result = C.classify("body", {})
    assert result.primary_tag == "kind:unsorted"
    assert result.confidence == 0.0
    assert result.backend == "none"
    assert result.rationale == "LLM classification disabled"

    sal = C.score_salience("body", {}, "kind:unsorted")
    assert sal.scored is False

    cls2, sal2 = C.classify_and_score("body", {})
    assert cls2.primary_tag == "kind:unsorted"
    assert sal2.scored is False


def test_fallbacks_none_never_calls_claude(monkeypatch, _taxonomy, _prompts):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "openai-compat")
    monkeypatch.setenv("VAULT_LLM_FALLBACKS", "none")

    def fail_complete(prompt, *, backend=None, **kwargs):
        raise ProviderInvocationError("primary down")

    monkeypatch.setattr(llm_provider, "complete_text", fail_complete)
    monkeypatch.setattr(
        C, "_run_claude",
        lambda prompt: (_ for _ in ()).throw(AssertionError("claude must not be called")),
    )
    result = C.classify("body", {})
    assert result.infra_failed is True
    assert result.backend == "openai-compat"


def test_fallback_chain_advances_to_codex(monkeypatch, _taxonomy, _prompts):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "openai-compat")
    monkeypatch.setenv("VAULT_LLM_FALLBACKS", "codex")

    def fake_complete(prompt, *, backend=None, **kwargs):
        if backend == "openai-compat":
            raise ProviderInvocationError("primary down")
        return _VERDICT, backend

    monkeypatch.setattr(llm_provider, "complete_text", fake_complete)
    result = C.classify("body", {})
    assert result.primary_tag == "kind:lesson"
    assert result.backend == "codex"


def test_grok_legacy_fallback_to_claude(monkeypatch, _taxonomy, _prompts):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "grok")
    monkeypatch.delenv("VAULT_LLM_FALLBACKS", raising=False)

    def grok_down(prompt):
        raise C.ClaudeInvocationError("token expired")

    monkeypatch.setattr(C, "_run_grok", grok_down)
    monkeypatch.setattr(C, "_run_claude", lambda prompt: _VERDICT)
    result = C.classify("body", {})
    assert result.primary_tag == "kind:lesson"
    assert result.backend == "claude"


# ---------------------------------------------------------------------------
# jev categorization swap + worker readiness
# ---------------------------------------------------------------------------

def _openai_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_categorize_openai_compat(monkeypatch, _taxonomy):
    seen = {}

    def handler(request):
        seen["body"] = request.content.decode()
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"choice": "lesson", "confidence": 0.9}'}}]
        })

    monkeypatch.setenv("CATEGORIZATION_BACKEND", "openai-compat")
    monkeypatch.setenv("VAULT_LLM_BASE_URL", "http://lite.test/v1")
    decision = jev.categorize("My Title", "body text", client=_openai_client(handler))
    assert decision.choice == "lesson"
    assert decision.confidence == 0.9
    assert decision.model == "openai-compat"
    assert "lesson" in seen["body"] and "solution" in seen["body"]
    assert "My Title" in seen["body"]


def test_categorize_command_backend(monkeypatch, _taxonomy):
    calls = []
    monkeypatch.setattr(
        llm_provider.subprocess, "run",
        _fake_run(calls, stdout='{"choice": "solution", "confidence": 0.8}'),
    )
    monkeypatch.setenv("CATEGORIZATION_BACKEND", "command")
    monkeypatch.setenv("VAULT_LLM_COMMAND_JSON", '["my-agent"]')
    monkeypatch.setenv("CODEX_BIN", "codex")
    decision = jev.categorize("T", "B")
    assert decision.choice == "solution"
    assert decision.confidence == 0.8
    assert decision.model == "command"
    assert "solution" in calls[0][1]["input"]


@pytest.mark.parametrize("content", [
    '{"choice": "bogus-kind", "confidence": 0.9}',
    '{"choice": "lesson", "confidence": 1.5}',
    '{"choice": "lesson", "confidence": -0.1}',
    "not json at all",
])
def test_categorize_rejects_invalid_verdicts(monkeypatch, _taxonomy, content):
    def handler(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content}}]
        })

    monkeypatch.setenv("CATEGORIZATION_BACKEND", "openai-compat")
    monkeypatch.setenv("VAULT_LLM_BASE_URL", "http://lite.test/v1")
    with pytest.raises(jev.JevError):
        jev.categorize("T", "B", client=_openai_client(handler))


def test_categorization_backend_default_jev(monkeypatch):
    assert jev.categorization_backend() == "jev"
    monkeypatch.setenv("CATEGORIZATION_BACKEND", "Codex")
    assert jev.categorization_backend() == "codex"


def test_worker_readiness_non_jev_without_api_key(monkeypatch):
    monkeypatch.setenv("CATEGORIZATION_ENABLED", "1")
    monkeypatch.setenv("CATEGORIZATION_BACKEND", "openai-compat")
    assert CW._remote_enabled() is True
    assert CW._categorization_ready() is True

    # Jev stays fail-closed unless JEV_REMOTE_ENABLED=1 is explicitly set.
    monkeypatch.setenv("CATEGORIZATION_BACKEND", "jev")
    monkeypatch.setenv("JEV_API_KEY", "test-key")
    monkeypatch.setenv("JEV_REMOTE_ENABLED", "0")
    assert CW._remote_enabled() is False
    assert CW._categorization_ready() is False

    monkeypatch.setenv("JEV_REMOTE_ENABLED", "1")
    assert CW._remote_enabled() is True
    assert CW._categorization_ready() is True

    monkeypatch.delenv("JEV_API_KEY")
    assert CW._categorization_ready() is False

    monkeypatch.delenv("CATEGORIZATION_ENABLED")
    monkeypatch.setenv("JEV_REMOTE_ENABLED", "0")
    assert CW._remote_enabled() is False
    assert CW._categorization_ready() is False


# ---------------------------------------------------------------------------
# toolbox scanner harness-agnostic scan
# ---------------------------------------------------------------------------

def _capture_toolbox(monkeypatch, tmp_path):
    writes = []
    monkeypatch.setattr(TS, "read_query", lambda *a, **k: [])
    monkeypatch.setattr(TS, "write_query", lambda sql, params=(): writes.append((sql, params)))
    missing = tmp_path / "missing"
    for attr in ("SKILLS_DIR", "SETTINGS_FILE", "CLAUDE_MD", "CODEX_HOOKS_FILE",
                 "CODEX_AGENTS_MD", "GEMINI_SETTINGS_FILE", "GEMINI_HOOKS_FILE", "GEMINI_MD"):
        monkeypatch.setattr(TS, attr, missing / attr)
    return writes


def _inserted_ids(writes):
    return [params[0] for sql, params in writes if "INSERT INTO toolbox" in sql]


def test_toolbox_scans_codex_and_gemini_alongside_claude(monkeypatch, tmp_path):
    writes = _capture_toolbox(monkeypatch, tmp_path)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({
        "hooks": {"SessionStart": [{"matcher": "x", "hooks": [{"command": "claude-cmd"}]}]}
    }))
    claude_md = tmp_path / "CLAUDE.md"
    claude_md.write_text("Always use the vault for recall\n")
    codex_hooks = tmp_path / "codex-hooks.json"
    codex_hooks.write_text(json.dumps({
        "hooks": {"BeforeTool": [{"hooks": [{"command": "codex-cmd"}]}]}
    }))
    codex_md = tmp_path / "AGENTS.md"
    codex_md.write_text("Prefer the vault search tool\n")
    gemini_hooks = tmp_path / "gemini-hooks.json"
    gemini_hooks.write_text(json.dumps({
        "BeforeTool": [{"command": "gemini-cmd"}]
    }))
    gemini_md = tmp_path / "GEMINI.md"
    gemini_md.write_text("Never use raw grep instead of the vault\n")

    monkeypatch.setattr(TS, "SETTINGS_FILE", settings)
    monkeypatch.setattr(TS, "CLAUDE_MD", claude_md)
    monkeypatch.setattr(TS, "CODEX_HOOKS_FILE", codex_hooks)
    monkeypatch.setattr(TS, "CODEX_AGENTS_MD", codex_md)
    monkeypatch.setattr(TS, "GEMINI_HOOKS_FILE", gemini_hooks)
    monkeypatch.setattr(TS, "GEMINI_MD", gemini_md)

    asyncio.run(TS.full_scan())
    ids = _inserted_ids(writes)
    assert "hook:SessionStart:0" in ids
    assert "hook:codex:BeforeTool:0" in ids
    assert "hook:gemini:BeforeTool:0" in ids
    assert "setting:claude_md_rule_0" in ids
    assert "setting:codex_agents_md_rule_0" in ids
    assert "setting:gemini_md_rule_0" in ids


def test_toolbox_extra_files(monkeypatch, tmp_path):
    writes = _capture_toolbox(monkeypatch, tmp_path)
    extra_hooks = tmp_path / "extra-hooks.json"
    extra_hooks.write_text(json.dumps({
        "hooks": {"OnSave": [{"hooks": [{"command": "extra-cmd"}]}]}
    }))
    extra_rules = tmp_path / "extra-rules.md"
    extra_rules.write_text("Always use the extra tool\n")
    monkeypatch.setenv("VAULT_TOOLBOX_EXTRA_HOOK_FILES", str(extra_hooks))
    monkeypatch.setenv("VAULT_TOOLBOX_EXTRA_RULE_FILES", str(extra_rules))

    asyncio.run(TS.full_scan())
    ids = _inserted_ids(writes)
    assert "hook:extra:0:OnSave:0" in ids
    assert "setting:extra_rule_0_0" in ids


def test_toolbox_absent_files_no_error(monkeypatch, tmp_path):
    writes = _capture_toolbox(monkeypatch, tmp_path)
    asyncio.run(TS.full_scan())
    assert _inserted_ids(writes) == []


# ---------------------------------------------------------------------------
# Regression checks for backend selection and error handling
# ---------------------------------------------------------------------------

import logging as _logging
import sqlite3 as _sqlite3
import subprocess as _subprocess
import sys as _sys
from pathlib import Path as _Path


def test_redact_secrets_covers_all_providers(monkeypatch):
    secrets = {
        "VAULT_LLM_API_KEY": "vault-secret-111aaaa",
        "OPENAI_API_KEY": "openai-secret-222bbbb",
        "ANTHROPIC_API_KEY": "anthropic-secret-333cccc",
        "JEV_API_KEY": "jev-secret-444dddd",
        "LOCAL_AGENTS_TOKEN": "local-secret-555eeee",
        "CLAUDE_CODE_OAUTH_TOKEN": "oauth-secret-666fffff",
    }
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    text = " ".join([
        *secrets.values(),
        "extra-secret-777ggggg",
        "https://user:hunter2pass@example.test/path",
        "Authorization: Bearer bearertoken12345",
        "Basic dXNlcjpwYXNzd29yZA==",
        "sk-ant-FAKEFAKEFAKE1",
        "sk-or-FAKEFAKEFAKE2",
        "sk-FAKEFAKEFAKE1234",
        "x-api-key: keysecret999zzz",
    ])
    out = llm_provider.redact_secrets(text, "extra-secret-777ggggg")
    for value in [*secrets.values(), "extra-secret-777ggggg", "hunter2pass",
                  "bearertoken12345", "dXNlcjpwYXNzd29yZA==",
                  "sk-ant-FAKEFAKEFAKE1", "sk-or-FAKEFAKEFAKE2",
                  "sk-FAKEFAKEFAKE1234", "keysecret999zzz"]:
        assert value not in out, value
    assert "[REDACTED]" in out
    assert "https://[redacted]@example.test/path" in out


def test_jev_redact_delegates_and_worker_safe_error(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret-222bbbb")
    monkeypatch.setenv("VAULT_LLM_API_KEY", "vault-secret-111aaaa")
    raw = "openai-secret-222bbbb vault-secret-111aaaa https://u:pw123456@h.test Bearer tok12345678"
    for rendered in (jev.redact_jev_secrets(raw), CW._safe_error(raw)):
        assert "openai-secret-222bbbb" not in rendered
        assert "vault-secret-111aaaa" not in rendered
        assert "pw123456" not in rendered
        assert "tok12345678" not in rendered


def test_http_error_body_redacted_before_truncate(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret-222bbbb")

    def handler(request):
        body = (
            "x" * 400
            + " Bearer BEARERTOKENVALUE999 https://user:passw0rdvalue@h.test "
            + "openai-secret-222bbbb "
            + "y" * 400
        )
        return httpx.Response(503, text=body)

    monkeypatch.setenv("VAULT_LLM_BASE_URL", "http://lite.test/v1")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderInvocationError) as excinfo:
        llm_provider.complete_text("hi", backend="openai-compat", client=client)
    message = str(excinfo.value)
    assert "BEARERTOKENVALUE999" not in message
    assert "passw0rdvalue" not in message
    assert "openai-secret-222bbbb" not in message
    assert excinfo.value.transient is True
    assert excinfo.value.status_code == 503
    assert excinfo.value.error_class == "http_status"


# --- H2: structured metadata preserved ProviderInvocationError -> JevError ---

@pytest.mark.parametrize("status,headers,exp_transient,exp_class,exp_retry", [
    (402, {}, True, "payment_required", 900.0),
    (402, {"Retry-After": "1200"}, True, "payment_required", 1200.0),
    (429, {"Retry-After": "42"}, True, "http_status", 42.0),
    (503, {}, True, "http_status", None),
    (408, {}, True, "http_status", None),
    (400, {}, False, "http_status", None),
    (401, {}, False, "http_status", None),
])
def test_http_status_metadata_preserved_into_jev_error(
    monkeypatch, _taxonomy, status, headers, exp_transient, exp_class, exp_retry
):
    def handler(request):
        return httpx.Response(status, json={"error": "boom"}, headers=headers)

    monkeypatch.setenv("CATEGORIZATION_BACKEND", "openai-compat")
    monkeypatch.setenv("VAULT_LLM_BASE_URL", "http://lite.test/v1")
    with pytest.raises(jev.JevError) as excinfo:
        jev.categorize("T", "B", client=_openai_client(handler))
    err = excinfo.value
    assert err.transient is exp_transient
    assert err.status_code == status
    assert err.error_class == exp_class
    assert err.retry_after_seconds == exp_retry


def test_http_timeout_metadata_preserved_into_jev_error(monkeypatch, _taxonomy):
    def handler(request):
        raise httpx.TimeoutException("slow provider")

    monkeypatch.setenv("CATEGORIZATION_BACKEND", "openai-compat")
    monkeypatch.setenv("VAULT_LLM_BASE_URL", "http://lite.test/v1")
    with pytest.raises(jev.JevError) as excinfo:
        jev.categorize("T", "B", client=_openai_client(handler))
    err = excinfo.value
    assert err.transient is True
    assert err.error_class == "timeout"
    assert err.status_code is None


def test_subprocess_timeout_metadata(monkeypatch):
    def run(argv, **kwargs):
        raise _subprocess.TimeoutExpired(cmd=argv, timeout=kwargs.get("timeout"))

    monkeypatch.setattr(llm_provider.subprocess, "run", run)
    with pytest.raises(ProviderInvocationError) as excinfo:
        llm_provider.complete_text("p", backend="codex")
    assert excinfo.value.transient is True
    assert excinfo.value.error_class == "timeout"


def test_worker_pause_and_budget_preserved_on_402(monkeypatch, _taxonomy):
    def handler(request):
        return httpx.Response(402, json={"error": "billing"})

    monkeypatch.setenv("CATEGORIZATION_BACKEND", "openai-compat")
    monkeypatch.setenv("VAULT_LLM_BASE_URL", "http://lite.test/v1")
    captured = {}

    def fake_requeue(job, error, *, retry_after_seconds=None,
                     pause_provider=False, preserve_attempt_budget=False):
        captured.update(
            retry_after_seconds=retry_after_seconds,
            pause_provider=pause_provider,
            preserve_attempt_budget=preserve_attempt_budget,
        )
        return retry_after_seconds or 900.0

    monkeypatch.setattr(CW, "_requeue_transient_failure", fake_requeue)
    monkeypatch.setattr(
        CW, "_mark_failed",
        lambda *a, **k: captured.update(marked_failed=True),
    )
    job = {"id": 7, "title": "T", "body": "B", "attempt_count": 1, "content_hash": "h"}
    client = _openai_client(handler)
    delay = asyncio.run(CW.process_categorization_job(
        job, categorizer=lambda t, b: jev.categorize(t, b, client=client)
    ))
    assert captured["pause_provider"] is True
    assert captured["preserve_attempt_budget"] is True
    assert captured["retry_after_seconds"] == 900.0
    assert delay == 900.0
    assert "marked_failed" not in captured


def test_worker_marks_failed_on_400_without_pause(monkeypatch, _taxonomy):
    def handler(request):
        return httpx.Response(400, json={"error": "bad request"})

    monkeypatch.setenv("CATEGORIZATION_BACKEND", "openai-compat")
    monkeypatch.setenv("VAULT_LLM_BASE_URL", "http://lite.test/v1")
    captured = {}
    monkeypatch.setattr(
        CW, "_requeue_transient_failure",
        lambda *a, **k: captured.update(requeued=True),
    )
    monkeypatch.setattr(
        CW, "_mark_failed",
        lambda *a, **k: captured.update(marked_failed=True),
    )
    job = {"id": 7, "title": "T", "body": "B", "attempt_count": 1, "content_hash": "h"}
    client = _openai_client(handler)
    asyncio.run(CW.process_categorization_job(
        job, categorizer=lambda t, b: jev.categorize(t, b, client=client)
    ))
    assert captured.get("marked_failed") is True
    assert "requeued" not in captured


# --- H3: shared backend-aware readiness predicate ---

def test_categorization_enabled_shared_predicate(monkeypatch):
    from brain.workers import ingest_worker as IW

    monkeypatch.setenv("CATEGORIZATION_ENABLED", "1")
    monkeypatch.setenv("CATEGORIZATION_BACKEND", "openai-compat")
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    assert CW.categorization_enabled() is True
    assert IW._async_categorization_enabled() is True

    monkeypatch.setenv("CATEGORIZATION_BACKEND", "jev")
    assert CW.categorization_enabled() is False
    assert IW._async_categorization_enabled() is False

    monkeypatch.setenv("JEV_API_KEY", "jev-key-123")
    monkeypatch.setenv("JEV_REMOTE_ENABLED", "0")
    assert CW.categorization_enabled() is False
    assert IW._async_categorization_enabled() is False

    monkeypatch.setenv("JEV_REMOTE_ENABLED", "1")
    assert CW.categorization_enabled() is True
    assert IW._async_categorization_enabled() is True


def test_ingest_enqueues_openai_compat_without_jev_key(monkeypatch):
    from brain.workers import ingest_worker as IW

    monkeypatch.setenv("CATEGORIZATION_ENABLED", "1")
    monkeypatch.setenv("CATEGORIZATION_BACKEND", "openai-compat")
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    monkeypatch.setattr(IW, "classify", lambda content, metadata=None: C.ClassificationResult(
        primary_tag="kind:lesson", confidence=0.9, backend="openai-compat"))
    monkeypatch.setattr(IW, "score_salience", lambda *a, **k: C.SalienceResult(strength=5.0))
    captured = []
    monkeypatch.setattr(IW, "_create_note", lambda **kw: captured.append(kw))
    asyncio.run(IW.process_artifact({
        "type": "insight",
        "content": "A durable captured insight about lessons",
        "source_url": None,
        "metadata": '{"author":"codex"}',
    }))
    assert captured and captured[0]["enqueue_categorization"] is True


def test_e2e_openai_compat_without_jev_key_enqueued_and_processed(
    monkeypatch, tmp_path, _taxonomy
):
    from brain import database as DB
    from brain.workers import ingest_worker as IW

    db_path = tmp_path / "brain.db"
    conn = _sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE notes (
            id TEXT PRIMARY KEY, title TEXT, category TEXT, body TEXT,
            tags TEXT, strength REAL, is_cluster INTEGER NOT NULL DEFAULT 0,
            created_at TEXT, updated_at TEXT, provenance TEXT,
            source_url TEXT, valid_until TEXT
        );
        CREATE TABLE chunks (note_id TEXT, title TEXT, body TEXT, tags TEXT);
        CREATE TABLE vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding TEXT);
        CREATE TABLE links (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id TEXT, target_id TEXT, relation TEXT,
            base_strength REAL, effective_strength REAL, provenance TEXT,
            evidence_json TEXT, created_at TEXT, created_by_run_id TEXT,
            UNIQUE(source_id, target_id, relation)
        );
        CREATE TABLE categorization_jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, note_id TEXT NOT NULL,
            content_hash TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
            primary_tag TEXT, category TEXT, secondary_tags TEXT DEFAULT '[]',
            confidence REAL, provider TEXT, raw_response TEXT, error TEXT,
            attempt_count INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL, processing_started_at TEXT,
            completed_at TEXT, next_eligible_at TEXT,
            last_attempt_no INTEGER NOT NULL DEFAULT 0,
            baseline_category TEXT NOT NULL DEFAULT 'unsorted',
            UNIQUE(note_id, content_hash)
        );
        CREATE TABLE categorization_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, job_id INTEGER NOT NULL,
            attempt_no INTEGER NOT NULL, status TEXT NOT NULL, provider TEXT,
            raw_response TEXT, error TEXT, started_at TEXT NOT NULL,
            finished_at TEXT, UNIQUE(job_id, attempt_no)
        );
        CREATE TABLE categorization_provider_state (
            provider TEXT PRIMARY KEY, not_before TEXT, updated_at TEXT NOT NULL
        );
        """
    )
    now = "2026-09-18T00:00:00+00:00"
    conn.execute(
        "INSERT INTO notes (id,title,category,body,tags,strength,created_at,updated_at) "
        "VALUES (?,?,?,?,?,?,?,?)",
        ("n1", "Resolved bug", "unsorted", "The root cause was fixed.",
         '["kind:unsorted"]', 4.0, now, now),
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr(DB, "DB_PATH", db_path)
    DB._invalidate_connection()
    try:
        monkeypatch.setenv("CATEGORIZATION_ENABLED", "1")
        monkeypatch.setenv("CATEGORIZATION_BACKEND", "openai-compat")
        monkeypatch.setenv("VAULT_LLM_BASE_URL", "http://lite.test/v1")
        monkeypatch.delenv("JEV_API_KEY", raising=False)
        assert IW._async_categorization_enabled() is True
        assert CW.categorization_enabled() is True

        with DB.transaction() as tx:
            job_id = CW.enqueue_categorization(
                tx, note_id="n1", title="Resolved bug",
                body="The root cause was fixed.", now=now,
            )
        assert job_id is not None

        def handler(request):
            return httpx.Response(200, json={
                "choices": [{"message": {"content": '{"choice": "lesson", "confidence": 0.9}'}}]
            })

        client = _openai_client(handler)
        job = CW._claim_next_job()
        assert job is not None
        assert job["id"] == job_id
        asyncio.run(CW.process_categorization_job(
            job, categorizer=lambda t, b: jev.categorize(t, b, client=client)
        ))
        row = DB.read_query(
            "SELECT status, category, provider FROM categorization_jobs WHERE id = ?",
            (job_id,),
        )[0]
        assert row["status"] == "completed"
        assert row["category"] == "lesson"
        note = DB.read_query("SELECT category FROM notes WHERE id = 'n1'")[0]
        assert note["category"] == "lesson"
        attempt = DB.read_query(
            "SELECT provider FROM categorization_attempts WHERE job_id = ?", (job_id,)
        )[0]
        assert attempt["provider"].startswith("openai-compat")
    finally:
        DB._invalidate_connection()


# --- H4: privacy fail-closed alias defaults ---

@pytest.mark.parametrize("alias,exp_prefix", [
    ("ollama", "http://127.0.0.1:11434/v1"),
    ("lmstudio", "http://127.0.0.1:1234/v1"),
])
def test_local_aliases_default_localhost_without_openai_key(monkeypatch, alias, exp_prefix):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "local verdict"}}]
        })

    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret-should-not-leak")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    text, _label = llm_provider.complete_text("hi", backend=alias, client=client)
    assert text == "local verdict"
    assert seen["url"].startswith(exp_prefix + "/chat/completions")
    assert "api.openai.com" not in seen["url"]
    assert seen["auth"] is None


def test_openrouter_default_never_uses_openai(monkeypatch):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "or verdict"}}]
        })

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret-999aaaa")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret-111bbbb")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    text, _label = llm_provider.complete_text("hi", backend="openrouter", client=client)
    assert text == "or verdict"
    assert seen["url"].startswith("https://openrouter.ai/api/v1/chat/completions")
    assert "api.openai.com" not in seen["url"]
    assert seen["auth"] == "Bearer or-secret-999aaaa"


@pytest.mark.parametrize("alias", ["local", "litellm"])
def test_local_and_litellm_require_explicit_base_url(monkeypatch, alias):
    called = {"hit": False}

    def handler(request):
        called["hit"] = True
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "should not happen"}}]
        })

    monkeypatch.setenv("OPENAI_BASE_URL", "http://should-not-be-used.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret-111bbbb")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderInvocationError, match="VAULT_LLM_BASE_URL is required"):
        llm_provider.complete_text("hi", backend=alias, client=client)
    assert called["hit"] is False


def test_openai_compat_without_base_url_fails_closed(monkeypatch):
    called = {"hit": False}

    def handler(request):
        called["hit"] = True
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "should not happen"}}]
        })

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderInvocationError, match="VAULT_LLM_BASE_URL is required"):
        llm_provider.complete_text("hi", backend="openai-compat", client=client)
    assert called["hit"] is False


def test_openai_compat_may_use_openai_base_url_env(monkeypatch):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "lite verdict"}}]
        })

    monkeypatch.setenv("OPENAI_BASE_URL", "http://lite.test/v1")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    text, _label = llm_provider.complete_text("hi", backend="openai-compat", client=client)
    assert text == "lite verdict"
    assert seen["url"] == "http://lite.test/v1/chat/completions"


def test_openai_alias_defaults_to_openai(monkeypatch):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "openai verdict"}}]
        })

    client = httpx.Client(transport=httpx.MockTransport(handler))
    text, _label = llm_provider.complete_text("hi", backend="openai", client=client)
    assert text == "openai verdict"
    assert seen["url"] == "https://api.openai.com/v1/chat/completions"


# --- H5/M9: rejected fallback verdicts never become accepted ---

def _dispatch_complete(mapping):
    def fake(prompt, *, backend=None, **kwargs):
        outcome = mapping[backend]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome, backend

    return fake


def test_codex_error_verdict_plus_gemini_failure_is_rejected(monkeypatch, _taxonomy, _prompts):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "codex")
    monkeypatch.setenv("VAULT_LLM_FALLBACKS", "gemini")
    monkeypatch.setattr(llm_provider, "complete_text", _dispatch_complete({
        "codex": '{"error": "boom", "primary_tag": "kind:lesson", "confidence": 0.9}',
        "gemini": ProviderInvocationError("gemini down"),
    }))
    result = C.classify("body", {})
    assert result.accepted is False
    assert result.backend == "codex"
    assert result.confidence == 0.0
    assert result.primary_tag is None
    assert result.infra_failed is False


def test_nan_confidence_plus_gemini_failure_is_rejected(monkeypatch, _taxonomy, _prompts):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "codex")
    monkeypatch.setenv("VAULT_LLM_FALLBACKS", "gemini")
    monkeypatch.setattr(llm_provider, "complete_text", _dispatch_complete({
        "codex": '{"primary_tag": "kind:lesson", "confidence": "NaN"}',
        "gemini": ProviderInvocationError("gemini down"),
    }))
    result = C.classify("body", {})
    assert result.accepted is False
    assert result.backend == "codex"
    assert result.confidence == 0.0


def test_all_infra_failures_report_infra_failed(monkeypatch, _taxonomy, _prompts):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "codex")
    monkeypatch.setenv("VAULT_LLM_FALLBACKS", "gemini")
    monkeypatch.setattr(llm_provider, "complete_text", _dispatch_complete({
        "codex": ProviderInvocationError("codex down"),
        "gemini": ProviderInvocationError("gemini down"),
    }))
    result = C.classify("body", {})
    assert result.infra_failed is True
    assert result.backend == "gemini"
    assert result.accepted is False


def test_nan_strength_is_not_max_salience(monkeypatch, _taxonomy, _prompts):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "codex")
    monkeypatch.setenv("VAULT_LLM_FALLBACKS", "gemini")
    monkeypatch.setattr(llm_provider, "complete_text", _dispatch_complete({
        "codex": '{"strength": "NaN"}',
        "gemini": ProviderInvocationError("gemini down"),
    }))
    result = C.score_salience("body", {}, "kind:lesson")
    assert result.scored is False
    assert result.strength == 3.0
    assert result.backend == "codex"


def test_invalid_tag_triggers_fallback(monkeypatch, _taxonomy, _prompts):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "codex")
    monkeypatch.setenv("VAULT_LLM_FALLBACKS", "gemini")
    monkeypatch.setattr(llm_provider, "complete_text", _dispatch_complete({
        "codex": '{"primary_tag": "kind:bogus", "confidence": 0.9}',
        "gemini": _VERDICT,
    }))
    result = C.classify("body", {})
    assert result.backend == "gemini"
    assert result.accepted is True


def test_list_tag_triggers_fallback_without_crash(monkeypatch, _taxonomy, _prompts):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "codex")
    monkeypatch.setenv("VAULT_LLM_FALLBACKS", "gemini")
    monkeypatch.setattr(llm_provider, "complete_text", _dispatch_complete({
        "codex": '{"primary_tag": ["kind:lesson"], "confidence": 0.9}',
        "gemini": _VERDICT,
    }))
    result = C.classify("body", {})
    assert result.backend == "gemini"
    assert result.accepted is True
    assert C._looks_like_a_verdict('{"primary_tag": "kind:bogus", "confidence": 0.9}', "classify") is False
    assert C._looks_like_a_verdict('{"primary_tag": ["kind:lesson"], "confidence": 0.9}', "classify") is False


def test_rejected_output_logged_redacted(monkeypatch, _taxonomy, _prompts, caplog):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "codex")
    monkeypatch.setenv("VAULT_LLM_FALLBACKS", "gemini")
    secret = "sk-ant-LOGLEAKFAKE12345"
    monkeypatch.setattr(llm_provider, "complete_text", _dispatch_complete({
        "codex": '{"error": "' + secret + '", "confidence": 0.9}',
        "gemini": _VERDICT,
    }))
    with caplog.at_level(_logging.WARNING, logger="classification"):
        result = C.classify("body", {})
    assert result.backend == "gemini"
    assert secret not in caplog.text
    assert "[REDACTED]" in caplog.text


# --- M8: fallback chain validation + local-agents anywhere ---

def test_resolve_chain_unknown_primary_rejected():
    with pytest.raises(ProviderInvocationError):
        llm_provider.resolve_fallback_chain("carrier-pigeon")


def test_resolve_chain_local_agents_anywhere_unknown_fallback_filtered(monkeypatch):
    monkeypatch.setenv("VAULT_LLM_FALLBACKS", "bogus-backend,local-agents,claude")
    assert llm_provider.resolve_fallback_chain("openai-compat") == [
        "openai-compat", "local-agents", "claude",
    ]


def test_classify_local_agents_mid_chain(monkeypatch, _taxonomy, _prompts):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "openai-compat")
    monkeypatch.setenv("VAULT_LLM_FALLBACKS", "local-agents,claude")
    monkeypatch.setattr(llm_provider, "complete_text", _dispatch_complete({
        "openai-compat": ProviderInvocationError("primary down"),
        "claude": _VERDICT,
    }))
    monkeypatch.setattr(
        C, "_local_agents_classify_raw",
        lambda content, metadata, taxonomy: {
            "primary_tag": "kind:lesson", "confidence": 0.9,
        },
    )
    result = C.classify("body", {})
    assert result.backend == "local-agents"
    assert result.accepted is True


# --- M1: CLAUDE_LESSONS_SUBPROCESS on every subprocess ---

@pytest.mark.parametrize("backend,env_json", [
    ("claude", None),
    ("codex", None),
    ("gemini", None),
    ("grok", None),
    ("command", '["my-agent"]'),
])
def test_every_subprocess_sets_lessons_marker(monkeypatch, backend, env_json):
    calls = []
    monkeypatch.setattr(llm_provider.subprocess, "run", _fake_run(calls, stdout="ok"))
    if env_json:
        monkeypatch.setenv("VAULT_LLM_COMMAND_JSON", env_json)
    llm_provider.complete_text("p", backend=backend)
    assert calls[0][1]["env"]["CLAUDE_LESSONS_SUBPROCESS"] == "1"


def test_legacy_run_grok_sets_lessons_marker(monkeypatch):
    calls = []
    monkeypatch.setattr(C.subprocess, "run", _fake_run(calls, stdout="ok"))
    assert C._run_grok("p") == "ok"
    assert calls[0][1]["env"]["CLAUDE_LESSONS_SUBPROCESS"] == "1"


# --- M2: VAULT_LLM_COMMAND_JSON validation ---

@pytest.mark.parametrize("argv", [
    [""],
    ["   "],
    ["./foo"],
    ["../foo"],
    ["sub/dir/foo"],
    ["foo\x00bar"],
    ["foo\nbar"],
    ["foo\rbar"],
    ["foo", "bad\x01arg"],
])
def test_command_backend_rejects_unsafe_executables(monkeypatch, argv):
    monkeypatch.setenv("VAULT_LLM_COMMAND_JSON", json.dumps(argv))
    with pytest.raises(ProviderInvocationError):
        llm_provider.complete_text("p", backend="command")


def test_command_backend_allows_absolute_path(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_provider.subprocess, "run", _fake_run(calls, stdout="ok"))
    absolute = _sys.executable
    monkeypatch.setenv("VAULT_LLM_COMMAND_JSON", json.dumps([absolute, "--x"]))
    text, label = llm_provider.complete_text("p", backend="command")
    assert (text, label) == ("ok", "command")
    assert calls[0][0][0] == absolute


# --- M3: timeout bounds ---

@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), True])
def test_explicit_timeout_rejected(monkeypatch, bad):
    monkeypatch.setattr(llm_provider.subprocess, "run", _fake_run([], stdout="ok"))
    with pytest.raises(ProviderInvocationError):
        llm_provider.complete_text("p", backend="codex", timeout=bad)


@pytest.mark.parametrize("raw", ["not-a-number", "0", "-5", "nan", "inf"])
def test_env_timeout_rejected(monkeypatch, raw):
    monkeypatch.setattr(llm_provider.subprocess, "run", _fake_run([], stdout="ok"))
    monkeypatch.setenv("VAULT_LLM_TIMEOUT_SECONDS", raw)
    with pytest.raises(ProviderInvocationError):
        llm_provider.complete_text("p", backend="codex")


def test_timeout_bounded_to_range(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_provider.subprocess, "run", _fake_run(calls, stdout="ok"))
    llm_provider.complete_text("p", backend="codex", timeout=99999.0)
    assert calls[-1][1]["timeout"] == 600.0
    llm_provider.complete_text("p", backend="codex", timeout=0.5)
    assert calls[-1][1]["timeout"] == 1.0


# --- M4: strict HTTP response content shapes ---

@pytest.mark.parametrize("payload", [
    {},
    {"choices": []},
    {"choices": [{"message": {"content": None}}]},
    {"choices": [{"message": {}}]},
    {"choices": [{"message": {"content": "   "}}]},
    {"choices": [{"message": {"content": [{"type": "text", "text": 123}]}}]},
    {"choices": ["not-a-dict"]},
])
def test_openai_compat_rejects_missing_or_nonstring_content(monkeypatch, payload):
    monkeypatch.setenv("VAULT_LLM_BASE_URL", "http://lite.test/v1")
    client = _openai_client(lambda request: httpx.Response(200, json=payload))
    with pytest.raises(ProviderInvocationError):
        llm_provider.complete_text("hi", backend="openai-compat", client=client)


@pytest.mark.parametrize("payload", [
    {},
    {"content": None},
    {"content": []},
    {"content": "   "},
    {"content": [{"type": "text", "text": None}]},
    {"content": [{"type": "tool_use", "text": "ignored"}]},
])
def test_anthropic_rejects_missing_or_nonstring_content(monkeypatch, payload):
    client = _openai_client(lambda request: httpx.Response(200, json=payload))
    with pytest.raises(ProviderInvocationError):
        llm_provider.complete_text("hi", backend="anthropic", client=client)


def test_anthropic_string_content_accepted():
    client = _openai_client(
        lambda request: httpx.Response(200, json={"content": "plain text"})
    )
    assert llm_provider.complete_text("hi", backend="anthropic", client=client) == (
        "plain text", "anthropic",
    )


# --- M5: strict non-Jev JSON parsing ---

def test_categorize_accepts_single_fenced_object(monkeypatch, _taxonomy):
    content = '```json\n{"choice": "lesson", "confidence": 0.9}\n```'

    def handler(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content}}]
        })

    monkeypatch.setenv("CATEGORIZATION_BACKEND", "openai-compat")
    monkeypatch.setenv("VAULT_LLM_BASE_URL", "http://lite.test/v1")
    decision = jev.categorize("T", "B", client=_openai_client(handler))
    assert decision.choice == "lesson"


@pytest.mark.parametrize("content", [
    'prefix {"choice": "lesson", "confidence": 0.9}',
    '[{"choice": "lesson", "confidence": 0.9}]',
    '{"choice": "lesson", "confidence": 0.9} {"choice": "solution", "confidence": 0.8}',
    '{"choice": "lesson", "confidence": 0.9} trailing',
    '```json {"choice": "lesson", "confidence": 0.9} ``` extra',
])
def test_categorize_rejects_loose_or_multiple_json(monkeypatch, _taxonomy, content):
    def handler(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content}}]
        })

    monkeypatch.setenv("CATEGORIZATION_BACKEND", "openai-compat")
    monkeypatch.setenv("VAULT_LLM_BASE_URL", "http://lite.test/v1")
    with pytest.raises(jev.JevError):
        jev.categorize("T", "B", client=_openai_client(handler))


# --- H6/M6/M7: toolbox scanner sanitization, nested ids, per-file isolation ---

def _toolbox_insert_params(writes, tool_id):
    for sql, params in writes:
        if "INSERT INTO toolbox" in sql and params and params[0] == tool_id:
            return params
    return None


def test_toolbox_hook_command_never_stores_secrets(monkeypatch, tmp_path):
    writes = _capture_toolbox(monkeypatch, tmp_path)
    secret = "hook-token-secret-12345"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({
        "hooks": {"SessionStart": [{"matcher": "all", "hooks": [{
            "command": (
                f'FOO=bar node "C:/tools/vault-stuck-detector.js" '
                f'--token={secret} https://user:passw0rdvalue@h.test/x '
                f'Bearer bearertokenvalue999'
            ),
        }]}]}
    }))
    monkeypatch.setattr(TS, "SETTINGS_FILE", settings)
    asyncio.run(TS.full_scan())
    params = _toolbox_insert_params(writes, "hook:SessionStart:0")
    assert params is not None
    stored = " ".join(str(p) for p in params)
    assert secret not in stored
    assert "passw0rdvalue" not in stored
    assert "bearertokenvalue999" not in stored
    assert "FOO=bar" not in stored
    # usage_pattern is params[3]: only safe executable + script basename
    assert params[3] == "node vault-stuck-detector.js"


def test_toolbox_rule_lines_redacted_before_storage(monkeypatch, tmp_path):
    writes = _capture_toolbox(monkeypatch, tmp_path)
    claude_md = tmp_path / "CLAUDE.md"
    claude_md.write_text(
        "Always use the vault instead of grep sk-ant-FAKEFAKEFAKE12345 "
        "Bearer bearertokenvalue999 https://user:passw0rdvalue@h.test\n"
    )
    monkeypatch.setattr(TS, "CLAUDE_MD", claude_md)
    asyncio.run(TS.full_scan())
    params = _toolbox_insert_params(writes, "setting:claude_md_rule_0")
    assert params is not None
    stored = " ".join(str(p) for p in params)
    assert "sk-ant-FAKEFAKEFAKE12345" not in stored
    assert "bearertokenvalue999" not in stored
    assert "passw0rdvalue" not in stored
    assert "[REDACTED]" in stored


def test_toolbox_nested_hooks_get_distinct_ids(monkeypatch, tmp_path):
    writes = _capture_toolbox(monkeypatch, tmp_path)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({
        "hooks": {"SessionStart": [{"hooks": [
            {"command": "node first.js"},
            {"command": "node second.js"},
        ]}]}
    }))
    monkeypatch.setattr(TS, "SETTINGS_FILE", settings)
    asyncio.run(TS.full_scan())
    ids = _inserted_ids(writes)
    assert "hook:SessionStart:0" in ids
    assert "hook:SessionStart:0:1" in ids


def test_toolbox_corrupt_settings_does_not_abort_scan(monkeypatch, tmp_path):
    writes = _capture_toolbox(monkeypatch, tmp_path)
    settings = tmp_path / "settings.json"
    settings.write_text("{not json at all")
    codex_hooks = tmp_path / "codex-hooks.json"
    codex_hooks.write_text(json.dumps({
        "hooks": {"BeforeTool": [{"hooks": [{"command": "codex-cmd"}]}]}
    }))
    monkeypatch.setattr(TS, "SETTINGS_FILE", settings)
    monkeypatch.setattr(TS, "CODEX_HOOKS_FILE", codex_hooks)
    asyncio.run(TS.full_scan())
    assert "hook:codex:BeforeTool:0" in _inserted_ids(writes)


def test_toolbox_malformed_settings_shapes_do_not_crash(monkeypatch, tmp_path):
    writes = _capture_toolbox(monkeypatch, tmp_path)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({
        "enabledPlugins": ["not-a-dict"],
        "disabledMcpjsonServers": "not-a-list",
        "hooks": {"SessionStart": "not-a-list"},
    }))
    monkeypatch.setattr(TS, "SETTINGS_FILE", settings)
    asyncio.run(TS.full_scan())
    assert _inserted_ids(writes) == []

    settings.write_text(json.dumps(["a", "list", "settings"]))
    asyncio.run(TS.full_scan())
    assert _inserted_ids(writes) == []


def test_toolbox_unreadable_rule_file_skipped(monkeypatch, tmp_path):
    writes = _capture_toolbox(monkeypatch, tmp_path)
    claude_md = tmp_path / "CLAUDE.md"
    claude_md.write_bytes(b"\xff\xfe\x00binary\x80\x81")
    monkeypatch.setattr(TS, "CLAUDE_MD", claude_md)
    asyncio.run(TS.full_scan())
    assert _inserted_ids(writes) == []


# --- M10: self-host compose env passthrough ---

def test_selfhost_compose_passes_provider_env_vars():
    compose = (
        _Path(__file__).resolve().parent.parent
        / "selfhost" / "docker-compose.selfhost.yml"
    )
    text = compose.read_text(encoding="utf-8")
    for var in [
        "INGEST_CLASSIFY_BACKEND", "VAULT_LLM_BACKEND", "VAULT_LLM_FALLBACKS",
        "VAULT_LLM_BASE_URL", "VAULT_LLM_MODEL", "VAULT_LLM_API_KEY",
        "OPENROUTER_BASE_URL", "OPENROUTER_API_KEY",
        "VAULT_LLM_TIMEOUT_SECONDS", "VAULT_LLM_COMMAND_JSON",
        "CATEGORIZATION_ENABLED", "CATEGORIZATION_BACKEND",
        "JEV_REMOTE_ENABLED", "JEV_API_KEY",
    ]:
        assert f"{var}: ${{{var}:-}}" in text, var


# --- M11: provider attribution follows configured backend ---

def test_current_provider_and_pause_isolation_per_backend(monkeypatch):
    assert CW._current_provider() == "jev"
    monkeypatch.setenv("CATEGORIZATION_BACKEND", "openai-compat")
    assert CW._current_provider() == "openai-compat"

    conn = _sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE categorization_provider_state "
        "(provider TEXT PRIMARY KEY, not_before TEXT, updated_at TEXT NOT NULL)"
    )
    from datetime import datetime, timezone

    CW._persist_provider_pause(conn, 60.0, datetime.now(timezone.utc))
    rows = conn.execute("SELECT provider FROM categorization_provider_state").fetchall()
    assert rows == [("openai-compat",)]

    monkeypatch.setenv("CATEGORIZATION_BACKEND", "jev")
    CW._persist_provider_pause(conn, 60.0, datetime.now(timezone.utc))
    rows = conn.execute(
        "SELECT provider FROM categorization_provider_state ORDER BY provider"
    ).fetchall()
    assert rows == [("jev",), ("openai-compat",)]


# --- Redaction and fallback regressions ---

def test_recheck_h1_request_id_redacted_before_truncation_and_userinfo_variants():
    secret = "X" * 30 + "UNIQUE_SECRET_TOKEN_999"
    resp = httpx.Response(200, headers={"x-request-id": ("A" * 185) + secret})
    rid = jev._request_id(resp, secret)
    assert rid is not None
    assert "UNIQUE_SECRET" not in rid
    assert "X" * 10 not in rid
    assert "[REDACTED]" in rid

    redacted = llm_provider.redact_secrets(
        "https://onlytoken@host.test/a https://:emptypass@host.test/b --token myunconfiguredtok"
    )
    assert "onlytoken" not in redacted
    assert "emptypass" not in redacted
    assert "myunconfiguredtok" not in redacted


def test_recheck_h4_ollama_alias_preserved_and_loopback_never_gets_openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-unrelated-999")
    assert llm_provider.resolve_fallback_chain("ollama") == ["ollama"]
    url, key = llm_provider._openai_compat_endpoint("ollama")
    assert url == "http://127.0.0.1:11434/v1"
    assert key == ""

    monkeypatch.setenv("VAULT_LLM_BASE_URL", "http://127.0.0.1:4000/v1")
    url2, key2 = llm_provider._openai_compat_endpoint("openai-compat")
    assert url2 == "http://127.0.0.1:4000/v1"
    assert key2 == ""


def test_recheck_h5_combined_nan_strength_not_promoted_to_accepted(monkeypatch, _taxonomy):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "codex")
    monkeypatch.setenv("VAULT_LLM_FALLBACKS", "gemini")

    def fake_complete(prompt, *, backend=None, timeout=None, client=None):
        if backend == "codex":
            return (
                json.dumps({
                    "primary_tag": "kind:lesson",
                    "confidence": 0.9,
                    "strength": "NaN",
                    "rationale": "bad salience",
                }),
                "codex",
            )
        raise ProviderInvocationError("gemini down")

    monkeypatch.setattr(llm_provider, "complete_text", fake_complete)
    cls, sal = C.classify_and_score("some content")
    assert cls.accepted is False
    assert cls.confidence == 0.0
    assert cls.backend == "codex"
    assert sal.scored is False


def test_recheck_h6_quoted_shell_js_and_cli_token_flag_sanitized(monkeypatch, tmp_path):
    writes = _capture_toolbox(monkeypatch, tmp_path)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({
        "hooks": {"SessionStart": [{"hooks": [{
            "command": 'bash -c "curl --token mysecret123 && node app.js"',
        }]}]}
    }))
    claude_md = tmp_path / "CLAUDE.md"
    claude_md.write_text("Always use --token supersecret999 instead of manual curl\n")
    monkeypatch.setattr(TS, "SETTINGS_FILE", settings)
    monkeypatch.setattr(TS, "CLAUDE_MD", claude_md)
    asyncio.run(TS.full_scan())
    hook_params = _toolbox_insert_params(writes, "hook:SessionStart:0")
    rule_params = _toolbox_insert_params(writes, "setting:claude_md_rule_0")
    assert hook_params is not None and "mysecret123" not in " ".join(str(p) for p in hook_params)
    assert hook_params[3] == "bash"
    assert rule_params is not None and "supersecret999" not in " ".join(str(p) for p in rule_params)


@pytest.mark.parametrize("bad_exe", ["C:relative.exe", r"\relative.exe", "./rel.sh", "../up.sh"])
def test_recheck_m2_rejects_drive_relative_and_root_relative_executables(monkeypatch, bad_exe):
    monkeypatch.setenv("VAULT_LLM_COMMAND_JSON", json.dumps([bad_exe]))
    with pytest.raises(ProviderInvocationError):
        llm_provider._parse_command_argv()


# ---------------------------------------------------------------------------
# Backend compatibility checks
# ---------------------------------------------------------------------------

def test_boolean_confidence_and_strength_trigger_fallback(monkeypatch, _taxonomy, _prompts):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "codex")
    monkeypatch.setenv("VAULT_LLM_FALLBACKS", "gemini")

    assert C._looks_like_a_verdict(
        json.dumps({"primary_tag": "kind:lesson", "confidence": True}), "classify"
    ) is False
    assert C._looks_like_a_verdict(
        json.dumps({"strength": True}), "salience"
    ) is False
    assert C._looks_like_a_verdict(
        json.dumps({"primary_tag": "kind:lesson", "confidence": 0.9, "strength": False}), "combined"
    ) is False

    calls = []

    def fake_complete(prompt, *, backend=None, timeout=None, client=None):
        calls.append(backend)
        if backend == "codex":
            return json.dumps({"primary_tag": "kind:lesson", "confidence": True}), "codex"
        return json.dumps({"primary_tag": "kind:lesson", "confidence": 0.9}), "gemini"

    monkeypatch.setattr(llm_provider, "complete_text", fake_complete)
    res = C.classify("content")
    assert calls == ["codex", "gemini"]
    assert res.accepted is True
    assert res.backend == "gemini"


def test_non_string_hub_id_triggers_fallback_and_never_raises(monkeypatch, _taxonomy, _prompts):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "codex")
    monkeypatch.setenv("VAULT_LLM_FALLBACKS", "gemini")

    bad_verdict = json.dumps({
        "primary_tag": "kind:lesson",
        "confidence": 0.9,
        "strength": 5.0,
        "hub_id": ["not", "a", "string"],
        "secondary_tags": "not-a-list",
    })
    assert C._looks_like_a_verdict(bad_verdict, "classify") is False
    assert C._looks_like_a_verdict(bad_verdict, "combined") is False

    # When fallback succeeds, valid backend wins.
    def fake_with_fallback(prompt, *, backend=None, timeout=None, client=None):
        if backend == "codex":
            return bad_verdict, "codex"
        return json.dumps({"primary_tag": "kind:lesson", "confidence": 0.85, "strength": 6.0}), "gemini"

    monkeypatch.setattr(llm_provider, "complete_text", fake_with_fallback)
    res = C.classify("content")
    assert res.backend == "gemini"
    assert res.accepted is True

    # Even when all fallbacks fail, malformed hub_id never raises TypeError.
    def fake_all_bad(prompt, *, backend=None, timeout=None, client=None):
        if backend == "codex":
            return bad_verdict, "codex"
        raise ProviderInvocationError("gemini unavailable")

    monkeypatch.setattr(llm_provider, "complete_text", fake_all_bad)
    res2 = C.classify("content")
    assert res2.hub_id is None
    cls2, sal2 = C.classify_and_score("content")
    assert cls2.hub_id is None
    assert sal2.scored is True


def test_toolbox_scans_gemini_settings_json_hooks_only(monkeypatch, tmp_path):
    writes = _capture_toolbox(monkeypatch, tmp_path)
    gemini_settings = tmp_path / "gemini-settings.json"
    gemini_settings.write_text(json.dumps({
        "theme": "dark",
        "unrelatedList": [{"command": "should-not-be-cataloged"}],
        "hooks": {
            "AfterTool": [{"matcher": "*", "hooks": [{"command": "node validate.js"}]}]
        },
    }))
    gemini_hooks = tmp_path / "gemini-hooks.json"
    gemini_hooks.write_text(json.dumps({
        "AfterTool": [{"command": "node audit.js"}]
    }))
    monkeypatch.setattr(TS, "GEMINI_SETTINGS_FILE", gemini_settings)
    monkeypatch.setattr(TS, "GEMINI_HOOKS_FILE", gemini_hooks)
    asyncio.run(TS.full_scan())
    ids = _inserted_ids(writes)
    assert "hook:gemini:settings:AfterTool:0" in ids
    assert "hook:gemini:AfterTool:0" in ids
    assert all("unrelatedList" not in i for i in ids)


def test_dockerfile_includes_taxonomy_and_prompts():
    from pathlib import Path
    repo_root = Path(__file__).resolve().parents[1]
    dockerfile = (repo_root / "brain" / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY docs/taxonomy.yaml /app/docs/taxonomy.yaml" in dockerfile
    assert "COPY scripts/prompts/ /app/scripts/prompts/" in dockerfile


def test_authenticated_loopback_openai_base_url_keeps_openai_key(monkeypatch):
    # Explicit OPENAI_BASE_URL + OPENAI_API_KEY pairing works on loopback gateways.
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:4000/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-gateway-loopback-key")
    url, key = llm_provider._openai_compat_endpoint("openai-compat")
    assert url == "http://localhost:4000/v1"
    assert key == "sk-gateway-loopback-key"

    # VAULT_LLM_API_KEY still takes precedence over OPENAI_API_KEY.
    monkeypatch.setenv("VAULT_LLM_API_KEY", "sk-vault-override")
    url2, key2 = llm_provider._openai_compat_endpoint("openai-compat")
    assert url2 == "http://localhost:4000/v1"
    assert key2 == "sk-vault-override"

    # VAULT_LLM_BASE_URL on loopback still never borrows an unrelated OPENAI_API_KEY.
    monkeypatch.delenv("VAULT_LLM_API_KEY")
    monkeypatch.setenv("VAULT_LLM_BASE_URL", "http://127.0.0.1:4000/v1")
    url3, key3 = llm_provider._openai_compat_endpoint("openai-compat")
    assert url3 == "http://127.0.0.1:4000/v1"
    assert key3 == ""


def test_openrouter_fallback_never_sends_key_to_foreign_primary(monkeypatch, _taxonomy, _prompts):
    # Fallback openrouter stays isolated even when CATEGORIZATION_BACKEND=openrouter.
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "openai-compat")
    monkeypatch.setenv("VAULT_LLM_FALLBACKS", "openrouter")
    monkeypatch.setenv("CATEGORIZATION_BACKEND", "openrouter")
    monkeypatch.setenv("VAULT_LLM_BASE_URL", "https://primary.example/v1")
    monkeypatch.setenv("VAULT_LLM_API_KEY", "sk-primary-only")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret-fallback")

    seen: list[tuple[str, str | None]] = []

    def handler(request):
        seen.append((str(request.url), request.headers.get("authorization")))
        if "primary.example" in str(request.url):
            return httpx.Response(503, text="primary down")
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"primary_tag": "kind:lesson", "confidence": 0.9}'}}]
        })

    real_complete = llm_provider.complete_text
    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        llm_provider,
        "complete_text",
        lambda prompt, *, backend=None, timeout=None, client=client: real_complete(
            prompt, backend=backend, timeout=timeout, client=client
        ),
    )
    res = C.classify("content")
    assert res.accepted is True
    assert res.backend == "openai-compat"
    assert seen == [
        ("https://primary.example/v1/chat/completions", "Bearer sk-primary-only"),
        ("https://openrouter.ai/api/v1/chat/completions", "Bearer sk-or-secret-fallback"),
    ]

    # Even if OPENROUTER_API_KEY is unset, fallback never sends primary VAULT_LLM_API_KEY.
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with llm_provider.fallback_invocation(True):
        url2, key2 = llm_provider._openai_compat_endpoint("openrouter")
    assert url2 == "https://openrouter.ai/api/v1"
    assert key2 == ""

    # OPENROUTER_BASE_URL never receives primary VAULT_LLM_API_KEY even when VAULT_LLM_BASE_URL is unset.
    monkeypatch.delenv("VAULT_LLM_BASE_URL")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://or-gateway.example/v1")
    monkeypatch.setenv("VAULT_LLM_API_KEY", "sk-primary-only")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-gw")
    assert llm_provider._openai_compat_endpoint("openrouter") == (
        "https://or-gateway.example/v1", "sk-or-gw"
    )
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert llm_provider._openai_compat_endpoint("openrouter") == (
        "https://or-gateway.example/v1", ""
    )

    # Direct openrouter backend on an explicit custom VAULT_LLM_BASE_URL gateway keeps VAULT_LLM_API_KEY.
    monkeypatch.delenv("OPENROUTER_BASE_URL")
    monkeypatch.setenv("VAULT_LLM_BASE_URL", "https://primary.example/v1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-should-not-leak-to-gateway")
    url_direct, key_direct = llm_provider._openai_compat_endpoint("openrouter")
    assert url_direct == "https://primary.example/v1"
    assert key_direct == "sk-primary-only"

    # Explicit canonical default OPENROUTER_BASE_URL matches omitting it on direct calls.
    monkeypatch.delenv("VAULT_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("VAULT_LLM_API_KEY", "sk-vault-openrouter-direct")
    for explicit in (None, "https://openrouter.ai/api/v1"):
        if explicit is None:
            monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
        else:
            monkeypatch.setenv("OPENROUTER_BASE_URL", explicit)
        auth_seen: list[str | None] = []
        direct_client = httpx.Client(transport=httpx.MockTransport(
            lambda req, _seen=auth_seen: (
                _seen.append(req.headers.get("authorization"))
                or httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
            )
        ))
        text, _ = real_complete("hi", backend="openrouter", client=direct_client)
        assert text == "ok"
        assert auth_seen == ["Bearer sk-vault-openrouter-direct"]

    # When VAULT_LLM_BASE_URL itself is openrouter.ai, it is respected.
    monkeypatch.setenv("VAULT_LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-direct")
    monkeypatch.delenv("VAULT_LLM_API_KEY")
    url3, key3 = llm_provider._openai_compat_endpoint("openrouter")
    assert url3 == "https://openrouter.ai/api/v1"
    assert key3 == "sk-or-direct"


def test_scheduler_starts_categorization_only_when_ingest_and_cat_enabled(monkeypatch):
    from brain.workers import scheduler
    from brain.workers import (
        categorization_worker as cw,
        cluster_worker,
        embed_worker,
        ingest_worker,
        link_worker,
        lint_worker,
        pattern_worker,
        personality_worker,
        tier_worker,
        toolbox_scanner,
    )

    async def noop():
        await asyncio.sleep(60)

    for mod, attr in (
        (lint_worker, "lint_loop"),
        (link_worker, "link_loop"),
        (pattern_worker, "pattern_loop"),
        (personality_worker, "personality_loop"),
        (toolbox_scanner, "toolbox_scan_loop"),
        (tier_worker, "tier_worker_loop"),
        (embed_worker, "embed_loop"),
        (cluster_worker, "cluster_loop"),
        (ingest_worker, "ingest_loop"),
        (cw, "categorization_loop"),
    ):
        monkeypatch.setattr(mod, attr, noop)

    async def run_names():
        tasks = await scheduler.start_workers()
        names = [t.get_name() for t in tasks]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return names

    # Production default: INGEST_LOOP_ENABLED=0 never starts ingest or categorization.
    monkeypatch.setenv("INGEST_LOOP_ENABLED", "0")
    monkeypatch.setenv("CATEGORIZATION_ENABLED", "1")
    monkeypatch.setenv("CATEGORIZATION_BACKEND", "openai-compat")
    names_off = asyncio.run(run_names())
    assert "ingest" not in names_off
    assert "categorization" not in names_off

    # Self-host all-in-one: INGEST_LOOP_ENABLED=1 + categorization enabled starts both.
    monkeypatch.setenv("INGEST_LOOP_ENABLED", "1")
    names_on = asyncio.run(run_names())
    assert "ingest" in names_on
    assert "categorization" in names_on

    # Ingest enabled without categorization opt-in starts only ingest.
    monkeypatch.setenv("CATEGORIZATION_ENABLED", "0")
    names_ingest_only = asyncio.run(run_names())
    assert "ingest" in names_ingest_only
    assert "categorization" not in names_ingest_only
