"""Pure tests for MCP clientInfo → session source inference."""
from __future__ import annotations

from types import SimpleNamespace

from brain.mcp_client_source import (
    client_info_name,
    infer_source_from_client_name,
    resolve_session_source,
)


def test_infer_claude_ai_is_web_not_code():
    assert infer_source_from_client_name("claude-ai") == "claude-web"
    assert infer_source_from_client_name("Claude-AI") == "claude-web"


def test_infer_claude_code():
    assert infer_source_from_client_name("claude-code") == "claude-code"


def test_infer_chatgpt_and_cowork():
    assert infer_source_from_client_name("chatgpt") == "chatgpt"
    assert infer_source_from_client_name("ChatGPT Desktop") == "chatgpt"
    assert infer_source_from_client_name("claude-cowork") == "cowork"


def test_infer_codex_before_openai():
    assert infer_source_from_client_name("openai-codex") == "codex"


def test_infer_cursor_gemini_grok():
    assert infer_source_from_client_name("cursor") == "cursor"
    assert infer_source_from_client_name("gemini-cli") == "gemini"
    assert infer_source_from_client_name("grok") == "grok"
    assert infer_source_from_client_name("grok.com") == "grok-web"


def test_explicit_machine_tag_wins_over_client():
    assert resolve_session_source("grok-laptop", "claude-ai") == "grok-laptop"


def test_placeholder_cli_is_replaced_by_web_client():
    assert resolve_session_source("cli", "claude-ai") == "claude-web"
    assert resolve_session_source("mcp", "chatgpt") == "chatgpt"
    assert resolve_session_source("", "claude-code") == "claude-code"


def test_unknown_client_keeps_placeholder_or_mcp():
    assert resolve_session_source("cli", "mystery-host") == "cli"
    assert resolve_session_source("", "") == "mcp"


def test_client_info_name_from_fastmcp_shaped_ctx():
    ctx = SimpleNamespace(
        session=SimpleNamespace(
            client_params=SimpleNamespace(clientInfo=SimpleNamespace(name="claude-ai"))
        )
    )
    assert client_info_name(ctx) == "claude-ai"


def test_client_info_name_survives_missing_ctx():
    assert client_info_name(None) == ""
    assert client_info_name(SimpleNamespace()) == ""
