# tests/test_embed_text.py
"""Canonical embed-text window used by all write paths."""
from __future__ import annotations

from brain.utils.embeddings import (
    _DEFAULT_EMBED_TEXT_MAX_CHARS,
    build_embed_text,
)


def test_default_budget_is_1100():
    assert _DEFAULT_EMBED_TEXT_MAX_CHARS == 1100


def test_build_embed_text_basic():
    assert build_embed_text("Hello", "world of notes", max_chars=100) == "Hello world of notes"


def test_long_title_cannot_squeeze_out_body():
    title = "T" * 2000
    body = "BODY_CONTENT_SHOULD_SURVIVE"
    out = build_embed_text(title, body, max_chars=100)
    # Title capped at half window (50), residual goes to body.
    assert "BODY" in out or "BODY_CONTENT" in out
    assert len(out) <= 100
    assert out.startswith("T")


def test_body_only():
    assert build_embed_text("", "only body", max_chars=20) == "only body"
    assert build_embed_text(None, "only body", max_chars=4) == "only"


def test_title_only():
    assert build_embed_text("just title", "", max_chars=50) == "just title"
    assert build_embed_text("just title", None, max_chars=4) == "just"


def test_truncates_to_max_chars():
    out = build_embed_text("Title", "x" * 5000, max_chars=1100)
    assert len(out) <= 1100
    assert out.startswith("Title ")


def test_env_override(monkeypatch):
    monkeypatch.setenv("EMBED_TEXT_MAX_CHARS", "40")
    out = build_embed_text("Hi", "b" * 100)  # re-reads env each call
    assert len(out) <= 40


def test_explicit_max_chars_wins_over_env(monkeypatch):
    monkeypatch.setenv("EMBED_TEXT_MAX_CHARS", "40")
    out = build_embed_text("Hi", "b" * 100, max_chars=10)
    assert len(out) <= 10
