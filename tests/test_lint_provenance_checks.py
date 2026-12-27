"""Fixture-DB tests for the provenance-integrity lint checks (brain/api/lint.py).

Builds a temp DB with the real schema (brain/migrate.py init_schema), seeds
sessions/notes across the 7-day window boundary, points brain.database at
the fixture, and asserts the three counts:

  1. anonymous_sessions        — source cli / mcp / empty in last 7 days
  2. deprecated_title_prefixes — codex:|grok:|gemini:|claude: titles, last 7 days
  3. noncanonical_provenance   — canonicalize_provenance(value) != value, last 7 days

Also runs the full /lint/run body (quick scope) to prove the checks execute
inside the existing lint machinery.
"""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import brain.database as database  # noqa: E402
import brain.migrate as migrate  # noqa: E402
from brain.api import lint  # noqa: E402


def _iso(days_ago: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()


@pytest.fixture
def fixture_db(tmp_path, monkeypatch):
    db = tmp_path / "brain.db"
    monkeypatch.setattr(migrate, "DB_PATH", db)
    migrate.init_schema()

    # Point the app's DB layer at the fixture and drop any cached connection.
    monkeypatch.setattr(database, "DB_PATH", db)
    database._local.conn = None

    conn = database.get_connection()
    # --- sessions: 3 anonymous in-window, 1 named in-window, 1 anonymous old ---
    sessions = [
        ("s_cli", "cli", _iso(1)),
        ("s_mcp", "mcp", _iso(2)),
        ("s_empty", "", _iso(3)),
        ("s_named", "codex-laptop", _iso(1)),
        ("s_old_cli", "cli", _iso(30)),  # outside the window
    ]
    for sid, source, started in sessions:
        conn.execute(
            "INSERT INTO sessions (id, source, started_at) VALUES (?, ?, ?)",
            (sid, source, started),
        )

    # --- notes ---
    notes = [
        # (id, title, provenance, created_at)
        ("n_prefix_codex", "codex: some relayed note", "grok-laptop", _iso(1)),  # prefix violation + noncanonical
        ("n_prefix_grok", "grok: another prefixed note", "grok", _iso(2)),          # prefix violation
        ("n_prefix_old", "codex: pre-window prefixed", "grok", _iso(20)),           # outside window
        ("n_noncanon", "example audit relay", "codex-laptop-example-completion-audit", _iso(1)),  # noncanonical
        ("n_canon", "clean canonical note", "codex", _iso(1)),
        ("n_cron", "nightly job note", "cron-example-server", _iso(1)),                  # canonical (cron-* verbatim)
        ("n_null_prov", "historic unstamped note", None, _iso(1)),                  # NULL ignored
    ]
    for nid, title, prov, created in notes:
        conn.execute(
            """INSERT INTO notes (id, title, category, body, tags, strength,
                                  created_at, updated_at, provenance)
               VALUES (?, ?, 'lesson', 'body', '[]', 4.0, ?, ?, ?)""",
            (nid, title, created, created, prov),
        )
    conn.commit()

    yield db

    database._local.conn = None


def test_provenance_integrity_counts(fixture_db):
    result = lint._provenance_integrity_checks()
    assert result["window_days"] == 7
    assert result["anonymous_sessions"] == 3
    assert result["deprecated_title_prefixes"] == 2
    assert result["noncanonical_provenance"] == 2


def test_checks_run_inside_lint_run(fixture_db):
    result = asyncio.run(lint.run_lint(lint.LintRequest(scope="quick")))
    pi = result["provenance_integrity"]
    assert pi["anonymous_sessions"] == 3
    assert pi["deprecated_title_prefixes"] == 2
    assert pi["noncanonical_provenance"] == 2


def test_empty_db_counts_zero(tmp_path, monkeypatch):
    db = tmp_path / "empty.db"
    monkeypatch.setattr(migrate, "DB_PATH", db)
    migrate.init_schema()
    monkeypatch.setattr(database, "DB_PATH", db)
    database._local.conn = None
    try:
        result = lint._provenance_integrity_checks()
        assert result["anonymous_sessions"] == 0
        assert result["deprecated_title_prefixes"] == 0
        assert result["noncanonical_provenance"] == 0
    finally:
        database._local.conn = None
