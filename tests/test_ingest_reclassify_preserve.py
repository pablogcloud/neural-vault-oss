# tests/test_ingest_reclassify_preserve.py
"""Tests for the taxonomy-v2 reclassify path: tag preservation, idempotence,
category-from-kind-value, and chunks.tags consistency.

Pure-helper tests need no DB. The endpoint test drives ingest_reclassify
against a temp SQLite brain.db (minimal notes/chunks/links schema) so the
chunks-consistency requirement is exercised end-to-end without a live server.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3

import pytest

from brain import database as DB
from brain.api import ingest as I
from brain.api.ingest import (
    ReclassifyRequest,
    _derive_category,
    _merge_preserved_tags,
    ingest_reclassify,
)


# ---------------------------------------------------------------------------
# Pure helpers — no DB
# ---------------------------------------------------------------------------


def test_merge_preserves_domain_tags():
    """A note with subject:+industry: keeps them after a kind reclassify."""
    out = _merge_preserved_tags(
        ["subject:acme", "industry:design"], "kind:solution", []
    )
    assert out[0] == "kind:solution"          # primary first
    assert "subject:acme" in out             # domain tags retained
    assert "industry:design" in out


def test_merge_idempotent_replaces_kind_not_duplicates():
    """Re-running with a new kind replaces the old kind tag, not accumulates."""
    out = _merge_preserved_tags(
        ["kind:problem", "subject:acme"], "kind:solution", []
    )
    kind_tags = [t for t in out if t.startswith("kind:")]
    assert kind_tags == ["kind:solution"]     # exactly one, the new one
    assert "subject:acme" in out             # domain tag survived the re-run


def test_merge_dedups_secondary_and_existing():
    out = _merge_preserved_tags(
        ["subject:acme", "kind:old"], "kind:solution", ["subject:acme"]
    )
    assert out.count("subject:acme") == 1
    assert "kind:old" not in out              # same-axis existing tag dropped
    assert out[0] == "kind:solution"


def test_derive_category_kind_uses_value():
    assert _derive_category("kind:solution") == "solution"
    assert _derive_category("kind:finding") == "finding"


def test_derive_category_legacy_axis_uses_axis_word():
    assert _derive_category("subject:acme") == "subject"
    assert _derive_category("industry:design") == "industry"


# ---------------------------------------------------------------------------
# Endpoint — temp SQLite brain.db
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    db_path = tmp_path / "brain.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE notes (
            id TEXT PRIMARY KEY, title TEXT, category TEXT, body TEXT,
            tags TEXT, strength REAL, created_at TEXT, updated_at TEXT,
            provenance TEXT, source_url TEXT, valid_until TEXT
        );
        CREATE TABLE chunks (note_id TEXT, title TEXT, body TEXT, tags TEXT);
        CREATE TABLE links (
            source_id TEXT, target_id TEXT, relation TEXT,
            base_strength REAL, effective_strength REAL, provenance TEXT,
            evidence_json TEXT, created_at TEXT, created_by_run_id TEXT
        );
        """
    )
    conn.commit()
    conn.close()

    # Point brain.database at the temp DB and drop any cached thread-local conn.
    monkeypatch.setattr(DB, "DB_PATH", db_path)
    DB._local.conn = None
    # Enable the token gate with a known value (module global, read at import).
    monkeypatch.setattr(I, "INGEST_CLASSIFIED_TOKEN", "test-token")
    yield db_path
    DB._local.conn = None


def _seed_note(tags):
    with DB.transaction() as conn:
        conn.execute(
            "INSERT INTO notes (id, title, category, body, tags, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("note1", "T", "references", "body", json.dumps(tags), "t0", "t0"),
        )
        conn.execute(
            "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
            ("note1", "T", "body", json.dumps(tags)),
        )


def _row(db_path, sql, params=()):
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        r = conn.execute(sql, params).fetchone()
        return dict(r) if r else None
    finally:
        conn.close()


def test_reclassify_preserve_end_to_end(temp_db):
    _seed_note(["subject:acme", "industry:design"])

    result = asyncio.run(
        ingest_reclassify(
            ReclassifyRequest(
                note_id="note1",
                primary_tag="kind:solution",
                preserve_existing_tags=True,
            ),
            authorization="Bearer test-token",
        )
    )
    assert result["previous_category"] == "references"
    assert result["new_category"] == "solution"          # kind VALUE, not "kind"

    note = _row(temp_db, "SELECT category, tags FROM notes WHERE id = 'note1'")
    assert note["category"] == "solution"
    note_tags = json.loads(note["tags"])
    assert note_tags[0] == "kind:solution"
    assert "subject:acme" in note_tags                  # domain tags retained
    assert "industry:design" in note_tags

    # chunks.tags refreshed to match the note (consistency)
    chunk = _row(temp_db, "SELECT tags FROM chunks WHERE note_id = 'note1'")
    assert json.loads(chunk["tags"]) == note_tags


def test_reclassify_preserve_idempotent_rerun(temp_db):
    _seed_note(["subject:acme", "industry:design"])

    for kind in ("kind:solution", "kind:finding"):
        asyncio.run(
            ingest_reclassify(
                ReclassifyRequest(
                    note_id="note1",
                    primary_tag=kind,
                    preserve_existing_tags=True,
                ),
                authorization="Bearer test-token",
            )
        )

    note = _row(temp_db, "SELECT category, tags FROM notes WHERE id = 'note1'")
    tags = json.loads(note["tags"])
    assert note["category"] == "finding"
    assert [t for t in tags if t.startswith("kind:")] == ["kind:finding"]  # no accumulation
    assert "subject:acme" in tags and "industry:design" in tags           # still preserved


def test_reclassify_without_preserve_overwrites_tags(temp_db):
    """Default (preserve=False) keeps the legacy replace-tags behavior."""
    _seed_note(["subject:acme", "industry:design"])

    asyncio.run(
        ingest_reclassify(
            ReclassifyRequest(note_id="note1", primary_tag="subject:project-alpha"),
            authorization="Bearer test-token",
        )
    )
    note = _row(temp_db, "SELECT category, tags FROM notes WHERE id = 'note1'")
    assert note["category"] == "subject"                 # legacy axis-word category
    assert json.loads(note["tags"]) == ["subject:project-alpha"]  # overwritten, not merged
