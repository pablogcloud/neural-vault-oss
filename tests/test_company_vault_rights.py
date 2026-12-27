"""Tests for generalized organization-mode rights labeling (brain/rights.py)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from brain import database, migrate
from brain.rights import (
    RIGHTS,
    artifact_is_imported,
    attribution_outside,
    content_is_imported_link,
    decide_note_rights,
    decide_rights,
    response_rights,
    source_url_outside_org,
    stamp_rights,
    validate_rights,
)


def test_validate_rights_accepts_known_labels_only():
    for label in RIGHTS:
        assert validate_rights(label) == label
    for bad in ("", "public", "internal", None, 123):
        try:
            validate_rights(bad)  # type: ignore[arg-type]
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {bad!r}")


def test_source_url_outside_org_respects_internal_domains(monkeypatch):
    monkeypatch.delenv("VAULT_INTERNAL_DOMAINS", raising=False)
    assert source_url_outside_org(None) is False
    assert source_url_outside_org("") is False
    assert source_url_outside_org("https://acme.example.com/doc") is True

    monkeypatch.setenv("VAULT_INTERNAL_DOMAINS", "acme.example.com, intranet.local")
    assert source_url_outside_org("https://acme.example.com/docs/1") is False
    assert source_url_outside_org("https://sub.acme.example.com/page") is False
    assert source_url_outside_org("https://intranet.local:8443/wiki") is False
    assert source_url_outside_org("https://evil-acme.example.com.attacker.net/") is True
    assert source_url_outside_org("https://external.org/article") is True
    assert source_url_outside_org("https://acme.example.com\\evil") is True


def test_attribution_outside_respects_internal_names_and_signals(monkeypatch):
    monkeypatch.setenv("VAULT_INTERNAL_DOMAINS", "acme.example.com")
    monkeypatch.setenv("VAULT_INTERNAL_NAMES", "Acme Corp, Acme Engineering")

    # Staff own work with internal attribution stays inside.
    assert attribution_outside(None, "Internal architecture runbook.") is False
    assert attribution_outside(None, "Source: Acme Corp\n\nNotes written by our team.") is False
    assert attribution_outside("https://acme.example.com/spec", "Notes from internal spec.") is False

    # External URLs, copyright marks, or third-party sources mark outside.
    assert attribution_outside("https://thirdparty.org/post", "Summary") is True
    assert attribution_outside(None, "Copyright 2026 External Publisher") is True
    assert attribution_outside(None, "Source: External Vendor Guide") is True
    assert attribution_outside(None, "See https://external.net/reference for details.") is True


def test_content_and_artifact_imported_detection(monkeypatch):
    monkeypatch.setenv("VAULT_INTERNAL_DOMAINS", "acme.example.com")
    assert content_is_imported_link("https://acme.example.com/doc") is True
    assert content_is_imported_link("https://external.org/doc extra text") is True
    assert content_is_imported_link("https://acme.example.com/doc internal summary") is False
    assert artifact_is_imported("url", "https://acme.example.com/doc") is True
    assert artifact_is_imported("insight", "Our team observed this latency drop.") is False


def test_decide_and_stamp_rights_and_response_projection(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("VAULT_INTERNAL_DOMAINS", "acme.example.com")
    monkeypatch.setenv("COMPANY_VAULT", "1")
    db_path = tmp_path / "brain.db"
    monkeypatch.setattr(database, "DB_PATH", db_path)
    monkeypatch.setattr(migrate, "DB_PATH", db_path)
    migrate.init_schema()

    label_staff, reason_staff = decide_note_rights(
        staff_own_text=True,
        imported=False,
        source_url=None,
        body="Original operational note authored in session.",
    )
    assert label_staff == "staff_work"
    assert reason_staff == "staff_profile"

    label_ext = decide_rights(
        staff_own_text=True,
        imported=False,
        source_url="https://external.example.org/spec",
        body="Copied vendor spec.",
    )
    assert label_ext == "unknown"

    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """INSERT INTO notes (id, title, category, body, tags, strength, created_at, updated_at)
           VALUES ('n1', 'T1', 'general', 'Body', '[]', 5.0, '2026-12-01', '2026-12-01')"""
    )
    stamp_rights(conn, "n1", label_staff)
    conn.commit()
    row = conn.execute("SELECT rights FROM notes WHERE id = 'n1'").fetchone()
    conn.close()
    assert row[0] == "staff_work"
    assert response_rights("staff_work") == "staff_work"
    assert response_rights(None) is None
