"""Access fields on company-vault search hits and GET /notes/{id}.

The brain SQLite file is the real schema. note_visible is the real rule.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import date
from pathlib import Path

import pytest

from brain.access import clear_jti_cache, set_today
from tests.test_company_vault_access import (
    ADMIN,
    PORTAL,
    _app,
    _identity,
    _init_db,
    _pem_pair,
    _sign,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
PORTAL_ID = "11111111-1111-4111-8111-111111111111"
PORTAL_REF = "pm-knowledge:" + PORTAL_ID
BEACON = "vaaccessbeacon"
READER = _identity(sub="emp-reader", internal=True)
VISIBLE = "visible-note"
HIDDEN = "hidden-note"
ARCHIVED = "archived-note"
EXPIRED = "expired-note"
RETRACTED = "retracted-note"
MISSING = "missing-note-id"
VISIBLE_GRANTS = ["emp-senior"]
HIDDEN_GRANTS = ["emp-secret-grant"]
PORTAL_TAGS = [
    "subject:obra",
    "source_ref:" + PORTAL_REF,
    "pm_knowledge_id:" + PORTAL_ID,
]
BASE_NOTE_KEYS = {
    "id",
    "title",
    "category",
    "body",
    "tags",
    "strength",
    "is_cluster",
    "created_at",
    "updated_at",
    "provenance",
    "source_url",
    "valid_until",
    "categorization",
}
ADDED_NOTE_KEYS = {
    "sensitivity",
    "project_ids",
    "division",
    "reader_grants",
    "publication_state",
}


def _insert(db, note_id, *, state, sensitivity, projects, grants, valid_until, retracted, tags):
    now = "2026-11-02T00:00:00+00:00"
    title = f"{BEACON} {note_id} title"
    body = f"{BEACON} {note_id} body"
    conn = sqlite3.connect(db)
    conn.execute(
        """INSERT INTO notes
             (id, title, category, body, tags, strength, created_at, updated_at,
              sensitivity, publication_state, project_ids, division, reader_grants,
              valid_until, retracted_at, portal_source_ref, portal_generation)
           VALUES (?, ?, 'general', ?, ?, 6.0, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)""",
        (
            note_id,
            title,
            body,
            json.dumps(tags),
            now,
            now,
            sensitivity,
            state,
            json.dumps(projects),
            json.dumps(grants),
            valid_until,
            retracted,
            PORTAL_REF if note_id == VISIBLE else None,
            1 if note_id == VISIBLE else None,
        ),
    )
    conn.execute(
        "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
        (note_id, title, body, json.dumps(tags)),
    )
    conn.commit()
    conn.close()
    return title, body


def _seed(db):
    _insert(
        db,
        VISIBLE,
        state="published",
        sensitivity="internal",
        projects=[],
        grants=VISIBLE_GRANTS,
        valid_until="2026-12-01",
        retracted=None,
        tags=PORTAL_TAGS,
    )
    _insert(
        db,
        HIDDEN,
        state="published",
        sensitivity="confidential",
        projects=["OTHER"],
        grants=HIDDEN_GRANTS,
        valid_until=None,
        retracted=None,
        tags=["kind:secret"],
    )
    _insert(
        db,
        ARCHIVED,
        state="archived",
        sensitivity="internal",
        projects=[],
        grants=["emp-archived-grant"],
        valid_until=None,
        retracted=None,
        tags=[],
    )
    _insert(
        db,
        EXPIRED,
        state="published",
        sensitivity="internal",
        projects=[],
        grants=["emp-expired-grant"],
        valid_until="2026-11-01",
        retracted=None,
        tags=[],
    )
    _insert(
        db,
        RETRACTED,
        state="published",
        sensitivity="internal",
        projects=[],
        grants=["emp-retracted-grant"],
        valid_until=None,
        retracted="2026-11-01T00:00:00+00:00",
        tags=[],
    )


@pytest.fixture
def client(tmp_path, monkeypatch):
    set_today(date(2026, 11, 2))
    clear_jti_cache()
    private, public = _pem_pair()
    monkeypatch.setenv("VAULT_IDENTITY_PUBLIC_KEY", public)
    monkeypatch.setenv("VAULT_IDENTITY_KID", "current")
    db = tmp_path / "brain.db"
    _init_db(db)
    _seed(db)
    app = _app(monkeypatch, db)
    from fastapi.testclient import TestClient

    test_client = TestClient(app)
    test_client.private_pem = private
    yield test_client
    set_today(None)
    clear_jti_cache()
    from brain.database import _invalidate_connection

    _invalidate_connection()


def _employee(client):
    return {
        "Authorization": f"Bearer {PORTAL}",
        "X-Vault-Identity": _sign(client.private_pem, READER),
    }


def _admin():
    return {"Authorization": f"Bearer {ADMIN}"}


def _search(client, headers):
    response = client.post(
        "/search/",
        headers=headers,
        json={"query": BEACON, "limit": 20},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _detail_shape(response, note_id):
    body = response.json()
    assert list(body) == ["detail"]
    return body["detail"].replace(note_id, "{id}")


def test_search_hit_carries_reader_grants_and_portal_binding(client):
    """A visible search hit carries the access fields and the portal tags."""
    rows = _search(client, _employee(client))
    by_id = {row["note_id"]: row for row in rows}
    assert HIDDEN not in by_id
    assert ARCHIVED not in by_id
    assert EXPIRED not in by_id
    assert RETRACTED not in by_id
    hit = by_id[VISIBLE]
    assert hit["reader_grants"] == VISIBLE_GRANTS
    assert hit["sensitivity"] == "internal"
    assert hit["project_ids"] == []
    assert hit["division"] is None
    assert hit["publication_state"] == "published"
    assert hit["valid_until"] == "2026-12-01"
    assert "source_ref:" + PORTAL_REF in hit["tags"]
    assert "pm_knowledge_id:" + PORTAL_ID in hit["tags"]
    assert hit["source_ref"] == PORTAL_REF
    assert hit["title"] == f"{BEACON} {VISIBLE} title"
    assert hit["snippet"] == f"{BEACON} {VISIBLE} body"
    raw = json.dumps(rows)
    assert "emp-secret-grant" not in raw
    assert "emp-archived-grant" not in raw
    assert "emp-expired-grant" not in raw
    assert "emp-retracted-grant" not in raw


def test_notes_id_returns_access_fields_for_a_visible_note(client):
    """GET /notes/{id} returns the same access fields and portal tags."""
    response = client.get(f"/notes/{VISIBLE}", headers=_employee(client))
    assert response.status_code == 200, response.text
    note = response.json()
    assert note["reader_grants"] == VISIBLE_GRANTS
    assert note["sensitivity"] == "internal"
    assert note["project_ids"] == []
    assert note["division"] is None
    assert note["publication_state"] == "published"
    assert note["valid_until"] == "2026-12-01"
    assert note["tags"] == PORTAL_TAGS
    assert note["body"] == f"{BEACON} {VISIBLE} body"


def test_notes_id_denies_a_non_visible_note_exactly_like_an_unknown_id(client):
    """A note the caller cannot read has the same denial as a missing id."""
    hidden = client.get(f"/notes/{HIDDEN}", headers=_employee(client))
    missing = client.get(f"/notes/{MISSING}", headers=_employee(client))
    assert hidden.status_code == missing.status_code == 404
    assert _detail_shape(hidden, HIDDEN) == _detail_shape(missing, MISSING)
    assert f"{BEACON} {HIDDEN} title" not in hidden.text
    assert f"{BEACON} {HIDDEN} body" not in hidden.text
    assert "emp-secret-grant" not in hidden.text


def test_archived_note_is_absent_from_notes_id(client):
    """An archived note uses the unknown-id denial for an employee."""
    archived = client.get(f"/notes/{ARCHIVED}", headers=_employee(client))
    missing = client.get(f"/notes/{MISSING}", headers=_employee(client))
    assert archived.status_code == missing.status_code == 404
    assert _detail_shape(archived, ARCHIVED) == _detail_shape(missing, MISSING)
    assert "emp-archived-grant" not in archived.text
    assert f"{BEACON} {ARCHIVED} body" not in archived.text


def test_fixture_sha_check():
    """SHARED_FIXTURES.sha256 lists the two fixture filenames and their hashes."""
    ledger_path = FIXTURES / "SHARED_FIXTURES.sha256"
    text = ledger_path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    lines = [line for line in text.splitlines() if line]
    names = [line.split(" ", 1)[0] for line in lines]
    assert names == sorted(names)
    assert names == [
        "company_vault_search_contract.json",
        "read-rule-cases.json",
    ]
    for line in lines:
        name, digest = line.split(" ", 1)
        assert "/" not in name
        body = (FIXTURES / name).read_bytes()
        assert hashlib.sha256(body).hexdigest() == digest


def test_visible_note_content_unchanged_apart_from_added_fields(client):
    """Title, body, and tags stay. Only the access fields are new keys."""
    response = client.get(f"/notes/{VISIBLE}", headers=_employee(client))
    assert response.status_code == 200, response.text
    note = response.json()
    assert note["title"] == f"{BEACON} {VISIBLE} title"
    assert note["body"] == f"{BEACON} {VISIBLE} body"
    assert note["category"] == "general"
    assert note["tags"] == PORTAL_TAGS
    assert note["valid_until"] == "2026-12-01"
    assert set(note) - BASE_NOTE_KEYS == ADDED_NOTE_KEYS


def test_note_visible_decides_search_and_notes(client):
    """The same identity sees a published internal note and not a confidential one."""
    rows = _search(client, _employee(client))
    assert {row["note_id"] for row in rows} == {VISIBLE}
    visible = client.get(f"/notes/{VISIBLE}", headers=_employee(client))
    hidden = client.get(f"/notes/{HIDDEN}", headers=_employee(client))
    missing = client.get(f"/notes/{MISSING}", headers=_employee(client))
    assert visible.status_code == 200
    assert hidden.status_code == missing.status_code == 404
    assert _detail_shape(hidden, HIDDEN) == _detail_shape(missing, MISSING)


def test_archived_retracted_and_expired_never_return(client):
    """Those three notes are absent from search and from GET /notes/{id}."""
    rows = _search(client, _employee(client))
    assert {row["note_id"] for row in rows} == {VISIBLE}
    missing = client.get(f"/notes/{MISSING}", headers=_employee(client))
    for note_id, grant in (
        (ARCHIVED, "emp-archived-grant"),
        (EXPIRED, "emp-expired-grant"),
        (RETRACTED, "emp-retracted-grant"),
    ):
        response = client.get(f"/notes/{note_id}", headers=_employee(client))
        assert response.status_code == missing.status_code == 404
        assert _detail_shape(response, note_id) == _detail_shape(missing, MISSING)
        assert grant not in response.text


def test_caller_without_a_grant_never_sees_reader_grants_of_a_hidden_note(client):
    """A denied note's reader_grants are not in search or in GET /notes/{id}."""
    raw = json.dumps(_search(client, _employee(client)))
    hidden = client.get(f"/notes/{HIDDEN}", headers=_employee(client))
    assert "emp-secret-grant" not in raw
    assert "emp-secret-grant" not in hidden.text
    assert hidden.status_code == 404


def test_search_omits_a_note_archived_between_visibility_and_serialize(client, monkeypatch):
    """An archive between the two search reads must not return reader_grants."""
    import brain.api.search as search_mod
    from brain.database import get_connection

    real = search_mod._bulk_note_meta
    calls = {"n": 0}

    def wrapped(note_ids):
        calls["n"] += 1
        if calls["n"] == 2:
            conn = get_connection()
            conn.execute(
                """UPDATE notes
                      SET publication_state = 'archived',
                          reader_grants = ?
                    WHERE id = ?""",
                (json.dumps(["revoked-private-reader"]), VISIBLE),
            )
            conn.commit()
        return real(note_ids)

    monkeypatch.setattr(search_mod, "_bulk_note_meta", wrapped)
    rows = _search(client, _employee(client))
    raw = json.dumps(rows)
    assert calls["n"] >= 2
    assert "revoked-private-reader" not in raw
    assert VISIBLE not in {row["note_id"] for row in rows}
    assert all(row.get("publication_state") != "archived" for row in rows)


def _insert_expiry_note(note_id, *, valid_until, tags, grants):
    from brain.database import get_connection

    title = f"{BEACON} {note_id} title"
    body = f"{BEACON} {note_id} body"
    now = "2026-11-02T00:00:00+00:00"
    conn = get_connection()
    conn.execute(
        """INSERT INTO notes
             (id, title, category, body, tags, strength, created_at, updated_at,
              sensitivity, publication_state, project_ids, division, reader_grants,
              valid_until, retracted_at)
           VALUES (?, ?, 'general', ?, ?, 6.0, ?, ?, 'internal', 'published',
                   '[]', NULL, ?, ?, NULL)""",
        (note_id, title, body, json.dumps(tags), now, now, json.dumps(grants), valid_until),
    )
    conn.execute(
        "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
        (note_id, title, body, json.dumps(tags)),
    )
    conn.commit()


def _assert_unknown_denial(client, note_id, grant):
    denied = client.get(f"/notes/{note_id}", headers=_employee(client))
    missing = client.get(f"/notes/{MISSING}", headers=_employee(client))
    assert denied.status_code == missing.status_code == 404
    assert _detail_shape(denied, note_id) == _detail_shape(missing, MISSING)
    assert grant not in denied.text
    assert f"{BEACON} {note_id} body" not in denied.text


def test_tag_only_expiry_uses_the_fixed_clock(client):
    """VX: a tag-only expiry hides the note after the column backfill runs."""
    set_today(date(2026, 11, 2))
    past = "tag-past"
    future = "tag-future"
    past_grant = "emp-tag-past-grant"
    _insert_expiry_note(
        past,
        valid_until=None,
        tags=["valid_until:2026-11-01", "subject:obra"],
        grants=[past_grant],
    )
    _insert_expiry_note(
        future,
        valid_until=None,
        tags=["valid_until:2026-12-15", "subject:obra"],
        grants=["emp-tag-future-grant"],
    )
    from brain.database import get_connection
    from brain.valid_until_backfill import backfill_valid_until

    conn = get_connection()
    backfill_valid_until(conn)
    conn.commit()
    rows = _search(client, _employee(client))
    raw = json.dumps(rows)
    by_id = {row["note_id"]: row for row in rows}
    assert past not in by_id
    assert past_grant not in raw
    _assert_unknown_denial(client, past, past_grant)
    assert future in by_id
    response = client.get(f"/notes/{future}", headers=_employee(client))
    assert response.status_code == 200, response.text
    note = response.json()
    assert by_id[future]["valid_until"] == note["valid_until"] == "2026-12-15"
    admin = client.get(f"/notes/{past}", headers=_admin())
    assert admin.status_code == 200, admin.text
    assert f"{BEACON} {past} body" in admin.text


def test_sql_valid_until_wins_over_a_future_tag(client):
    """A past SQL valid_until expires the note even when the tag is in the future."""
    set_today(date(2026, 11, 2))
    note_id = "sql-past-future-tag"
    grant = "emp-sql-past-grant"
    _insert_expiry_note(
        note_id,
        valid_until="2026-10-01",
        tags=["valid_until:2099-01-01", "subject:obra"],
        grants=[grant],
    )
    rows = _search(client, _employee(client))
    raw = json.dumps(rows)
    assert note_id not in {row["note_id"] for row in rows}
    assert grant not in raw
    assert "2099-01-01" not in raw
    _assert_unknown_denial(client, note_id, grant)
    admin = client.get(f"/notes/{note_id}", headers=_admin())
    assert admin.status_code == 200, admin.text
    assert admin.json()["valid_until"] == "2026-10-01"


def test_admin_path_unchanged(client):
    """Admin still receives an archived note and a published note."""
    archived = client.get(f"/notes/{ARCHIVED}", headers=_admin())
    visible = client.get(f"/notes/{VISIBLE}", headers=_admin())
    assert archived.status_code == 200, archived.text
    assert f"{BEACON} {ARCHIVED} body" in archived.text
    assert visible.status_code == 200, visible.text
    assert f"{BEACON} {VISIBLE} body" in visible.text
    retracted = client.get(f"/notes/{RETRACTED}", headers=_admin())
    assert retracted.status_code == 404
