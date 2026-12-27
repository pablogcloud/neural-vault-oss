"""Exercise the operations packaged for a fresh, personal Vault."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pytest

from brain import database as db
from brain.api.review import _promote_note_to_skill_tx
from brain.note_writes import insert_tagged_note
from brain.utils.agent_config_sync import _upsert_note
from brain.utils.ingest_hygiene import consolidate_into_canonical
from scripts import backfill_domain_tags, scan_projects, seed_hubs

NOW = "2026-08-01T00:00:00Z"


@pytest.fixture
def vault(tmp_path, monkeypatch):
    db._invalidate_connection()
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "public.db")
    try:
        conn = db.get_connection()
        conn.executescript(Path(db.__file__).with_name("schema.sql").read_text(encoding="utf-8"))
        yield conn
    finally:
        db._invalidate_connection()


def test_offline_project_import_round_trip_and_repeat(vault):
    def project(nid):
        return dict(id=nid, title="Reader's notes", body="Don't split;\nkeep the next line.",
                    category="entity", tags=["valid_until:2030-02-03"], valid_until="2030-04-03",
                    created_at=NOW, updated_at=NOW)

    sql, count, skipped = scan_projects.build_sql_script(
        [project("p-1"), project("p-1"), project("p-2")], {"p-2"}
    )
    assert (count, skipped) == (1, 2)
    vault.executescript(sql)
    vault.executescript(sql)
    assert [tuple(r) for r in vault.execute("SELECT id,body,valid_until FROM notes")] == [
        ("p-1", project("p-1")["body"], "2030-02-03")
    ]
    assert vault.execute("SELECT count(*) FROM chunks WHERE chunks MATCH 'reader'").fetchone()[0] == 1
    for tags in (["valid_until:tomorrow"], "{}", '"unsafe"'):
        with pytest.raises(ValueError):
            scan_projects.build_sql_script([{**project("bad"), "tags": tags}], set())


def test_batch_classification_aborts_when_last_note_is_missing(vault):
    with db.transaction() as conn:
        insert_tagged_note(conn, note_id="one", title="Before", body="Body", category="entity",
                           strength=4.0, tags=[], now=NOW, provenance="manual")
    edit = dict(new_tags=["valid_until:2030-02-01"], new_category="lesson", new_strength=6)
    with pytest.raises(KeyError):
        backfill_domain_tags.apply_updates([dict(edit, note_id="one"), dict(edit, note_id="missing")])
    assert tuple(vault.execute("SELECT category,valid_until FROM notes").fetchone()) == ("entity", None)
    assert not vault.in_transaction


def test_promotion_cannot_silently_ignore_broken_queue(vault):
    with db.transaction() as conn:
        insert_tagged_note(conn, note_id="n", title="Before", body="Body", category="lesson",
                           strength=4.0, tags=["kind:lesson"], now=NOW, provenance="manual")
        conn.execute("DROP TABLE categorization_jobs")
        conn.execute("CREATE TABLE categorization_jobs (note_id TEXT)")
    with pytest.raises(sqlite3.OperationalError), db.transaction() as conn:
        _promote_note_to_skill_tx(conn, dict(conn.execute("SELECT * FROM notes").fetchone()), NOW)
    assert vault.execute("SELECT category FROM notes").fetchone()[0] == "lesson"


def test_seed_public_taxonomy_is_opt_in_and_repeatable(vault):
    before = vault.total_changes
    seed_hubs.seed()
    assert vault.total_changes == before
    seed_hubs.seed(live=True)
    ids = {row[0] for row in vault.execute("SELECT id FROM notes")}
    assert ids == set(seed_hubs._load_taxonomy()["hubs"])
    assert "hub_engineering" in ids
    vault.execute("UPDATE notes SET title='Curated' WHERE id='hub_engineering'")
    vault.commit()
    seed_hubs.seed(live=True)
    assert vault.execute("SELECT title FROM notes WHERE id='hub_engineering'").fetchone()[0] == "Curated"
    seed_hubs.seed(live=True, force=True)
    assert vault.execute("SELECT title FROM notes WHERE id='hub_engineering'").fetchone()[0] != "Curated"
    assert vault.execute("SELECT count(*) FROM chunks").fetchone()[0] == len(ids)


def test_tag_edit_rolls_back_note_and_expiry_on_fts_error(vault):
    with db.transaction() as conn:
        insert_tagged_note(conn, note_id="n", title="Before", body="Old", category="entity",
                           strength=4.0, tags=["original"], now=NOW, provenance="manual")
        conn.execute("INSERT INTO chunks (note_id,title,body,tags) VALUES ('n','Before','Old','original')")
    # Simulate an unavailable index after migration. Partial edits must not commit.
    vault.execute("DROP TABLE chunks")
    with pytest.raises(sqlite3.OperationalError, match="chunks"):
        backfill_domain_tags.apply_update(note_id="n", new_category="decision", new_strength=5,
                                          new_tags=["kind:decision", "valid_until:2030-02-01"])
    assert tuple(vault.execute("SELECT category, tags, valid_until FROM notes").fetchone()) == (
        "entity", '["original"]', None
    )


def test_config_merge_and_promotion_never_extend_expiry(vault):
    item = {"id": "agent_config_main", "title": "Guide", "body": "Example", "category": "lesson"}
    with db.transaction() as conn:
        _upsert_note(conn, item=item, tags=["valid_until:2030-02-01"], now=NOW)
        _upsert_note(conn, item=item, tags=["valid_until:2030-06-01"], now=NOW)
        assert conn.execute("SELECT valid_until FROM notes").fetchone()[0] == "2030-02-01"
        consolidate_into_canonical(conn, item["id"], now=NOW, new_tags=["valid_until:2029-06-01"])
        note = dict(conn.execute("SELECT * FROM notes").fetchone())
        _promote_note_to_skill_tx(conn, note, NOW)
    assert tuple(vault.execute("SELECT category,valid_until FROM notes").fetchone()) == ("skill", "2029-06-01")
    with pytest.raises(ValueError), db.transaction() as conn:
        _upsert_note(conn, item=item, tags=["valid_until:invalid"], now=NOW)
    row = vault.execute("SELECT tags,valid_until FROM notes").fetchone()
    assert "kind:skill" in json.loads(row["tags"])
    assert row["valid_until"] == "2029-06-01"


def test_config_edit_returns_published_content_to_quarantine(vault):
    item = {"id": "agent_config_main", "title": "Guide", "body": "Before"}
    with db.transaction() as conn:
        _upsert_note(conn, item=item, tags=[], now=NOW, company_mode=True)
        conn.execute("UPDATE notes SET publication_state='published', approved_by='user', approval_digest='signed'")
        _upsert_note(conn, item={**item, "body": "After"}, tags=[], now=NOW, company_mode=True)
    assert tuple(vault.execute("SELECT publication_state,approved_by,approval_digest FROM notes").fetchone()) == (
        "quarantine", None, None
    )
