"""VX: valid_until lives in the SQL column only. Invariants I1-I6.

Clock pinned 2026-11-02 (same as VA). A valid_until date == today is still
visible (fixture `read-rule-cases.json`: "valid_until today still visible").
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from datetime import date
from pathlib import Path

import pytest

from brain.access import clear_jti_cache, set_today
from tests.test_company_vault_access import ADMIN, PORTAL, _app, _identity, _pem_pair, _sign
from tests.test_company_vault_repair import _init_db

BEACON = "vxbeacon"
READER = _identity(sub="emp-reader", internal=True)
SENTINEL = "1970-01-01"


def _col(db, note_id):
    conn = sqlite3.connect(db)
    try:
        row = conn.execute("SELECT valid_until FROM notes WHERE id=?", (note_id,)).fetchone()
        return None if row is None else row[0]
    finally:
        conn.close()


def _insert(db, note_id, *, valid_until=None, tags=None, grants=None):
    now = "2026-11-02T00:00:00+00:00"
    conn = sqlite3.connect(db)
    conn.execute(
        """INSERT INTO notes (id,title,category,body,tags,strength,created_at,updated_at,
             sensitivity,publication_state,project_ids,division,reader_grants,valid_until,retracted_at)
           VALUES (?,?, 'general', ?, ?, 6.0, ?, ?, 'internal','published','[]',NULL,?,?,NULL)""",
        (note_id, f"{BEACON} {note_id} title", f"{BEACON} {note_id} body",
         json.dumps(tags or []), now, now, json.dumps(grants or ["emp-reader"]), valid_until),
    )
    conn.execute("INSERT INTO chunks (note_id,title,body,tags) VALUES (?,?,?,?)",
                 (note_id, f"{BEACON} {note_id} title", f"{BEACON} {note_id} body", json.dumps(tags or [])))
    conn.commit(); conn.close()


@pytest.fixture
def env(tmp_path, monkeypatch):
    set_today(date(2026, 11, 2)); clear_jti_cache()
    private, public = _pem_pair()
    monkeypatch.setenv("VAULT_IDENTITY_PUBLIC_KEY", public)
    monkeypatch.setenv("VAULT_IDENTITY_KID", "current")
    db = tmp_path / "brain.db"; _init_db(db)
    # visible control, expired column, tag-only past (pre-backfill), malformed column
    _insert(db, "vx-visible", valid_until="2026-12-01")
    _insert(db, "vx-noexpiry", valid_until=None)
    _insert(db, "vx-expired", valid_until="2026-11-01")
    _insert(db, "vx-tagpast", valid_until=None, tags=["valid_until:2026-11-01"])
    _insert(db, "vx-malformed", valid_until="not-a-date")
    conn = sqlite3.connect(db)
    conn.execute("INSERT INTO links (source_id,target_id,relation,created_at,effective_strength) VALUES ('vx-visible','vx-expired','related_to','2026-11-02T00:00:00+00:00',5.0)")
    conn.execute("INSERT INTO links (source_id,target_id,relation,created_at,effective_strength) VALUES ('vx-visible','vx-malformed','related_to','2026-11-02T00:00:00+00:00',5.0)")
    conn.execute("INSERT INTO links (source_id,target_id,relation,created_at,effective_strength) VALUES ('vx-visible','vx-tagpast','related_to','2026-11-02T00:00:00+00:00',5.0)")
    conn.execute("INSERT INTO paths (name,note_ids,search_query,created_at,last_recalled) VALUES ('vxpath', ?, 'q','2026-11-02T00:00:00+00:00','2026-11-02T00:00:00+00:00')",
                 (json.dumps(["vx-visible", "vx-expired", "vx-tagpast", "vx-malformed"]),))
    conn.commit(); conn.close()
    # backfill the tag-only note the way the deploy migration will
    from brain.valid_until_backfill import backfill_valid_until
    c = sqlite3.connect(db); backfill_valid_until(c); c.commit(); c.close()
    app = _app(monkeypatch, db)
    from fastapi.testclient import TestClient
    client = TestClient(app); client.private_pem = private
    yield client, db
    set_today(None); clear_jti_cache()
    from brain.database import _invalidate_connection; _invalidate_connection()


def _emp(client):
    return {"Authorization": f"Bearer {PORTAL}", "X-Vault-Identity": _sign(client.private_pem, READER)}


# I1 -----------------------------------------------------------------------
@pytest.mark.parametrize("note_id,column,tags,expected,reason", [
    ("kept", "2026-12-01", [], "2026-12-01", "kept"),
    ("earliest", "2026-12-01", ["valid_until:2026-11-15"], "2026-11-15", "earliest-tag"),
    ("conflict", None, ["valid_until:2099-01-01", "valid_until:2026-11-01"], "2026-11-01", "earliest-tag"),
    ("badtag", None, ["valid_until:not-a-date"], SENTINEL, "malformed->expired"),
    ("badtag2", "2026-12-01", ["valid_until:"], SENTINEL, "malformed->expired"),
    ("badcol", "20261101", [], SENTINEL, "malformed->expired"),
    ("badjson", None, None, SENTINEL, "malformed->expired"),  # raw tags set below
    ("blank", "   ", [], None, "blank->null"),
    ("nullcol", None, [], None, "blank->null"),
    ("tagonly", None, ["valid_until:2026-12-15"], "2026-12-15", "earliest-tag"),
])
def test_i1_backfill_table(tmp_path, note_id, column, tags, expected, reason):
    from brain.valid_until_backfill import backfill_valid_until, plan_valid_until
    db = tmp_path / "b.db"; _init_db(db)
    _insert(db, note_id, valid_until=column, tags=tags or [])
    if note_id == "badjson":
        conn = sqlite3.connect(db); conn.execute("UPDATE notes SET tags=? WHERE id=?", ('["valid_until:2026-11-01"', note_id)); conn.commit(); conn.close()
    conn = sqlite3.connect(db)
    plan = {r["id"]: r for r in plan_valid_until(conn)}
    assert plan[note_id]["new_value"] == expected, plan[note_id]
    assert plan[note_id]["reason"] == reason, plan[note_id]
    backfill_valid_until(conn); conn.commit()
    assert conn.execute("SELECT valid_until FROM notes WHERE id=?", (note_id,)).fetchone()[0] == expected
    # idempotent: second run changes nothing
    before = conn.execute("SELECT id,valid_until,tags FROM notes ORDER BY id").fetchall()
    backfill_valid_until(conn); conn.commit()
    assert conn.execute("SELECT id,valid_until,tags FROM notes ORDER BY id").fetchall() == before
    conn.close()


# I2/I3/I5 -----------------------------------------------------------------
def test_i2_expired_and_malformed_hidden_on_every_path(env):
    client, db = env
    assert _col(db, "vx-tagpast") == "2026-11-01"  # backfill moved tag into column
    hidden = ("vx-expired", "vx-tagpast", "vx-malformed")
    # search (fresh identity per request: jti replay is rejected)
    rows = client.post("/search/", headers=_emp(client), json={"query": BEACON, "limit": 20}).json()
    ids = {r["note_id"] for r in rows}
    for nid in hidden: assert nid not in ids
    assert {"vx-visible", "vx-noexpiry"} <= ids  # I5 negative control
    # notes/{id}
    for nid in hidden: assert client.get(f"/notes/{nid}", headers=_emp(client)).status_code == 404
    assert client.get("/notes/vx-visible", headers=_emp(client)).status_code == 200
    assert client.get("/notes/vx-noexpiry", headers=_emp(client)).status_code == 200
    # memory recall-path + working-memory
    rp = client.get("/memory/recall-path/vxpath", headers=_emp(client)).json()
    rp_ids = {n["id"] for n in rp["notes"]}
    for nid in hidden: assert nid not in rp_ids
    assert "vx-visible" in rp_ids
    wm = client.get("/memory/working-memory", headers=_emp(client)).json()
    wm_text = json.dumps(wm)
    for nid in hidden: assert nid not in wm_text
    # graph neighbors + graph + hubs + notes-by-category
    nb = client.get("/search/neighbors/vx-visible", headers=_emp(client)).json()
    for nid in hidden: assert nid not in {r["note_id"] for r in nb}
    graph = client.get("/graph", headers=_emp(client)).json()
    for nid in hidden: assert nid not in {n["id"] for n in graph["nodes"]}
    assert "vx-visible" in {n["id"] for n in graph["nodes"]}
    # /links/hubs is portal-blocked for employees (VA audit); either the
    # allowlist 401 or a filtered 200 is acceptable, disclosure is not.
    hubs_resp = client.get("/links/hubs", headers=_emp(client))
    assert hubs_resp.status_code in (200, 401), hubs_resp.text
    if hubs_resp.status_code == 200:
        for nid in hidden: assert nid not in {r["node_id"] for r in hubs_resp.json()}
    for nid in hidden: assert nid not in hubs_resp.text
    nbc = client.get("/memory/notes-by-category", headers=_emp(client), params={"category": "general"}).json()
    for nid in hidden: assert nid not in {n["id"] for n in nbc["notes"]}
    assert "vx-visible" in {n["id"] for n in nbc["notes"]}


def test_i3_malformed_column_fails_closed_unit():
    from brain.access import Identity, note_visible
    ident = Identity(sub="e", uid="e", email="e@x", owner=False, confidential=False,
                     internal=True, projects=(), divisions=(), review_projects=(), review_divisions=())
    base = {"publication_state": "published", "retracted_at": None, "sensitivity": "internal",
            "project_ids": "[]", "reader_grants": "[]", "division": None}
    for bad in ("not-a-date", "20261101", "2026-13-01", "2026-11-01T00:00:00+02:00"):
        assert note_visible(ident, {**base, "valid_until": bad}, date(2026, 11, 2)) is False, bad
    # Class 4 (verification follow-up): any non-NULL non-date, including
    # blank/whitespace, fails closed. Only NULL means no expiry.
    assert note_visible(ident, {**base, "valid_until": "   "}, date(2026, 11, 2)) is False
    assert note_visible(ident, {**base, "valid_until": ""}, date(2026, 11, 2)) is False
    assert note_visible(ident, {**base, "valid_until": None}, date(2026, 11, 2)) is True
    # tag alone (no backfill yet) must NOT hide or expose via tag: column-only
    assert note_visible(ident, {**base, "valid_until": None, "tags": '["valid_until:2026-11-01"]'}, date(2026, 11, 2)) is True


def test_i3_sql_twin_fails_closed(env):
    client, db = env
    from brain.access import Identity, visible_notes_sql
    from brain.database import get_connection
    ident = Identity(sub="emp-reader", uid="e", email="e@x", owner=False, confidential=False,
                     internal=True, projects=(), divisions=(), review_projects=(), review_divisions=())
    sql, params = visible_notes_sql(ident, date(2026, 11, 2))
    conn = get_connection()
    got = {r[0] for r in conn.execute(f"SELECT id FROM notes WHERE {sql}", params).fetchall()}
    for nid in ("vx-expired", "vx-tagpast", "vx-malformed"): assert nid not in got
    assert {"vx-visible", "vx-noexpiry"} <= got


# I4 writers ---------------------------------------------------------------
def _classified(client, **kw):
    body = {"content_hash": "a" * 32, "title": kw.pop("title", "VX writer note"), "body": "writer body",
            "primary_tag": "kind:insight", "secondary_tags": [], "metadata": {"provenance": "muse"}}
    body.update(kw)
    return client.post("/ingest/classified", headers={"Authorization": f"Bearer {ADMIN}"}, json=body)


def test_i4_classified_tag_only_sets_column(env):
    client, db = env
    r = _classified(client, secondary_tags=["valid_until:2026-12-20"])
    assert r.status_code == 200, r.text
    assert _col(db, r.json()["note_id"]) == "2026-12-20"


def test_i4_classified_earliest_of_field_and_tag(env):
    client, db = env
    r = _classified(client, title="VX earliest note", metadata={"provenance": "muse", "valid_until": "2026-12-20"},
                    secondary_tags=["valid_until:2026-11-20", "valid_until:2099-01-01"])
    assert r.status_code == 200, r.text
    assert _col(db, r.json()["note_id"]) == "2026-11-20"


def test_i4_classified_malformed_rejected_nothing_stored(env):
    client, db = env
    conn = sqlite3.connect(db); before = conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]; conn.close()
    for kw in ({"secondary_tags": ["valid_until:not-a-date"]},
               {"metadata": {"provenance": "muse", "valid_until": "20261101"}},
               {"secondary_tags": ["valid_until:"]}):
        r = _classified(client, title="VX bad note", **kw)
        assert 400 <= r.status_code < 500, (kw, r.status_code, r.text)
    conn = sqlite3.connect(db); assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == before; conn.close()


def test_i4_reclassify_tag_sets_column_and_malformed_rejected(env, monkeypatch):
    client, db = env
    from brain.api import ingest as ingest_mod
    from brain.api.ingest import ReclassifyRequest, ingest_reclassify
    monkeypatch.setattr(ingest_mod, "INGEST_CLASSIFIED_TOKEN", "test-token")
    asyncio.run(ingest_reclassify(ReclassifyRequest(note_id="vx-noexpiry", primary_tag="kind:insight",
                                                    secondary_tags=["valid_until:2026-11-10"]), authorization="Bearer " + "test-token"))
    assert _col(db, "vx-noexpiry") == "2026-11-10"
    with pytest.raises(Exception) as exc:
        asyncio.run(ingest_reclassify(ReclassifyRequest(note_id="vx-noexpiry", primary_tag="kind:insight",
                                                        secondary_tags=["valid_until:garbage"]), authorization="Bearer " + "test-token"))
    assert getattr(exc.value, "status_code", 0) and 400 <= exc.value.status_code < 500
    assert _col(db, "vx-noexpiry") == "2026-11-10"


def test_i4_lessons_tag_sets_column_and_malformed_rejected(env, monkeypatch):
    client, db = env
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from brain.api import lessons
    from brain.auth_company import configure_company_vault
    app = FastAPI(); app.include_router(lessons.router); configure_company_vault(app)
    c = TestClient(app, raise_server_exceptions=False)
    conn = sqlite3.connect(db)
    conn.execute("INSERT INTO sessions (id, source, started_at, ended_at) VALUES ('vx-sess','admin','2026-11-02T00:00:00+00:00',NULL)")
    conn.commit(); conn.close()
    r = c.post("/lessons/capture", headers={"Authorization": f"Bearer {ADMIN}"},
               json={"content": "vx lesson with expiry tag", "session_id": "vx-sess", "tags": ["valid_until:2026-12-05"]})
    assert r.status_code == 200, r.text
    assert _col(db, r.json()["note_id"]) == "2026-12-05"
    r2 = c.post("/lessons/capture", headers={"Authorization": f"Bearer {ADMIN}"},
                json={"content": "vx lesson bad expiry", "session_id": "vx-sess", "tags": ["valid_until:nope"]})
    assert 400 <= r2.status_code < 500, r2.text


# I6 dry-run ---------------------------------------------------------------
def test_i6_dry_run_never_writes_and_totals_match(tmp_path):
    from brain.valid_until_backfill import backfill_valid_until, plan_valid_until
    db = tmp_path / "d.db"; _init_db(db)
    _insert(db, "a", valid_until="2026-12-01")
    _insert(db, "b", valid_until=None, tags=["valid_until:2026-11-01"])
    _insert(db, "c", valid_until=None, tags=["valid_until:bad"])
    _insert(db, "d", valid_until="  ")
    before = hashlib.sha256(Path(db).read_bytes()).hexdigest()
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    plan = plan_valid_until(conn); conn.close()
    assert hashlib.sha256(Path(db).read_bytes()).hexdigest() == before
    totals = {}
    for r in plan: totals[r["reason"]] = totals.get(r["reason"], 0) + 1
    conn = sqlite3.connect(db); changed = backfill_valid_until(conn); conn.commit(); conn.close()
    assert sum(totals.values()) == 4 and changed == 3  # b,c,d change; a kept
    assert _col(db, "b") == "2026-11-01" and _col(db, "c") == SENTINEL and _col(db, "d") is None


# --- Pre-review follow-up: classes A-D ------------------------------------

@pytest.mark.parametrize("bad", [
    "２０２６-１１-０１",  # full-width digits
    "٢٠٢٦-١١-٠١",  # Arabic-Indic digits
    " 2026-11-01", "2026-11-01 ", "2026-11-01T00:00:00", "2026-11-01 10:00",
    "2026- 11-01", "2026/11/01",
])
def test_a_strict_dates_fail_closed_everywhere(tmp_path, bad):
    from brain.access import Identity, note_visible
    from brain.note_visibility import resolved_valid_until
    from brain.valid_until_backfill import plan_valid_until, resolve_writer_expiry
    ident = Identity(sub="e", uid="e", email="e@x", owner=False, confidential=False,
                     internal=True, projects=(), divisions=(), review_projects=(), review_divisions=())
    base = {"publication_state": "published", "retracted_at": None, "sensitivity": "internal",
            "project_ids": "[]", "reader_grants": "[]", "division": None}
    assert resolved_valid_until(bad, None) == SENTINEL, bad
    assert note_visible(ident, {**base, "valid_until": bad}, date(2026, 11, 2)) is False, bad
    # SQLite twin (same registered function)
    conn = sqlite3.connect(":memory:")
    conn.create_function("resolved_valid_until", 2, resolved_valid_until, deterministic=True)
    assert conn.execute("SELECT resolved_valid_until(?, NULL)", (bad,)).fetchone()[0] == SENTINEL, bad
    conn.close()
    # backfill and writers agree
    db = tmp_path / "a.db"; _init_db(db); _insert(db, "ax", valid_until=bad)
    conn = sqlite3.connect(db)
    plan = {r["id"]: r for r in plan_valid_until(conn)}; conn.close()
    assert plan["ax"]["new_value"] == SENTINEL and plan["ax"]["reason"] == "malformed->expired", bad
    with pytest.raises(ValueError):
        resolve_writer_expiry(bad, [])


def test_b_migration_failure_rolls_back_and_writes_no_marker(tmp_path):
    from brain.valid_until_backfill import run_valid_until_migration
    db = tmp_path / "m.db"; _init_db(db)
    _insert(db, "n1", valid_until=None, tags=["valid_until:2026-11-01"])
    _insert(db, "n2", valid_until=None, tags=["valid_until:2026-11-01"])
    conn = sqlite3.connect(db)
    conn.execute("CREATE TRIGGER vx_fail BEFORE UPDATE ON notes WHEN OLD.id='n2' BEGIN SELECT RAISE(ABORT, 'injected'); END")
    conn.commit()
    with pytest.raises(Exception):
        run_valid_until_migration(conn)
    assert conn.execute("SELECT valid_until FROM notes WHERE id='n1'").fetchone()[0] is None
    try:
        markers = conn.execute("SELECT COUNT(*) FROM schema_migrations WHERE name='vx-valid-until-column'").fetchone()[0]
    except sqlite3.OperationalError:
        markers = 0  # the marker table itself rolled back with the transaction
    assert markers == 0
    conn.close()


def test_b_migration_runs_once_and_never_overwrites_later_edits(tmp_path):
    from brain.valid_until_backfill import run_valid_until_migration
    db = tmp_path / "m2.db"; _init_db(db)
    _insert(db, "n1", valid_until=None, tags=["valid_until:2026-11-01"])
    conn = sqlite3.connect(db)
    assert run_valid_until_migration(conn) == 1
    assert conn.execute("SELECT valid_until FROM notes WHERE id='n1'").fetchone()[0] == "2026-11-01"
    conn.execute("UPDATE notes SET valid_until='2026-12-31' WHERE id='n1'"); conn.commit()
    assert run_valid_until_migration(conn) == 0
    assert conn.execute("SELECT valid_until FROM notes WHERE id='n1'").fetchone()[0] == "2026-12-31"
    conn.close()


def test_c_classified_primary_tag_only_expiry(env):
    client, db = env
    r = _classified(client, title="VX primary tag expiry", primary_tag="valid_until:2026-12-20")
    assert r.status_code == 200, r.text
    assert _col(db, r.json()["note_id"]) == "2026-12-20"
    conn = sqlite3.connect(db); before = conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]; conn.close()
    r2 = _classified(client, title="VX primary tag bad", primary_tag="valid_until:nope")
    assert 400 <= r2.status_code < 500, r2.text
    conn = sqlite3.connect(db); assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == before; conn.close()


def test_c_document_metadata_tags_reach_worker_note(env, monkeypatch):
    client, db = env
    from brain.workers import ingest_worker as IW
    from brain.utils import classification as C
    captured = []
    monkeypatch.setattr(IW, "_create_note", lambda **kw: captured.append(kw))
    monkeypatch.setattr(IW, "classify", lambda content, metadata: C.ClassificationResult(
        primary_tag="subject:acme", secondary_tags=[], hub_id=None, confidence=0.95, backend="test"), raising=False)
    monkeypatch.setattr(IW, "score_salience", lambda content, metadata, tag: C.SalienceResult(strength=6.0), raising=False)
    body = "A document body long enough to pass the section length gate for ingest. " * 2
    asyncio.run(IW.process_artifact({"type": "text", "content": body, "source_url": None,
                                     "metadata": json.dumps({"author": "muse", "tags": ["valid_until:2026-11-05"]})}))
    assert captured and any("valid_until:2026-11-05" in (kw.get("tags") or []) for kw in captured), captured


def test_c_worker_create_note_sets_column_from_tags(env, monkeypatch):
    client, db = env
    from brain.workers import ingest_worker as IW
    monkeypatch.setattr("brain.utils.anchor.resolve_fallback_anchor", lambda *a, **k: None)
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE IF NOT EXISTS vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding TEXT)")
    conn.commit(); conn.close()
    IW._create_note(title="VX worker note", body="worker body", category="general",
                    tags=["valid_until:2026-11-06"], provenance="muse")
    conn = sqlite3.connect(db)
    row = conn.execute("SELECT valid_until FROM notes WHERE title='VX worker note'").fetchone(); conn.close()
    assert row and row[0] == "2026-11-06"


def test_c_bulk_ingest_write_note_sets_column(env):
    client, db = env
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import bulk_ingest as BI
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE IF NOT EXISTS vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding TEXT)")
    conn.commit(); conn.close()
    BI.write_note(note_id="vx-bulk-1", title="VX bulk", body="bulk body", primary_tag="kind:insight",
                  secondary_tags=["valid_until:2026-11-07"], hub_id=None, strength=5.0,
                  decay_factor=1.0, run_id="vx", source_url=None)
    assert _col(db, "vx-bulk-1") == "2026-11-07"


def test_c_company_session_insight_sets_column(env):
    client, db = env
    conn = sqlite3.connect(db)
    conn.execute("INSERT INTO sessions (id, source, started_at, ended_at) VALUES ('vx-sess-c','admin','2026-11-02T00:00:00+00:00',NULL)")
    conn.commit(); conn.close()
    r = client.post("/sessions/vx-sess-c/insight", headers={"Authorization": f"Bearer {ADMIN}"},
                    json={"content": "vx company insight with expiry", "tags": ["valid_until:2026-12-09"]})
    assert r.status_code == 200, r.text
    conn = sqlite3.connect(db)
    rows = conn.execute("SELECT valid_until FROM notes WHERE body LIKE 'vx company insight%'").fetchall(); conn.close()
    assert rows and all(row[0] == "2026-12-09" for row in rows), rows


def test_d_session_insight_malformed_persists_nothing(env):
    client, db = env
    conn = sqlite3.connect(db)
    conn.execute("INSERT INTO sessions (id, source, started_at, ended_at) VALUES ('vx-sess-d','admin','2026-11-02T00:00:00+00:00',NULL)")
    conn.commit()
    def counts():
        return tuple(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                     for t in ("notes", "session_artifacts", "ingest_queue"))
    before = counts(); conn.close()
    r = client.post("/sessions/vx-sess-d/insight", headers={"Authorization": f"Bearer {ADMIN}"},
                    json={"content": "vx bad insight expiry", "tags": ["valid_until:nope"]})
    assert r.status_code == 400, r.text
    conn = sqlite3.connect(db)
    after = tuple(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                  for t in ("notes", "session_artifacts", "ingest_queue")); conn.close()
    assert after == before


# --- Verification follow-up: classes 1-5 ----------------------------------

def test_1_scan_failure_raises_and_migration_marks_nothing(tmp_path):
    from brain.valid_until_backfill import plan_valid_until, run_valid_until_migration
    conn = sqlite3.connect(tmp_path / "s.db")
    conn.execute("CREATE TABLE notes (id TEXT PRIMARY KEY, valid_until TEXT)")  # no tags column
    conn.execute("INSERT INTO notes VALUES ('n1', NULL)"); conn.commit()
    with pytest.raises(Exception):
        plan_valid_until(conn)
    with pytest.raises(Exception):
        run_valid_until_migration(conn)
    # marker table may exist, but no completion marker was written
    try:
        n = conn.execute("SELECT COUNT(*) FROM schema_migrations WHERE name='vx-valid-until-column'").fetchone()[0]
    except sqlite3.OperationalError:
        n = 0
    assert n == 0
    conn.close()


def test_3_newline_and_raw_tag_space_are_malformed():
    from brain.note_visibility import resolved_valid_until
    from brain.valid_until_backfill import resolve_writer_expiry
    assert resolved_valid_until("2099-01-01\n", None) == SENTINEL
    assert resolved_valid_until("2099-01-01\r\n", None) == SENTINEL
    with pytest.raises(ValueError):
        resolve_writer_expiry(None, ["valid_until: 2099-01-01"])
    with pytest.raises(ValueError):
        resolve_writer_expiry("2099-01-01\n", [])
    with pytest.raises(ValueError):
        resolve_writer_expiry(None, ["valid_until:2099-01-01 "])


def test_3_pre1970_tag_plus_malformed_column_stable_and_startup_ok(tmp_path):
    """VX2.3: malformed-ness comes from the raw inputs at migration time.

    The migration (marker-guarded) maps column "bad" -> sentinel once and
    never reruns; a legitimate 1970-01-01 column plus a 1969 tag follows
    the earliest-date rule instead.
    """
    from brain.valid_until_backfill import effective_valid_until, run_valid_until_migration
    db = tmp_path / "p.db"; _init_db(db)
    _insert(db, "old", valid_until="bad", tags=["valid_until:1969-12-31"])
    conn = sqlite3.connect(db)
    assert run_valid_until_migration(conn) == 1
    assert conn.execute("SELECT valid_until FROM notes WHERE id='old'").fetchone()[0] == SENTINEL
    assert run_valid_until_migration(conn) == 0  # marker: never reruns
    assert conn.execute("SELECT valid_until FROM notes WHERE id='old'").fetchone()[0] == SENTINEL
    conn.close()
    # legitimate sentinel-valued column: earliest wins
    assert effective_valid_until("1970-01-01", ["valid_until:1969-12-31"]) == ("1969-12-31", "earliest-tag")


def test_4_writer_blank_field_stores_null(env):
    client, db = env
    r = _classified(client, title="VX blank field", metadata={"provenance": "muse", "valid_until": "   "})
    assert r.status_code == 200, r.text
    assert _col(db, r.json()["note_id"]) is None


def test_4_blank_column_hidden_via_sql_twin(tmp_path):
    from brain.access import Identity, visible_notes_sql
    from brain.note_visibility import resolved_valid_until
    conn = sqlite3.connect(tmp_path / "b.db")
    conn.create_function("resolved_valid_until", 2, resolved_valid_until, deterministic=True)
    conn.execute("""CREATE TABLE notes (id TEXT, publication_state TEXT, retracted_at TEXT,
                    valid_until TEXT, tags TEXT, sensitivity TEXT, project_ids TEXT,
                    division TEXT, reader_grants TEXT)""")
    for nid, vu in (("blank", ""), ("space", "   "), ("ok", None)):
        conn.execute("INSERT INTO notes VALUES (?, 'published', NULL, ?, '[]', 'internal', '[]', NULL, '[]')", (nid, vu))
    conn.commit()
    ident = Identity(sub="e", uid="e", email="e@x", owner=False, confidential=False,
                     internal=True, projects=(), divisions=(), review_projects=(), review_divisions=())
    sql, params = visible_notes_sql(ident, date(2026, 11, 2))
    got = {r[0] for r in conn.execute(f"SELECT id FROM notes WHERE {sql}", params).fetchall()}
    assert got == {"ok"}, got
    conn.close()


def test_5_two_connections_race_migration(tmp_path):
    import threading
    from brain.valid_until_backfill import run_valid_until_migration
    db = tmp_path / "race.db"; _init_db(db)
    _insert(db, "r1", valid_until=None, tags=["valid_until:2026-11-01"])
    errors = []
    b_done = threading.Event()
    state = {"paused": False}
    guard = threading.Lock()

    class SlowConn(sqlite3.Connection):
        def execute(self, sql, params=()):
            cur = super().execute(sql, params)
            if "SELECT 1 FROM schema_migrations" in sql:
                with guard:
                    first = not state["paused"]
                    state["paused"] = True
                if first:
                    # First caller pauses after its marker check. With the
                    # write lock held, the second caller cannot complete
                    # until the first commits; without it, it races ahead
                    # and the first caller's marker insert collides.
                    b_done.wait(timeout=3)
            return cur

    def run():
        try:
            conn = sqlite3.connect(db, timeout=15, factory=SlowConn)
            conn.execute("PRAGMA busy_timeout=15000")
            run_valid_until_migration(conn); conn.close()
            b_done.set()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
            b_done.set()
    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert errors == [], errors
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT valid_until FROM notes WHERE id='r1'").fetchone()[0] == "2026-11-01"
    assert conn.execute("SELECT COUNT(*) FROM schema_migrations WHERE name='vx-valid-until-column'").fetchone()[0] == 1
    conn.close()


def test_2_backfill_domain_tags_sets_column(tmp_path, monkeypatch):
    from tests.test_company_vault_repair import _bind_db
    db = tmp_path / "d.db"; _init_db(db)
    _insert(db, "dt1", valid_until=None, tags=["kind:old"])
    _bind_db(monkeypatch, db)
    from brain.database import _invalidate_connection; _invalidate_connection()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import backfill_domain_tags
    backfill_domain_tags.apply_update(note_id="dt1", new_tags=["kind:insight", "valid_until:2026-11-01"],
                                      new_category="insight", new_strength=4.0, hub_id=None, run_id="vx")
    assert _col(db, "dt1") == "2026-11-01"
    _invalidate_connection()


def test_2_scan_projects_sql_carries_column():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import scan_projects
    note = {"id": "sp1", "title": "t", "category": "general", "body": "b",
            "tags": json.dumps(["valid_until:2026-11-03"]), "strength": 5.0,
            "created_at": "2026-01-01", "updated_at": "2026-01-01"}
    sql, inserted, skipped = scan_projects.build_sql_script([note], set())
    assert inserted == 1 and "valid_until" in sql and "2026-11-03" in sql


import re as _re

_NOTES_WRITE_RE = _re.compile(
    r"(INSERT(?:\s+OR\s+\w+)?\s+INTO|UPDATE|REPLACE\s+INTO)\s+"
    r"(?:main\.)?[\"'`\[]?notes[\"'`\]]?\b", _re.I)


def test_2_architecture_no_raw_tags_write_outside_write_layer():
    root = Path(__file__).resolve().parents[1]
    write_layer = {
        "brain/note_writes.py",
        "brain/api/ingest.py", "brain/api/lessons.py", "brain/workers/ingest_worker.py",
        "brain/workers/categorization_worker.py", "brain/migrate.py",
        "scripts/bulk_ingest.py", "scripts/backfill_domain_tags.py", "scripts/seed_hubs.py",
        "scripts/import_missing_mem.py", "scripts/scan_projects.py", "scripts/promote_facets.py",
    }
    helpers = ("resolve_writer_expiry", "expiry_from_tags", "column_value_for_tags",
               "sync_note_expiry", "backfill_valid_until")
    pattern = _NOTES_WRITE_RE
    flagged = {}
    for base in (root / "brain", root / "scripts"):
        for path in sorted(base.rglob("*.py")):
            text = path.read_text(encoding="utf-8", errors="ignore")
            for m in pattern.finditer(text):
                # Only the SET clause / column list counts: a `tags` mention
                # later in the file (or in a WHERE clause) is not a tags write.
                head = text[m.start():m.start() + 500].split("WHERE")[0]
                if "tags" in head:
                    flagged.setdefault(path.relative_to(root).as_posix(), text)
    outside = {f for f in flagged if f not in write_layer}
    assert outside == set(), f"raw notes tags writes outside the write layer: {sorted(outside)}"
    for f in flagged:
        assert any(h in flagged[f] for h in helpers), f"{f} writes tags without the write-layer helper"


# --- VX2 -------------------------------------------------------------------

def test_vx2_case_insensitive_prefix_backfill_writer_and_hidden(tmp_path):
    from brain.access import Identity, note_visible
    from brain.valid_until_backfill import backfill_valid_until, resolve_writer_expiry
    db = tmp_path / "ci.db"; _init_db(db)
    _insert(db, "caps", valid_until=None, tags=["VALID_UNTIL:2026-11-01"])
    _insert(db, "mixed", valid_until=None, tags=["Valid_Until:2099-01-01", "valid_until:2026-11-01"])
    conn = sqlite3.connect(db); backfill_valid_until(conn); conn.commit(); conn.close()
    assert _col(db, "caps") == "2026-11-01"
    assert _col(db, "mixed") == "2026-11-01"  # earliest across case variants
    ident = Identity(sub="e", uid="e", email="e@x", owner=False, confidential=False,
                     internal=True, projects=(), divisions=(), review_projects=(), review_divisions=())
    base = {"publication_state": "published", "retracted_at": None, "sensitivity": "internal",
            "project_ids": "[]", "reader_grants": "[]", "division": None}
    assert note_visible(ident, {**base, "valid_until": "2026-11-01"}, date(2026, 11, 2)) is False
    assert resolve_writer_expiry(None, ["VaLiD_UnTiL:2026-12-01"]) == "2026-12-01"
    with pytest.raises(ValueError):  # value still strict and untrimmed
        resolve_writer_expiry(None, ["VALID_UNTIL: 2026-12-01"])


def test_vx2_apply_update_malformed_raises_and_row_unchanged(tmp_path, monkeypatch):
    from tests.test_company_vault_repair import _bind_db
    db = tmp_path / "vx2.db"; _init_db(db)
    _insert(db, "vx2n", valid_until=None, tags=["kind:old"])
    _bind_db(monkeypatch, db)
    from brain.database import _invalidate_connection; _invalidate_connection()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import backfill_domain_tags
    conn = sqlite3.connect(db)
    before = conn.execute("SELECT tags, category, valid_until FROM notes WHERE id='vx2n'").fetchone(); conn.close()
    with pytest.raises(ValueError):
        backfill_domain_tags.apply_update(note_id="vx2n", new_tags=["kind:insight", "valid_until:nope"],
                                          new_category="insight", new_strength=4.0, hub_id=None, run_id="vx2")
    conn = sqlite3.connect(db)
    after = conn.execute("SELECT tags, category, valid_until FROM notes WHERE id='vx2n'").fetchone(); conn.close()
    assert after == before
    _invalidate_connection()


def test_vx2_write_layer_helpers_raise_on_malformed(tmp_path):
    from brain.valid_until_backfill import column_value_for_tags, sync_note_expiry
    with pytest.raises(ValueError):
        column_value_for_tags(["valid_until:nope"])
    db = tmp_path / "h.db"; _init_db(db); _insert(db, "hn", valid_until=None)
    conn = sqlite3.connect(db)
    with pytest.raises(ValueError):
        sync_note_expiry(conn, "hn", ["valid_until:nope"])
    conn.rollback(); conn.close()


def test_vx2_architecture_catches_quoted_table_names():
    pattern = _NOTES_WRITE_RE
    for stmt in (
        'UPDATE notes SET tags = ? WHERE id = ?',
        'UPDATE "notes" SET tags = ? WHERE id = ?',
        "UPDATE [notes] SET tags = ? WHERE id = ?",
        "UPDATE `notes` SET tags = ? WHERE id = ?",
        "UPDATE main.notes SET tags = ? WHERE id = ?",
        'INSERT INTO "notes" (id, tags) VALUES (?, ?)',
    ):
        assert pattern.search(stmt), stmt


# --- VX2 verification follow-up: synchronous writers reject ---------------

def test_vx2b_bulk_write_note_malformed_raises_and_persists_nothing(env):
    client, db = env
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import bulk_ingest as BI
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE IF NOT EXISTS vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding TEXT)")
    conn.commit()
    def counts():
        return tuple(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                     for t in ("notes", "chunks", "vec_chunks_v2"))
    before = counts(); conn.close()
    with pytest.raises(ValueError):
        BI.write_note(note_id="vx-bulk-bad", title="VX bulk bad", body="bulk body",
                      primary_tag="kind:insight", secondary_tags=["valid_until:nope"],
                      hub_id=None, strength=5.0, decay_factor=1.0, run_id="vx2", source_url=None)
    conn = sqlite3.connect(db)
    after = tuple(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                  for t in ("notes", "chunks", "vec_chunks_v2")); conn.close()
    assert after == before


def test_vx2b_bulk_caller_reports_failed_not_written(env, monkeypatch):
    client, db = env
    import sys
    from types import SimpleNamespace
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import bulk_ingest as BI
    from source_adapters import ExtractedItem
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE IF NOT EXISTS vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding TEXT)")
    conn.commit(); before = conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]; conn.close()
    monkeypatch.setattr(BI, "classify", lambda *a, **k: SimpleNamespace(
        primary_tag="subject:test", secondary_tags=["valid_until:nope"], hub_id=None,
        confidence=0.99, rationale="stub"))
    monkeypatch.setattr(BI, "score_salience", lambda *a, **k: SimpleNamespace(strength=5.0, decay_factor=1.0, rationale=None))
    body = "# Title\n\n" + ("real body text " * 40)
    item = ExtractedItem(content=body, metadata={"source_path": "/tmp/vx2b.md"})
    decisions = BI.process_extracted_item(item, run_id="vx2", live=True, completed_hashes=set())
    assert decisions and all(d.written is False for d in decisions), decisions
    assert all((d.skipped_reason or "").startswith("write_error") for d in decisions), decisions
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == before; conn.close()
