"""Structured session writes and the skill kind: taxonomy, ingest, links, search."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from brain import database
from brain.api import brief as brief_api
from brain.api import search as search_api
from brain.api import sessions as sessions_api
from brain.api import stuck as stuck_api
from brain.api.freshness import DURABLE_FRESHNESS_CATEGORIES
from brain.models import BriefResponse, SearchResult
from brain.utils.ingest_hygiene import DURABLE_CATEGORIES
from brain.workers import ingest_worker as IW
from brain.workers import link_worker as LW

NOW = datetime.now(timezone.utc)


def _permit_typed_relations(conn):
    sql = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='links'"
    ).fetchone()[0]
    if "solution_to" in sql:
        return
    conn.executescript(
        """
        CREATE TABLE links_typed_new (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id TEXT NOT NULL,
            target_id TEXT NOT NULL,
            relation TEXT NOT NULL DEFAULT 'related_to',
            base_strength REAL NOT NULL DEFAULT 0.5,
            reinforcement REAL NOT NULL DEFAULT 0.0,
            effective_strength REAL NOT NULL DEFAULT 0.5,
            decay_factor REAL NOT NULL DEFAULT 1.0,
            traversal_count INTEGER NOT NULL DEFAULT 0,
            last_traversed TEXT,
            created_at TEXT NOT NULL,
            provenance TEXT NOT NULL DEFAULT 'unknown',
            evidence_json TEXT NOT NULL DEFAULT '{}',
            created_by_run_id TEXT,
            UNIQUE(source_id, target_id, relation)
        );
        INSERT INTO links_typed_new (source_id, target_id, relation, base_strength,
            reinforcement, effective_strength, decay_factor, traversal_count,
            last_traversed, created_at, provenance, evidence_json, created_by_run_id)
        SELECT source_id, target_id, relation, base_strength, reinforcement,
            effective_strength, decay_factor, traversal_count, last_traversed,
            created_at, provenance, evidence_json, created_by_run_id FROM links;
        DROP TABLE links;
        ALTER TABLE links_typed_new RENAME TO links;
        CREATE INDEX idx_links_source ON links(source_id);
        CREATE INDEX idx_links_target ON links(target_id);
        """
    )
    conn.commit()


@pytest.fixture
def vault(tmp_path, monkeypatch):
    path = tmp_path / "brain.db"
    database._invalidate_connection()
    monkeypatch.setattr(database, "DB_PATH", path)
    for name in ("COMPANY_VAULT", "SEARCH_MIN_VEC_SIM", "SEARCH_MIN_BM25_SCORE"):
        monkeypatch.delenv(name, raising=False)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        (Path(__file__).parents[1] / "brain/schema.sql").read_text("utf-8")
    )
    _permit_typed_relations(conn)
    monkeypatch.setattr(search_api, "embed", lambda _: [0.0])
    monkeypatch.setattr(search_api, "_vec_knn", lambda *_: [])
    app = FastAPI()
    app.include_router(search_api.router)
    app.include_router(brief_api.router)
    app.include_router(sessions_api.router)
    with TestClient(app) as client:
        yield client, conn
    conn.close()
    database._invalidate_connection()


def add_note(conn, nid, **fields):
    ts = (NOW - timedelta(days=1)).isoformat()
    values = dict(id=nid, title=nid, body="common body text", created_at=ts, updated_at=ts)
    values.update(fields)
    conn.execute(
        f"INSERT INTO notes ({','.join(values)}) VALUES ({','.join('?' for _ in values)})",
        tuple(values.values()),
    )
    conn.execute(
        "INSERT INTO chunks(note_id,title,body) VALUES (?,?,?)",
        (nid, values["title"], values["body"]),
    )
    conn.commit()


def add_link(conn, source, target, relation="related_to"):
    conn.execute(
        "INSERT INTO links(source_id, target_id, relation, effective_strength, created_at, provenance)"
        " VALUES (?, ?, ?, 1.0, ?, 'manual')",
        (source, target, relation, NOW.isoformat()),
    )
    conn.commit()


# ---------------------------------------------------------------------------
# Taxonomy / durable sets / search weights
# ---------------------------------------------------------------------------

def test_skill_kind_in_taxonomy_and_durable_sets():
    from brain.utils.classification import load_taxonomy

    kinds = load_taxonomy(force=True).axes["kind"]["values"]
    assert "skill" in kinds
    assert "Reusable agent skill definition" in kinds["skill"]["description"]
    assert kinds["skill"]["examples"]
    assert "skill" in DURABLE_FRESHNESS_CATEGORIES
    assert "skill" in DURABLE_CATEGORIES
    assert search_api.KIND_UTILITY_WEIGHTS["skill"] == 1.20


def test_search_result_applicable_skills_contract():
    hit = SearchResult(note_id="p1", title="t", category="problem", score=1.0)
    assert "applicable_skills" not in hit.model_dump()
    hit.applicable_skills = [{"note_id": "s1", "title": "S", "snippet": "x", "path": None}]
    assert hit.model_dump()["applicable_skills"][0]["note_id"] == "s1"
    hit._contract_v3 = True
    assert "applicable_skills" not in hit.model_dump()
    assert BriefResponse(scope="x").applicable_skills == []


# ---------------------------------------------------------------------------
# InsightRequest structured validation
# ---------------------------------------------------------------------------

def test_insight_request_backward_compatible_defaults():
    req = sessions_api.InsightRequest(content="hello world insight")
    assert req.tags == [] and req.kind is None and req.applies_to_ids == []


def test_insight_structured_normalization_and_rejection():
    req = sessions_api.InsightRequest(
        content="body text here",
        kind=" SKILLS ",
        scope=" Neural Vault ",
        title="  My Title  ",
        valid_until="2030-01-01",
    )
    sessions_api._normalize_insight_structured(req)
    assert req.kind == "skill"
    assert req.scope == "neural-vault"
    assert req.title == "My Title"
    assert req.valid_until == "2030-01-01"

    bad_kind = sessions_api.InsightRequest(content="x body", kind="bogus-kind")
    with pytest.raises(HTTPException) as exc:
        sessions_api._normalize_insight_structured(bad_kind)
    assert exc.value.status_code == 400
    assert "skill" in str(exc.value.detail)

    bad_date = sessions_api.InsightRequest(content="x body", valid_until="not-a-date")
    with pytest.raises(HTTPException) as exc2:
        sessions_api._normalize_insight_structured(bad_date)
    assert exc2.value.status_code == 400

    bad_scope = sessions_api.InsightRequest(content="x body", scope="a" * 81)
    with pytest.raises(HTTPException) as exc3:
        sessions_api._normalize_insight_structured(bad_scope)
    assert exc3.value.status_code == 400

    surrogate = sessions_api.InsightRequest(content="x body", title="\ud800bad")
    with pytest.raises(HTTPException) as exc4:
        sessions_api._normalize_insight_structured(surrogate)
    assert exc4.value.status_code == 422


def test_session_insight_stores_source_url_and_structured_metadata(monkeypatch):
    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    writes = []

    def fake_write(sql, params=()):
        writes.append((sql, params))
        return 42

    monkeypatch.setattr(sessions_api, "write_query", fake_write)
    monkeypatch.setattr(sessions_api, "read_query", lambda *a, **k: [])
    captured = {}

    async def fake_sync(**kw):
        captured.update(kw)
        return None

    monkeypatch.setattr(sessions_api, "_company_sync_lesson", fake_sync)
    req = sessions_api.InsightRequest(
        content="Skill body content for the vault",
        tags=["t1"],
        title="Skill Title",
        kind="skills",
        scope="Neural Vault",
        source_url="https://example.test/skill",
        valid_until="2030-01-01",
        applies_to_ids=["prob1"],
    )
    out = asyncio.run(sessions_api.session_insight("sess1", req))
    assert out["artifact_id"] == 42
    insert_sql, params = writes[0]
    assert "source_url" in insert_sql
    assert params[2] == "https://example.test/skill"
    meta = json.loads(params[3])
    assert meta["kind"] == "skill"
    assert meta["scope"] == "neural-vault"
    assert meta["title"] == "Skill Title"
    assert meta["valid_until"] == "2030-01-01"
    assert meta["applies_to_ids"] == ["prob1"]
    # Company sync falls back cleanly: skill is not a lessons.py kind.
    assert captured["kind"] == "insight"
    assert captured["title"] == "Skill Title"
    assert captured["source_url"] == "https://example.test/skill"
    assert captured["applies_to"] == "neural-vault"


# ---------------------------------------------------------------------------
# ingest_worker structured handling
# ---------------------------------------------------------------------------

def _stub_classify(monkeypatch, captured):
    monkeypatch.setattr(IW, "_async_categorization_enabled", lambda: True)
    monkeypatch.setattr(
        IW, "_create_note", lambda **kw: captured.append(kw) or "new_note"
    )
    cls = SimpleNamespace(
        primary_tag="kind:lesson", secondary_tags=["practice:product"], hub_id=None, confidence=0.95
    )
    monkeypatch.setattr(IW, "classify", lambda *a, **k: cls)
    monkeypatch.setattr(IW, "score_salience", lambda *a, **k: SimpleNamespace(strength=5.0))
    monkeypatch.setattr(IW, "_create_structured_links_in_tx", lambda *a, **k: None)


def test_ingest_insight_explicit_skill_kind_wins(monkeypatch):
    captured = []
    _stub_classify(monkeypatch, captured)
    meta = {
        "author": "codex",
        "tags": ["kind:lesson"],
        "title": "Explicit Title",
        "kind": "skills",
        "scope": "Neural Vault",
        "valid_until": "2030-01-01",
    }
    asyncio.run(IW.process_artifact({
        "type": "insight",
        "content": "A reusable skill workflow for vault writes and verification loops.",
        "source_url": None,
        "metadata": json.dumps(meta),
    }))
    assert len(captured) == 1
    kw = captured[0]
    assert kw["category"] == "skill"
    assert kw["title"] == "Explicit Title"
    assert kw["enqueue_categorization"] is False
    assert kw["valid_until"] == "2030-01-01"
    assert "kind:skill" in kw["tags"] and "kind:lesson" not in kw["tags"]
    assert "scope:neural-vault" in kw["tags"]
    assert "valid_until:2030-01-01" in kw["tags"]


def test_create_structured_links_orientations_and_safety(vault):
    _client, conn = vault
    add_note(conn, "prob1", category="problem")
    add_note(conn, "old1", category="finding")
    add_note(conn, "contra1", category="finding")
    add_note(conn, "target1", category="problem")
    add_note(conn, "dead1", category="problem", retracted_at=NOW.isoformat())
    add_note(conn, "hub_neural_vault", category="entity")
    add_note(conn, "new_note", category="skill")
    fields = {
        "resolves_note_id": "prob1",
        "supersedes_note_id": "old1",
        "contradicts_note_id": "contra1",
        "applies_to_ids": ["target1", "dead1", "missing1", "new_note"],
        "scope": "neural_vault",
    }
    with database.transaction(immediate=True) as tx:
        IW._create_structured_links_in_tx(
            tx, "new_note", fields, now=NOW.isoformat(), writer_ctx=None
        )
    rows = conn.execute(
        "SELECT source_id, target_id, relation, provenance, base_strength,"
        " effective_strength, reinforcement, decay_factor, traversal_count FROM links"
    ).fetchall()
    got = {(r[0], r[1], r[2]) for r in rows}
    assert ("new_note", "prob1", "solution_to") in got
    assert ("old1", "new_note", "superseded_by") in got
    assert ("new_note", "contra1", "contradicts") in got
    assert ("new_note", "target1", "applies_to") in got
    assert ("new_note", "hub_neural_vault", "applies_to") in got
    assert all(r[1] != "dead1" and r[0] != "dead1" for r in rows)
    assert all(r[1] != "missing1" for r in rows)
    # Self-links skipped: no edge from new_note to itself.
    assert ("new_note", "new_note", "applies_to") not in got
    for r in rows:
        if r[3] == "manual":
            assert r[4] == 1.0 and r[5] == 1.0 and r[6] == 0.0 and r[7] == 1.0 and r[8] == 0


# ---------------------------------------------------------------------------
# Search / brief surfacing
# ---------------------------------------------------------------------------

def test_search_applicable_skills_and_skills_category_alias(vault):
    client, conn = vault
    add_note(
        conn, "prob1", title="Widget failure", category="problem",
        body="widget failure alpha-topic details here",
    )
    add_note(
        conn, "skill1", title="Widget skill", category="skill",
        body="Widget skill workflow Path: skills/widget/SKILL.md please",
        tags=json.dumps(["kind:skill"]),
    )
    add_link(conn, "skill1", "prob1", "applies_to")

    edges = search_api._bulk_typed_edges(["prob1"])
    assert "skill1" in edges["prob1"]["applies_to"]

    resp = client.post("/search/", json={
        "query": "widget failure", "limit": 5, "record_ledger": False,
    })
    assert resp.status_code == 200, resp.text
    hits = {h["note_id"]: h for h in resp.json()}
    assert "prob1" in hits
    skills = hits["prob1"].get("applicable_skills") or []
    assert [s["note_id"] for s in skills] == ["skill1"]
    assert skills[0]["path"] == "skills/widget/SKILL.md"

    alias = client.post("/search/", json={
        "query": "widget skill", "limit": 5, "category": "skills",
        "record_ledger": False,
    })
    assert alias.status_code == 200, alias.text
    alias_hits = alias.json()
    assert alias_hits and all(h["category"] == "skill" for h in alias_hits)


def test_brief_applicable_skills(vault):
    client, conn = vault
    add_note(
        conn, "prob1", title="Alpha problem", category="problem",
        body="alpha-topic problem details",
    )
    add_note(
        conn, "skill1", title="Alpha skill", category="skill",
        body="linked skill body",
    )
    add_note(
        conn, "skill2", title="Scoped skill", category="skill",
        body="alpha-topic scoped skill body",
    )
    add_link(conn, "skill1", "prob1", "applies_to")
    resp = client.post("/brief/", json={"scope": "alpha-topic", "limit": 5})
    assert resp.status_code == 200, resp.text
    data = resp.json()
    ids = [s["note_id"] for s in data.get("applicable_skills") or []]
    assert "skill1" in ids and "skill2" in ids
    assert len(ids) == len(set(ids))


# ---------------------------------------------------------------------------
# Stuck rescue skills
# ---------------------------------------------------------------------------

def test_stuck_skills_linked_first_then_terms(vault):
    _client, conn = vault
    add_note(conn, "matched1", title="Help", category="failed-path", body="SQLITE_BUSY lock")
    add_note(conn, "skill_linked", title="Linked skill", category="skill", body="linked body")
    add_note(
        conn, "skill_fts", title="Busy skill", category="skill",
        body="SQLITE_BUSY deadlock recovery skill body",
    )
    add_link(conn, "skill_linked", "matched1", "applies_to")
    skills = stuck_api._skills({"sqlite_busy", "deadlock"}, ["matched1"])
    assert 1 <= len(skills) <= 2
    assert skills[0]["note_id"] == "skill_linked"
    assert all(s["category"] == "skill" for s in skills)


# ---------------------------------------------------------------------------
# Link worker skill orientation
# ---------------------------------------------------------------------------

def test_link_worker_skill_pair_applies_to_bypassing_related_cap(monkeypatch):
    notes = [
        {"id": "skill1", "title": "Skill", "body": "alpha beta gamma delta",
         "category": "skill", "is_cluster": 0,
         "updated_at": NOW.isoformat(), "created_at": NOW.isoformat()},
        {"id": "prob1", "title": "Problem", "body": "alpha beta gamma delta",
         "category": "problem", "is_cluster": 0,
         "updated_at": NOW.isoformat(), "created_at": NOW.isoformat()},
    ]
    writes = []

    def fake_read(sql, params=()):
        if "SELECT id, title, body, category, is_cluster" in sql:
            return list(notes)
        if "SELECT source_id, target_id FROM links" in sql:
            return []
        if "relation = 'related_to'" in sql:
            return [{"id": "skill1", "deg": 20}, {"id": "prob1", "deg": 20}]
        if "SUM(c) AS deg" in sql:
            return [{"id": "skill1", "deg": 1}, {"id": "prob1", "deg": 1}]
        if "COUNT(*) as cnt" in sql:
            return [{"cnt": 0}]
        return []

    def fake_write(sql, params=()):
        writes.append((sql, params))
        return 1

    monkeypatch.setattr(LW, "read_query", fake_read)
    monkeypatch.setattr(LW, "write_query", fake_write)
    monkeypatch.setattr(LW, "_save_last_run", lambda: None)
    monkeypatch.setattr(LW, "_read_last_run", lambda: None)
    monkeypatch.setattr(LW, "_get_nlp", lambda: object())
    monkeypatch.setattr(LW, "_vec_has_index", lambda: False)
    monkeypatch.setattr(
        LW, "_get_fts_candidates",
        lambda nid, body, limit=100: ["prob1"] if nid == "skill1" else ["skill1"],
    )
    monkeypatch.setattr(LW, "_extract_weighted_tokens", lambda text: {"alpha": 1.0})
    monkeypatch.setattr(LW, "_compute_weighted_similarity", lambda a, b: 0.9)
    monkeypatch.setattr(LW, "_extract_shared_nouns", lambda a, b: ["alpha", "beta"])

    async def fake_decay():
        return {"updated": 0}

    monkeypatch.setattr("brain.api.links.apply_decay", fake_decay)
    created = asyncio.run(LW.run_link_discovery())
    assert created >= 1
    triples = {
        (params[0], params[1], params[2])
        for _sql, params in writes
        if params and len(params) >= 3 and isinstance(params[2], str)
    }
    assert ("skill1", "prob1", "applies_to") in triples
    assert ("skill1", "prob1", "related_to") not in triples
    assert ("prob1", "skill1", "related_to") not in triples


# ---------------------------------------------------------------------------
# Adversarial review regressions (H3, M3, M5, M8, M9)
# ---------------------------------------------------------------------------

def test_search_omits_expired_applicable_skills(vault):
    client, conn = vault
    add_note(conn, "prob_exp", title="Widget outage", category="problem", body="widget outage details")
    add_note(
        conn, "skill_exp", title="Old Widget Skill", category="skill",
        body="old widget recovery", tags=json.dumps(["kind:skill", "valid_until:2000-01-01"]),
    )
    conn.execute("UPDATE notes SET valid_until = '2000-01-01' WHERE id = 'skill_exp'")
    conn.commit()
    add_link(conn, "skill_exp", "prob_exp", "applies_to")

    resp = client.post("/search/", json={"query": "widget outage", "limit": 5, "record_ledger": False})
    assert resp.status_code == 200
    hits = {h["note_id"]: h for h in resp.json()}
    assert "prob_exp" in hits
    assert not hits["prob_exp"].get("applicable_skills")


def test_session_artifact_validates_structured_metadata_and_fails_closed_on_missing_taxonomy(vault, monkeypatch):
    client, conn = vault
    conn.execute(
        "INSERT INTO sessions (id, source, started_at) VALUES ('s-art-val', 'codex-win', ?)",
        (NOW.isoformat(),),
    )
    conn.commit()

    bad_kind = client.post(
        "/sessions/s-art-val/artifact",
        json={"type": "code", "content": "print(1)", "metadata": {"kind": "nonexistent_kind_xyz"}},
    )
    assert bad_kind.status_code == 400

    bad_date = client.post(
        "/sessions/s-art-val/artifact",
        json={"type": "code", "content": "print(1)", "metadata": {"valid_until": "not-a-date"}},
    )
    assert bad_date.status_code == 400

    # Fail closed if taxonomy loader fails (M8).
    import brain.utils.classification as cls_mod
    monkeypatch.setattr(cls_mod, "load_taxonomy", lambda: (_ for _ in ()).throw(RuntimeError("missing")))
    no_tax = client.post(
        "/sessions/s-art-val/insight",
        json={"content": "hello", "kind": "anything"},
    )
    assert no_tax.status_code == 503


def test_ingest_company_mode_blocks_cross_project_structured_links_and_recovers_on_retry(vault, monkeypatch):
    _client, conn = vault
    # Add company-vault columns to the minimal fixture table for H3 verification.
    for col_sql in (
        "ALTER TABLE notes ADD COLUMN sensitivity TEXT NOT NULL DEFAULT 'unknown'",
        "ALTER TABLE notes ADD COLUMN publication_state TEXT NOT NULL DEFAULT 'quarantine'",
        "ALTER TABLE notes ADD COLUMN project_ids TEXT NOT NULL DEFAULT '[]'",
        "ALTER TABLE notes ADD COLUMN division TEXT",
        "ALTER TABLE notes ADD COLUMN reader_grants TEXT NOT NULL DEFAULT '[]'",
        "ALTER TABLE notes ADD COLUMN owner TEXT",
    ):
        try:
            conn.execute(col_sql)
        except Exception:
            pass
    conn.execute(
        """INSERT INTO notes
           (id, title, category, body, tags, strength, created_at, updated_at,
            sensitivity, publication_state, project_ids, owner)
           VALUES ('secret_proj_a', 'Secret A', 'problem', 'secret a problem', '[]',
                   5.0, ?, ?, 'confidential', 'published', '["proj-a"]', 'alice')""",
        (NOW.isoformat(), NOW.isoformat()),
    )
    conn.execute(
        """INSERT INTO notes
           (id, title, category, body, tags, strength, created_at, updated_at,
            sensitivity, publication_state, project_ids, owner)
           VALUES ('shared_proj_b', 'Shared B', 'problem', 'shared b problem', '[]',
                   5.0, ?, ?, 'internal', 'published', '["proj-b"]', 'bob')""",
        (NOW.isoformat(), NOW.isoformat()),
    )
    conn.commit()

    import brain.workers.ingest_worker as iw

    monkeypatch.setattr(iw, "company_vault_enabled", lambda: True)
    writer_b = {
        "admin": False,
        "denied": False,
        "sub": "bob",
        "uid": "u-bob",
        "email": "bob@example.com",
        "owner": False,
        "confidential": False,
        "internal": True,
        "projects": ["proj-b"],
        "divisions": [],
        "review_projects": [],
        "review_divisions": [],
    }
    add_note(conn, "sol_bob", title="Bob Fix", category="solution", body="bob fix body")
    with database.transaction(immediate=True) as tx:
        iw._create_structured_links_in_tx(
            tx,
            "sol_bob",
            {
                "resolves_note_id": "secret_proj_a",
                "supersedes_note_id": "secret_proj_a",
                "contradicts_note_id": "secret_proj_a",
                "applies_to_ids": ["secret_proj_a", "shared_proj_b"],
                "scope": None,
            },
            now=NOW.isoformat(),
            writer_ctx=writer_b,
        )
    links = [
        (r["source_id"], r["target_id"], r["relation"])
        for r in conn.execute("SELECT source_id, target_id, relation FROM links").fetchall()
    ]
    assert all("secret_proj_a" not in (s, t) for s, t, _ in links)
    assert ("sol_bob", "shared_proj_b", "applies_to") in links

    # Retry on exact duplicate note recovers missing explicit links (M3).
    monkeypatch.setattr(iw, "company_vault_enabled", lambda: False)
    add_note(conn, "retry_fix", title="Retry Fix", category="solution", body="exact duplicate retry body")
    iw._create_note(
        title="Retry Fix",
        body="exact duplicate retry body",
        category="solution",
        tags=["kind:solution"],
        structured_links={"resolves_note_id": "shared_proj_b"},
    )
    retry_links = conn.execute(
        "SELECT 1 FROM links WHERE source_id='retry_fix' AND target_id='shared_proj_b' AND relation='solution_to'"
    ).fetchone()
    assert retry_links is not None


def test_recapture_updates_explicit_structured_fields_and_hyphen_scope_matches_underscore_hub(vault):
    _client, conn = vault
    add_note(conn, "hub_neural_vault", title="Neural Vault Hub", category="entity", body="hub")
    add_note(conn, "recap_note", title="Recap Note", category="finding", body="same body for recapture")
    IW._create_note(
        title="Recap Note",
        body="same body for recapture",
        category="skill",
        tags=["kind:skill"],
        valid_until="2030-05-01",
        structured_links={"kind": "skill", "valid_until": "2030-05-01", "scope": "neural-vault"},
    )
    row = conn.execute("SELECT category, valid_until, tags FROM notes WHERE id='recap_note'").fetchone()
    assert row["category"] == "skill"
    assert row["valid_until"] == "2030-05-01"
    assert "scope:neural-vault" in json.loads(row["tags"])
    hub_link = conn.execute(
        "SELECT 1 FROM links WHERE source_id='recap_note' AND target_id='hub_neural_vault' AND relation='applies_to'"
    ).fetchone()
    assert hub_link is not None
