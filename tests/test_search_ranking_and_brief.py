"""Kind-aware freshness, search ranking upgrades, typed edges, and /brief."""

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain import database
from brain.access import Identity
from brain.api import brief, freshness, search

NOW = datetime.now(timezone.utc)


def _permit_typed_relations(conn):
    """schema.sql's links CHECK predates typed relations; rebuild without it."""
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
    conn.executescript((Path(__file__).parents[1] / "brain/schema.sql").read_text("utf-8"))
    _permit_typed_relations(conn)
    vectors = []
    monkeypatch.setattr(search, "embed", lambda _: [0.0])
    monkeypatch.setattr(search, "_vec_knn", lambda *_: vectors)
    app = FastAPI()
    app.include_router(search.router)
    app.include_router(freshness.router)
    app.include_router(brief.router)
    with TestClient(app) as client:
        yield client, conn, vectors
    conn.close()
    database._invalidate_connection()


def add_note(conn, nid, **fields):
    timestamp = (NOW - timedelta(days=20)).isoformat()
    values = dict(
        id=nid, title=nid, body="common", created_at=timestamp, updated_at=timestamp
    )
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


def add_link(conn, source, target, relation="related_to", strength=1.0):
    conn.execute(
        "INSERT INTO links(source_id, target_id, relation, effective_strength, created_at)"
        " VALUES (?, ?, ?, ?, ?)",
        (source, target, relation, strength, NOW.isoformat()),
    )
    conn.commit()


def report_outcome(conn, nid, agent, helped, days=0):
    conn.execute(
        "INSERT INTO note_outcomes (item_id, agent_id, helped, created_at, item_type)"
        " VALUES (?, ?, ?, ?, 'note')",
        (nid, agent, helped, (NOW - timedelta(days=days)).isoformat()),
    )
    conn.commit()


def _reader(**over):
    fields = dict(
        sub="reader1", uid="1", email="r@example.com", owner=False,
        confidential=False, internal=True, projects=("p1",), divisions=(),
        review_projects=(), review_divisions=(),
    )
    fields.update(over)
    return Identity(**fields)


def _visible_fields(project="p1"):
    return dict(
        publication_state="published",
        sensitivity="internal",
        project_ids=json.dumps([project]),
    )


def _single_hit(client, vectors, nid, **request):
    vectors[:] = [(nid, 0.1)]
    return client.post("/search/v2", json={"query": "absent", **request}).json()["results"][0]


# --- Kind-aware freshness ---------------------------------------------------

def _aged_row(days, **kw):
    stamp = (NOW - timedelta(days=days)).isoformat()
    return {"updated_at": stamp, "created_at": stamp, **kw}


@pytest.mark.parametrize(
    "category", ["preference", "lesson", "decision", "procedure", "solution", "entity"]
)
def test_durable_kinds_never_stale_on_age_alone(category):
    assert freshness.evaluate_freshness(_aged_row(100, category=category), NOW)["freshness_band"] == "fresh"
    assert freshness.evaluate_freshness(_aged_row(200, category=category), NOW)["freshness_band"] == "aging"
    assert freshness.evaluate_freshness(_aged_row(4000, category=category), NOW)["freshness_band"] == "aging"


def test_durable_explicit_stale_after_days_still_stales():
    row = _aged_row(20, category="preference", stale_after_days=10)
    assert freshness.evaluate_freshness(row, NOW)["freshness_band"] == "stale"


def test_durable_expired_valid_until_still_expires():
    row = _aged_row(1, category="lesson", valid_until="2000-01-01")
    state = freshness.evaluate_freshness(row, NOW)
    assert state["freshness_band"] == "expired" and state["refresh_required"]


@pytest.mark.parametrize(
    "category, aging_days, stale_days",
    [("handoff", 10, 20), ("plan", 20, 40), ("artifact", 20, 40)],
)
def test_transient_kinds_age_faster(category, aging_days, stale_days):
    assert freshness.evaluate_freshness(_aged_row(aging_days, category=category), NOW)["freshness_band"] == "aging"
    assert freshness.evaluate_freshness(_aged_row(stale_days, category=category), NOW)["freshness_band"] == "stale"


@pytest.mark.parametrize("row", [{}, {"category": "general"}, {"category": None}])
def test_missing_or_unknown_category_keeps_90_day_default(row):
    aged = {**_aged_row(100), **row}
    assert freshness.evaluate_freshness(aged, NOW)["freshness_band"] == "stale"
    assert freshness.evaluate_freshness(_aged_row(50, **row), NOW)["freshness_band"] == "aging"
    assert freshness.evaluate_freshness(_aged_row(10, **row), NOW)["freshness_band"] == "fresh"
    custom = freshness.evaluate_freshness(_aged_row(20, **row), NOW, default_stale_days=10)
    assert custom["freshness_band"] == "stale"


def test_refresh_queue_honors_category(vault):
    client, conn, _ = vault
    old = (NOW - timedelta(days=200)).isoformat()
    add_note(conn, "durable-old", category="preference", strength=6,
             created_at=old, updated_at=old)
    add_note(conn, "transient-old", category="handoff", strength=6,
             created_at=old, updated_at=old)
    queue = [r["note_id"] for r in client.get("/freshness/refresh-queue").json()]
    assert "transient-old" in queue and "durable-old" not in queue


# --- Kind utility weights and outcome factor --------------------------------

def test_kind_weights_solution_outranks_artifact(vault):
    client, conn, vectors = vault
    add_note(conn, "sol", category="solution")
    add_note(conn, "art", category="artifact")
    # Artifact ranked first on purpose: the kind prior must overcome it.
    vectors.extend([("art", 0.1), ("sol", 0.1)])
    hits = client.post("/search/v2", json={"query": "absent"}).json()["results"]
    assert [h["note_id"] for h in hits] == ["sol", "art"]
    by_id = {h["note_id"]: h for h in hits}
    assert by_id["sol"]["score"] > 0.70
    assert by_id["art"]["score"] < 0.50


def test_explicit_category_disables_kind_multiplier(vault):
    client, conn, vectors = vault
    add_note(conn, "sol", category="solution")
    add_note(conn, "art", category="artifact")
    assert _single_hit(client, vectors, "sol")["score"] == pytest.approx(0.65 * 1.20)
    assert _single_hit(client, vectors, "sol", category="solution")["score"] == pytest.approx(0.65)
    assert _single_hit(client, vectors, "art", category="artifact")["score"] == pytest.approx(0.65)


def test_cross_agent_consensus_boost(vault):
    client, conn, vectors = vault
    add_note(conn, "cons")
    report_outcome(conn, "cons", "agent-a", 1)
    report_outcome(conn, "cons", "agent-b", 1)
    hit = _single_hit(client, vectors, "cons")
    assert hit["outcome_score"] == pytest.approx(2 / 3, abs=1e-4)
    assert hit["distinct_agent_confirmations"] == 2
    expected = 0.65 * (1.0 + min(0.40, 0.20 * (2 / 3) + 0.12))
    assert hit["score"] == pytest.approx(expected, rel=1e-4)


def test_negative_outcome_dampens(vault):
    client, conn, vectors = vault
    add_note(conn, "neg")
    report_outcome(conn, "neg", "agent-a", 1, days=1)
    report_outcome(conn, "neg", "agent-a", 0)
    hit = _single_hit(client, vectors, "neg")
    assert hit["outcome_score"] == pytest.approx(-0.5, abs=1e-4)
    assert hit["score"] == pytest.approx(0.65 * max(0.50, 1.0 - 0.35 * 0.5), rel=1e-4)


def test_outcome_factor_bounds():
    assert search._outcome_factor(0.0, 5) == 1.0
    assert search._outcome_factor(5.0, 3) == pytest.approx(1.40)
    assert search._outcome_factor(-3.0, 0) == pytest.approx(0.50)


# --- Relation-weighted synaptic scores --------------------------------------

def test_synaptic_solution_to_beats_related_to(vault):
    _, conn, _ = vault
    for nid in ("a", "b", "c", "d"):
        add_note(conn, nid)
    add_link(conn, "a", "b", "solution_to", 1.0)
    add_link(conn, "c", "d", "related_to", 1.0)
    scores = search._bulk_synaptic_scores(["a", "b", "c", "d"])
    assert scores["a"] == pytest.approx(0.25)
    assert scores["c"] == pytest.approx(0.10)
    assert scores["a"] > scores["c"]


def test_bulk_typed_edges_shape_and_soft_failure(vault):
    _, conn, _ = vault
    for nid in ("prob", "solx", "oldx", "newx", "cx", "cy"):
        add_note(conn, nid)
    add_link(conn, "solx", "prob", "solution_to")
    add_link(conn, "oldx", "newx", "superseded_by")
    add_link(conn, "cx", "cy", "contradicts")
    edges = search._bulk_typed_edges(["prob", "oldx", "cx"])
    assert edges["prob"]["solution_to"] == ["solx"]
    assert edges["oldx"]["superseded_by"] == "newx"
    assert edges["cx"]["contradicts"] == ["cy"]
    assert search._bulk_typed_edges([]) == {}


# --- 1-hop typed enrichment ---------------------------------------------------

def test_solution_to_attaches_resolved_by_to_problem(vault):
    client, conn, vectors = vault
    add_note(conn, "prob", category="problem", body="build fails badly")
    add_note(conn, "sol", category="solution", body="clear the cache first")
    add_note(conn, "prob2", category="problem", body="tests fail badly")
    add_note(conn, "sol2", category="lesson", body="use tabs not spaces")
    add_link(conn, "sol", "prob", "solution_to")
    add_link(conn, "prob2", "sol2", "solution_to")  # reverse direction
    vectors.extend([("prob", 0.1), ("prob2", 0.2)])
    hits = client.post("/search/v2", json={"query": "absent"}).json()["results"]
    by_id = {h["note_id"]: h for h in hits}
    assert by_id["prob"]["resolved_by"] == [
        {"note_id": "sol", "title": "sol", "category": "solution",
         "snippet": "clear the cache first"}
    ]
    assert by_id["prob2"]["resolved_by"][0]["note_id"] == "sol2"


def test_superseded_by_dampens_and_promotes_canonical(vault):
    client, conn, vectors = vault
    add_note(conn, "old")
    add_note(conn, "new")
    add_link(conn, "old", "new", "superseded_by")
    vectors.append(("old", 0.1))
    hits = client.post("/search/v2", json={"query": "absent", "limit": 10}).json()["results"]
    by_id = {h["note_id"]: h for h in hits}
    assert set(by_id) == {"old", "new"}
    assert by_id["old"]["superseded_by"] == "new"
    assert by_id["old"]["score"] == pytest.approx(0.65 * 0.40)
    assert by_id["new"]["score"] == pytest.approx(0.65)
    assert hits[0]["note_id"] == "new"


def test_contradicts_surfaces_visible_ids(vault):
    client, conn, vectors = vault
    add_note(conn, "ca")
    add_note(conn, "cb")
    add_link(conn, "ca", "cb", "contradicts")
    vectors.extend([("ca", 0.1), ("cb", 0.2)])
    hits = client.post("/search/v2", json={"query": "absent"}).json()["results"]
    by_id = {h["note_id"]: h for h in hits}
    assert by_id["ca"]["contradicts"] == ["cb"]
    assert by_id["cb"]["contradicts"] == ["ca"]


def test_typed_edges_respect_company_visibility(vault, monkeypatch):
    client, conn, vectors = vault
    monkeypatch.setattr(search, "current_employee_identity", lambda: _reader())
    add_note(conn, "prob", category="problem", body="fails", **_visible_fields("p1"))
    add_note(conn, "sol-vis", category="solution", body="visible fix", **_visible_fields("p1"))
    add_note(conn, "sol-hid", category="solution", body="hidden fix", **_visible_fields("p2"))
    add_link(conn, "sol-vis", "prob", "solution_to")
    add_link(conn, "sol-hid", "prob", "solution_to")
    vectors.append(("prob", 0.1))
    hits = client.post("/search/v2", json={"query": "absent"}).json()["results"]
    assert [r["note_id"] for r in hits[0]["resolved_by"]] == ["sol-vis"]


def test_hidden_superseded_target_neither_attached_nor_promoted(vault, monkeypatch):
    client, conn, vectors = vault
    monkeypatch.setattr(search, "current_employee_identity", lambda: _reader())
    add_note(conn, "old", **_visible_fields("p1"))
    add_note(conn, "new", **_visible_fields("p2"))
    add_link(conn, "old", "new", "superseded_by")
    vectors.append(("old", 0.1))
    hits = client.post("/search/v2", json={"query": "absent", "limit": 10}).json()["results"]
    assert [h["note_id"] for h in hits] == ["old"]
    assert hits[0].get("superseded_by") is None
    assert hits[0]["score"] == pytest.approx(0.65)


# --- /brief -------------------------------------------------------------------

def _seed_brief(conn):
    scope = "neuralvault"
    add_note(conn, "hub1", title="neuralvault hub", category="reference", body="hub body")
    add_note(conn, "pref1", category="preference", body="neuralvault: use tabs",
             provenance="codex")
    add_note(conn, "les1", category="lesson", body="do the scoped thing")
    add_link(conn, "les1", "hub1", "applies_to")
    add_note(conn, "pref2", category="preference", body="always run the tests")
    add_note(conn, "prefx", category="preference", body="neuralvault retracted rule",
             retracted_at=NOW.isoformat())
    add_note(conn, "proc1", category="procedure", body="neuralvault deploy steps")
    conn.execute(
        "INSERT INTO playbooks (slug, title, domain, trigger_keywords, trigger_globs,"
        " steps_json, checks_json, reasoning, watched_paths, status, author,"
        " created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("nv-deploy", "neuralvault deploy", "neuralvault", '["neuralvault"]', "[]",
         '["step one"]', "[]", "neuralvault reasoning", "[]", "approved", "codex",
         NOW.isoformat(), NOW.isoformat()),
    )
    conn.commit()
    fresh = NOW.isoformat()
    add_note(conn, "hand1", category="handoff", body="neuralvault handoff summary",
             updated_at=fresh, provenance="claude",
             valid_until=(NOW + timedelta(days=30)).date().isoformat())
    add_note(conn, "hand-old", category="handoff", body="neuralvault stale handoff")
    add_note(conn, "hand-exp", category="handoff", body="neuralvault expired handoff",
             updated_at=fresh, valid_until="2000-01-01")
    add_note(conn, "prob1", category="problem", body="neuralvault build fails")
    add_note(conn, "sol1", category="solution", body="neuralvault fix: clear cache")
    add_link(conn, "sol1", "prob1", "solution_to")
    return scope


def _assert_brief(data, scope):
    assert data["scope"] == scope
    assert set(data) == {
        "scope", "preferences_and_rules", "procedures_and_playbooks",
        "active_handoffs", "solved_problems", "applicable_skills",
    }
    pref_ids = [p["note_id"] for p in data["preferences_and_rules"]]
    assert "pref1" in pref_ids and "les1" in pref_ids and "pref2" in pref_ids
    assert "prefx" not in pref_ids
    proc_ids = [p.get("note_id") or p.get("slug") for p in data["procedures_and_playbooks"]]
    assert "proc1" in proc_ids and "nv-deploy" in proc_ids
    handoff_ids = [h["note_id"] for h in data["active_handoffs"]]
    assert handoff_ids == ["hand1"]
    handoff = data["active_handoffs"][0]
    assert handoff["provenance"] == "claude" and handoff["valid_until"]
    assert len(handoff["snippet"]) <= 280
    solved = data["solved_problems"]
    assert [s["note_id"] for s in solved] == ["prob1"]
    assert solved[0]["solutions"][0]["note_id"] == "sol1"
    assert "clear cache" in solved[0]["solutions"][0]["snippet"]


def test_post_brief_returns_all_sections(vault):
    client, conn, _ = vault
    scope = _seed_brief(conn)
    data = client.post("/brief", json={"scope": scope, "limit": 5}).json()
    _assert_brief(data, scope)


def test_get_brief_returns_all_sections(vault):
    client, conn, _ = vault
    scope = _seed_brief(conn)
    data = client.get("/brief", params={"scope": scope, "limit": 5}).json()
    _assert_brief(data, scope)


def test_brief_denied_reader_gets_empty_sections(vault, monkeypatch):
    client, conn, _ = vault
    _seed_brief(conn)
    monkeypatch.setattr(brief, "current_employee_identity", Identity.deny)
    data = client.post("/brief", json={"scope": "neuralvault"}).json()
    assert data["preferences_and_rules"] == []
    assert data["procedures_and_playbooks"] == []
    assert data["active_handoffs"] == []
    assert data["solved_problems"] == []
    assert data["applicable_skills"] == []


def test_brief_respects_note_visibility(vault, monkeypatch):
    client, conn, _ = vault
    monkeypatch.setattr(brief, "current_employee_identity", lambda: _reader())
    add_note(conn, "pref-vis", category="preference", body="neuralvault visible rule",
             **_visible_fields("p1"))
    add_note(conn, "pref-hid", category="preference", body="neuralvault hidden rule",
             **_visible_fields("p2"))
    data = client.post("/brief", json={"scope": "neuralvault"}).json()
    assert [p["note_id"] for p in data["preferences_and_rules"]] == ["pref-vis"]


def test_production_schema_accepts_all_new_typed_links():
    from pathlib import Path
    import sqlite3

    schema = (Path(__file__).resolve().parents[1] / "brain" / "schema.sql").read_text(encoding="utf-8")
    conn = sqlite3.connect(":memory:")
    conn.executescript(schema)
    for rel, prov in (
        ("solution_to", "solution_to_audit"),
        ("superseded_by", "dedup_audit"),
        ("applies_to", "manual"),
        ("anchors", "manual"),
        ("references", "solution_to_mining"),
    ):
        conn.execute(
            "INSERT INTO links (source_id, target_id, relation, created_at, provenance) VALUES (?, ?, ?, ?, ?)",
            (f"s_{rel}", f"t_{rel}", rel, "2026-12-21T00:00:00+00:00", prov),
        )
    assert conn.execute("SELECT COUNT(*) FROM links").fetchone()[0] == 5


def test_superseded_by_respects_category_filter_and_chains_and_cycles(vault):
    client, conn, vectors = vault
    # Category filter: superseded lesson pointing to artifact must NOT inject artifact.
    add_note(conn, "old-les", category="lesson", body="needle catfilt")
    add_note(conn, "art-rep", category="artifact", body="unrelated artifact")
    add_link(conn, "old-les", "art-rep", "superseded_by")
    vectors.append(("old-les", 0.1))
    res = client.post(
        "/search/v2",
        json={"query": "needle catfilt", "category": "lesson", "strict_match": True, "limit": 2},
    ).json()
    ids = [r["note_id"] for r in res["results"]]
    assert "art-rep" not in ids
    assert "old-les" in ids

    # Chain A -> B -> C resolves to terminal C, not obsolete B.
    vectors.clear()
    add_note(conn, "chain-a", category="lesson", body="chainalpha unique")
    add_note(conn, "chain-b", category="lesson", body="middle obsolete")
    add_note(conn, "chain-c", category="lesson", body="terminal canonical")
    add_link(conn, "chain-a", "chain-b", "superseded_by")
    add_link(conn, "chain-b", "chain-c", "superseded_by")
    vectors.append(("chain-a", 0.1))
    res_chain = client.post("/search/v2", json={"query": "chainalpha unique", "limit": 3}).json()
    chain_ids = [r["note_id"] for r in res_chain["results"]]
    assert chain_ids[0] == "chain-c"
    assert "chain-b" not in chain_ids

    # Cycle X <-> Y does not dampen either node.
    vectors.clear()
    add_note(conn, "cyc-x", category="lesson", body="cycxonly token")
    add_note(conn, "cyc-y", category="lesson", body="cycyonly token")
    add_link(conn, "cyc-x", "cyc-y", "superseded_by")
    add_link(conn, "cyc-y", "cyc-x", "superseded_by")
    vectors.append(("cyc-x", 0.1))
    res_cyc = client.post("/search/v2", json={"query": "cycxonly token", "limit": 2}).json()
    assert res_cyc["results"][0]["note_id"] == "cyc-x"
    assert "superseded_by" not in res_cyc["results"][0]


def test_brief_escapes_wildcards_filters_hidden_hubs_and_draft_playbooks(vault, monkeypatch):
    client, conn, _ = vault
    monkeypatch.setattr(brief, "current_employee_identity", lambda: _reader())
    # Hidden hub linked via applies_to to a visible lesson must not leak scope match.
    add_note(conn, "hub-secret", category="entity", title="secretscope hub", **_visible_fields("p2"))
    add_note(conn, "les-public", category="lesson", title="generic rule", body="generic body", **_visible_fields("p1"))
    add_link(conn, "les-public", "hub-secret", "applies_to")
    # Draft playbook must never be returned; non-admin company reader gets no playbooks.
    conn.execute(
        "INSERT INTO playbooks (slug, title, domain, status, reasoning, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("draft-pb", "secretscope draft", "ops", "draft", "do not ship", "2026-12-21T00:00:00+00:00", "2026-12-21T00:00:00+00:00"),
    )
    conn.commit()
    data = client.post("/brief", json={"scope": "secretscope"}).json()
    assert data["preferences_and_rules"] == []
    assert data["procedures_and_playbooks"] == []
    # Wildcard '%' must not match arbitrary hubs.
    data_pct = client.post("/brief", json={"scope": "%"}).json()
    assert data_pct["preferences_and_rules"] == []
