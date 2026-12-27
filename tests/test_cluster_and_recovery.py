"""Gates for fast /stuck/check note skipping and the v3 cluster worker."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from threading import local

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain import database
from brain.api import playbooks, stuck
from brain.workers import cluster_worker

ROOT = Path(__file__).resolve().parents[1]
BOOK = {
    "slug": "fix-lock",
    "title": "Clear lock",
    "domain": "db",
    "trigger_keywords": ["deadlock"],
    "trigger_globs": ["db/*.sql"],
    "trigger_regex": r"SQLITE_BUSY\b",
    "watched_paths": ["db/*"],
    "steps": ["Inspect lock", "Retry"],
    "checks": ["SELECT 1"],
}
FAIL = {"tool_name": "Bash", "target": "pytest", "succeeded": False, "error_sig": "SQLITE_BUSY"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(database, "_local", local())
    database.execute_script((ROOT / "brain/schema.sql").read_text(encoding="utf8"))
    connection = database.get_connection()
    app = FastAPI()
    app.include_router(playbooks.router)
    app.include_router(stuck.router)
    with TestClient(app) as api:
        yield api
    connection.close()


def _post(client, url, body=None):
    response = client.post(url, json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _seed_stuck_notes():
    for nid, text, tags, chunk in [
        ("good", "SQLITE_BUSY", "[]", True),
        ("lesson", "sqlite_busy retry", '["failed-path"]', False),
        ("hidden", "SQLITE_BUSY", "[]", True),
    ]:
        database.write_query(
            """INSERT INTO notes(id,title,body,tags,created_at,updated_at)
               VALUES (?, 'Help', ?, ?, datetime('now'),datetime('now'))""",
            (nid, text, tags),
        )
        if chunk:
            database.write_query("INSERT INTO chunks(note_id,body) VALUES (?,?)", (nid, text))
    database.write_query("UPDATE notes SET retracted_at='2025-01-01' WHERE id='hidden'")


def test_stuck_skips_notes_scan_when_playbook_matches(client, monkeypatch):
    _post(client, "/playbooks/", BOOK)
    _post(client, "/playbooks/fix-lock/approve", {"approved_by": "Owner"})
    _seed_stuck_notes()
    calls = []
    original = stuck._notes

    def spy(terms, errors):
        calls.append((terms, errors))
        return original(terms, errors)

    monkeypatch.setattr(stuck, "_notes", spy)
    result = _post(client, "/stuck/check", {"session_id": "s", "events": [FAIL] * 2})
    assert result["playbooks"] and result["playbooks"][0]["slug"] == "fix-lock"
    assert result["notes"] == []
    assert calls == []


def test_stuck_notes_called_with_bounded_results_without_playbook(client, monkeypatch):
    _seed_stuck_notes()
    calls = []
    original = stuck._notes

    def spy(terms, errors):
        calls.append((terms, errors))
        return original(terms, errors)

    monkeypatch.setattr(stuck, "_notes", spy)
    result = _post(client, "/stuck/check", {"session_id": "s", "events": [FAIL] * 2})
    assert len(calls) == 1
    assert result["playbooks"] == []
    # Bounded FTS path finds the chunked note; bounded failed-path path finds
    # the chunk-less lesson. The retracted note never surfaces.
    assert {n["id"] for n in result["notes"]} == {"good", "lesson"}


@pytest.fixture
def cluster_db(tmp_path, monkeypatch):
    db_path = tmp_path / "brain.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE notes (
            id TEXT PRIMARY KEY, title TEXT, category TEXT, body TEXT,
            tags TEXT, strength REAL, is_cluster INTEGER NOT NULL DEFAULT 0,
            created_at TEXT, updated_at TEXT, provenance TEXT,
            source_url TEXT, valid_until TEXT, retracted_at TEXT
        );
        CREATE TABLE links (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id TEXT, target_id TEXT, relation TEXT,
            base_strength REAL, effective_strength REAL, created_at TEXT,
            UNIQUE(source_id, target_id, relation)
        );
        """
    )
    now = "2026-09-18T00:00:00+00:00"

    def note(nid, title, category, **kw):
        conn.execute(
            "INSERT INTO notes (id,title,category,body,tags,strength,is_cluster,"
            "created_at,updated_at,retracted_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (nid, title, category, kw.get("body", "body"), "[]",
             kw.get("strength", 4.0), kw.get("is_cluster", 0), now, now,
             kw.get("retracted_at")),
        )

    def link(src, dst, w=0.9):
        conn.execute(
            "INSERT INTO links (source_id,target_id,relation,base_strength,"
            "effective_strength,created_at) VALUES (?,?,?,?,?,?)",
            (src, dst, "related_to", w, w, now),
        )

    community_a = [f"a{i}" for i in range(1, 6)]
    community_b = [f"b{i}" for i in range(1, 6)]
    for nid in community_a:
        note(nid, f"Neural Vault Deploy Overlay {nid}", "solution")
    for nid in community_b:
        note(nid, f"Postgres Migration Backup Restore {nid}", "lesson")
    for group in (community_a, community_b):
        for i, src in enumerate(group):
            for dst in group[i + 1:]:
                link(src, dst)
    # Mega-hub touching both communities; excluded when max_hub_degree is low.
    note("hub1", "Hub", "general", strength=1.0)
    for nid in community_a + community_b:
        link("hub1", nid, 0.95)
    # Legacy auto-cluster row (dead is_cluster flag, tagged kind:cluster) plus a dead link.
    conn.execute(
        "INSERT INTO notes (id,title,category,body,tags,strength,is_cluster,"
        "created_at,updated_at,retracted_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
        ("cluster_legacy1", "Old Cluster", "cluster", "body", '["kind:cluster"]', 4.0, 0, now, now, None),
    )
    link("cluster_legacy1", "a1")
    # Ordinary user notes whose IDs look like cluster prefixes must NEVER be modified or deleted.
    for tricky_id in ("clustered", "cluster-abc", "ClusterX", "cluster_user"):
        note(tricky_id, f"Ordinary note {tricky_id}", "general")
    # Ordinary user note accidentally carrying category='cluster'.
    note("user1", "User miscategorized note", "cluster")
    # Retracted member must be ignored entirely.
    note("r1", "Neural Vault Deploy Overlay r1", "solution", retracted_at=now)
    conn.commit()
    conn.close()
    monkeypatch.setattr(database, "DB_PATH", db_path)
    database._invalidate_connection()
    yield db_path
    database._invalidate_connection()


def _cluster_rows():
    return database.read_query(
        "SELECT * FROM notes WHERE id LIKE 'cluster_v3_%' ORDER BY id"
    )


def test_refresh_clusters_dry_run_writes_nothing(cluster_db):
    before = database.read_query("SELECT id, is_cluster FROM notes ORDER BY id")
    result = cluster_worker.refresh_clusters(max_hub_degree=5, dry_run=True)
    assert result["dry_run"] is True
    assert result["clusters_written"] == 0
    assert result["notes_considered"] == 15  # a1-a5, b1-b5, hub1, 4 cluster*-named user notes
    assert result["members_clustered"] == 10
    after = database.read_query("SELECT id, is_cluster FROM notes ORDER BY id")
    assert after == before
    assert _cluster_rows() == []


def test_refresh_clusters_writes_two_clusters_and_preserves_user_notes(cluster_db):
    # Default refresh does NOT delete legacy clusters, sets is_cluster=1 on genuine legacy clusters,
    # and NEVER touches or deletes user notes whose IDs start with cluster* (`clustered`, `cluster-abc`, `ClusterX`, `cluster_user`).
    result = cluster_worker.refresh_clusters(max_hub_degree=5)
    assert result["clusters_written"] == 2
    assert result["clusters_unchanged"] == 0
    assert result["members_clustered"] == 10
    assert result["notes_considered"] == 15
    assert result["edges_considered"] >= 20
    assert result["coverage_pct"] == round(100.0 * 10 / 15, 2)

    rows = _cluster_rows()
    assert len(rows) == 2
    member_sets = []
    for row in rows:
        assert row["is_cluster"] == 1
        assert row["category"] == "cluster"
        assert json.loads(row["tags"]) == ["kind:cluster", "auto-cluster"]
        assert row["provenance"] == "cron"
        assert row["strength"] == 4.0
        assert row["body"].startswith("# ")
        assert "**5 notes**" in row["body"]
        links = database.read_query(
            "SELECT target_id, relation, base_strength, effective_strength FROM links "
            "WHERE source_id = ? ORDER BY target_id",
            (row["id"],),
        )
        assert len(links) == 5
        assert all(
            l["relation"] == "related_to" and l["base_strength"] == 0.8
            and l["effective_strength"] == 0.8
            for l in links
        )
        member_sets.append({l["target_id"] for l in links})
    assert {frozenset(s) for s in member_sets} == {
        frozenset(f"a{i}" for i in range(1, 6)),
        frozenset(f"b{i}" for i in range(1, 6)),
    }

    titles = {row["title"] for row in rows}
    assert any("Neural" in t and "(solution)" in t for t in titles)
    assert any("Postgres" in t and "(lesson)" in t for t in titles)

    # All cluster-prefix-named user notes MUST survive untouched with is_cluster=0.
    by_id = {r["id"]: r for r in database.read_query("SELECT id, is_cluster, category FROM notes")}
    for tricky_id in ("clustered", "cluster-abc", "ClusterX", "cluster_user"):
        assert tricky_id in by_id, f"user note deleted: {tricky_id}"
        assert by_id[tricky_id]["is_cluster"] == 0
    assert {"user1", "hub1", "r1"} <= set(by_id)
    assert by_id["user1"]["is_cluster"] == 0
    assert by_id["cluster_legacy1"]["is_cluster"] == 1

    # Incremental idempotency: second run writes 0 clusters when nothing changed.
    first_ids = {row["id"] for row in rows}
    again = cluster_worker.refresh_clusters(max_hub_degree=5)
    assert again["clusters_written"] == 0
    assert again["clusters_unchanged"] == 2
    assert {row["id"] for row in _cluster_rows()} == first_ids

    # Explicit legacy migration tombstones ONLY genuine legacy cluster_* tagged kind:cluster.
    migrated = cluster_worker.refresh_clusters(max_hub_degree=5, migrate_legacy_clusters=True)
    assert migrated["clusters_removed"] == 1
    active_ids = {r["id"] for r in database.read_query("SELECT id FROM notes WHERE retracted_at IS NULL")}
    assert "cluster_legacy1" not in active_ids
    assert {"clustered", "cluster-abc", "ClusterX", "cluster_user", "user1", "hub1"} <= active_ids
    legacy_row = database.read_query("SELECT retracted_at FROM notes WHERE id = 'cluster_legacy1'")[0]
    assert legacy_row["retracted_at"] is not None
    dead_links = database.read_query(
        "SELECT COUNT(*) AS c FROM links WHERE source_id = 'cluster_legacy1' "
        "OR target_id = 'cluster_legacy1'"
    )[0]["c"]
    assert dead_links == 0


def test_refresh_clusters_respects_cooperative_cancel(cluster_db):
    import threading
    ev = threading.Event()
    ev.set()
    result = cluster_worker.refresh_clusters(max_hub_degree=5, cancel_event=ev)
    assert result["cancelled"] is True
    assert _cluster_rows() == []


def test_stuck_failed_path_query_uses_partial_index(client):
    conn = database.get_connection()
    plan = " ".join(
        str(tuple(row)) for row in conn.execute(
            """EXPLAIN QUERY PLAN
               SELECT id, title, body, tags, category FROM notes
               WHERE retracted_at IS NULL
                 AND (category='failed-path' OR tags LIKE '%failed-path%')
               ORDER BY updated_at DESC LIMIT 30"""
        ).fetchall()
    )
    assert "idx_notes_failed_path_updated" in plan, f"expected partial index, got: {plan}"


def test_refresh_clusters_against_full_schema_writes_links_and_preserves_manual_links(client):
    now = "2026-09-18T00:00:00+00:00"
    members = [f"m{i}" for i in range(1, 6)]
    for nid in members:
        database.write_query(
            "INSERT INTO notes (id,title,category,body,tags,strength,created_at,updated_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (nid, f"Deploy Cluster Guide {nid}", "solution", "body", "[]", 4.0, now, now),
        )
    for i, src in enumerate(members):
        for dst in members[i + 1:]:
            database.write_query(
                "INSERT INTO links (source_id,target_id,relation,base_strength,effective_strength,"
                "created_at,provenance) VALUES (?,?,?,?,?,?,?)",
                (src, dst, "related_to", 0.9, 0.9, now, "embedding"),
            )
    res = cluster_worker.refresh_clusters(max_hub_degree=50)
    assert res["clusters_written"] == 1
    cid = database.read_query("SELECT id FROM notes WHERE id GLOB 'cluster_v3_*'")[0]["id"]
    auto_links = database.read_query(
        "SELECT target_id, provenance, created_by_run_id FROM links WHERE source_id = ?",
        (cid,),
    )
    assert len(auto_links) == 5
    assert all(l["provenance"] == "domain_cohesion" and l["created_by_run_id"] == "cluster_worker" for l in auto_links)

    # Add a manual link from the cluster and verify it survives subsequent refresh.
    database.write_query(
        "INSERT INTO notes (id,title,category,body,tags,strength,created_at,updated_at) "
        "VALUES ('extra', 'Extra Note', 'general', 'body', '[]', 4.0, ?, ?)",
        (now, now),
    )
    database.write_query(
        "INSERT INTO links (source_id,target_id,relation,base_strength,effective_strength,"
        "created_at,provenance) VALUES (?, 'extra', 'cites', 1.0, 1.0, ?, 'manual')",
        (cid, now),
    )
    again = cluster_worker.refresh_clusters(max_hub_degree=50)
    assert again["clusters_unchanged"] == 1
    manual_links = database.read_query(
        "SELECT target_id FROM links WHERE source_id = ? AND provenance = 'manual'",
        (cid,),
    )
    assert [l["target_id"] for l in manual_links] == ["extra"]
