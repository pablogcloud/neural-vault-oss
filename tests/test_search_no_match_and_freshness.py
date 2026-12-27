"""Search and confirmation against a temporary vault with deterministic KNN."""

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain import database
from brain.api import freshness, search


NOW = datetime.now(timezone.utc)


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
    vectors = []
    monkeypatch.setattr(search, "embed", lambda _: [0.0])
    monkeypatch.setattr(search, "_vec_knn", lambda *_: vectors)
    app = FastAPI()
    app.include_router(search.router)
    app.include_router(freshness.router)
    with TestClient(app) as client:
        yield client, conn, vectors
    conn.close()
    database._invalidate_connection()


def add_note(conn, nid, **fields):
    timestamp = (NOW - timedelta(days=20)).isoformat()
    values = dict(
        id=nid, title=nid, body="common", created_at=timestamp, updated_at=timestamp, **fields
    )
    conn.execute(
        f"INSERT INTO notes ({','.join(values)}) VALUES ({','.join('?' for _ in values)})",
        tuple(values.values()),
    )
    conn.execute("INSERT INTO chunks(note_id,title,body) VALUES (?,?,'common')", (nid, nid))
    conn.commit()


def test_best_in_weak_batch_is_still_no_match(vault):
    client, conn, vectors = vault
    add_note(conn, "weak", strength=10)
    # L2 distance for unit vectors with cosine = 0.29: sqrt(2 * (1 - 0.29)) = sqrt(1.42)
    vectors.append(("weak", 1.42 ** 0.5))
    payload = {"query": "common", "session_id": "s1", "caller_source": "codex"}
    assert client.post("/search/", json=payload).json() == []
    data = client.post("/search/v2", json=payload).json()
    assert data["results"] == [] and data["no_match"]
    assert data["no_match_reason"] == "below_threshold"
    assert data["top_raw_vec_sim"] == pytest.approx(0.29, abs=1e-4)
    assert 0 < data["top_raw_bm25"] < 1
    rows = conn.execute("SELECT * FROM recall_ledger ORDER BY id").fetchall()
    assert [row["trigger_kind"] for row in rows] == ["search", "search_v2"]
    assert rows[1]["id"] == data["recall_event_id"]
    for row in rows:
        assert row["no_match"] and row["result_count"] == 0
        assert row["session_id"] == "s1" and row["caller_source"] == "codex"
        assert row["latency_ms"] >= 0 and json.loads(row["matched_ids"]) == []
        assert row["no_match_reason"] == data["no_match_reason"]


def test_raw_thresholds_are_inclusive_and_precede_normalization(vault, monkeypatch):
    client, conn, vectors = vault
    add_note(conn, "vector")
    add_note(conn, "text")
    add_note(conn, "reject", strength=100)
    # L2 distances for cosine 0.30 (sqrt(1.40)) and cosine 0.20 (sqrt(1.60))
    vectors.extend([("vector", 1.40 ** 0.5), ("reject", 1.60 ** 0.5)])
    real_read = search.read_query

    def read(sql, params):
        if "bm25(" in sql:
            return [{"note_id": "text", "score": -1}, {"note_id": "reject", "score": -0.99}]
        return real_read(sql, params)

    monkeypatch.setattr(search, "read_query", read)
    data = client.post("/search/v2", json={"query": "test"}).json()
    assert not data["no_match"] and data["no_match_reason"] is None
    hits = data["results"]
    assert {r["note_id"] for r in hits} == {"vector", "text"}
    for hit in hits:
        assert hit["score"] == pytest.approx(0.65)
        assert "rights" not in hit
        assert hit["freshness_band"] == "fresh" and not hit["refresh_required"]
    event = conn.execute(
        "SELECT * FROM recall_ledger WHERE id=?", (data["recall_event_id"],)
    ).fetchone()
    assert json.loads(event["matched_ids"]) == [r["note_id"] for r in hits]
    assert event["result_count"] == 2 and event["caller_source"] == "unknown"


def test_environment_and_request_precedence(vault, monkeypatch):
    client, conn, vectors = vault
    add_note(conn, "vector")
    # L2 distance 1.0 corresponds to cosine = 1 - 1.0^2 / 2 = 0.5
    vectors.append(("vector", 1.0))
    monkeypatch.setenv("SEARCH_MIN_VEC_SIM", "0.6")
    monkeypatch.setenv("SEARCH_MIN_BM25_SCORE", "0")

    def hits(query="absent", **kwargs):
        return client.post("/search/", json={"query": query, **kwargs}).json()

    assert hits() == []  # no BM25 evidence, even at a zero BM25 floor
    assert hits("common")
    assert hits("common", min_bm25_score=1.0) == []
    assert hits(min_vec_sim=0.5)
    assert hits(strict_match=False)
    monkeypatch.setenv("SEARCH_MIN_VEC_SIM", "nan")
    assert hits()


@pytest.mark.parametrize("query, reason", [(" x ", "empty_query"), ("nothing", "no_candidates")])
def test_empty_response_is_logged(vault, query, reason):
    client, conn, _ = vault
    data = client.post("/search/v2", json={"query": query}).json()
    assert data["no_match_reason"] == reason
    assert data["top_raw_bm25"] is data["top_raw_vec_sim"] is None
    assert conn.execute("SELECT query FROM recall_ledger").fetchone()[0] == query


def test_missing_tables_and_legacy_columns(vault):
    client, conn, vectors = vault
    conn.executescript("""
        DROP TABLE recall_ledger;
        DROP TABLE note_outcomes;
        ALTER TABLE notes DROP COLUMN last_confirmed_at;
        ALTER TABLE notes DROP COLUMN stale_after_days;
        ALTER TABLE notes DROP COLUMN refresh_required;
    """)
    add_note(conn, "legacy", valid_until="1970-01-01")
    vectors.append(("legacy", 0.1))
    data = client.post("/search/v2", json={"query": "legacy"}).json()
    assert data["recall_event_id"] is None
    hit = data["results"][0]
    assert hit["outcome_score"] == hit["distinct_agent_confirmations"] == 0
    assert hit["freshness_band"] == "expired" and hit["refresh_required"]
    assert client.post("/search/", json={"query": "legacy"}).json() == [hit]


def test_denied_candidate_has_no_raw_score_or_ledger_id_leak(vault, monkeypatch):
    client, conn, vectors = vault
    add_note(conn, "hidden")
    vectors.append(("hidden", 0.01))
    from brain.access import Identity

    monkeypatch.setattr(search, "current_employee_identity", Identity.deny)
    data = client.post("/search/v2", json={"query": "hidden"}).json()
    assert data["no_match"] and not data["results"]
    assert data["top_raw_vec_sim"] is data["top_raw_bm25"] is None
    event = conn.execute("SELECT * FROM recall_ledger").fetchone()
    assert event["matched_ids"] == "[]" and event["top_raw_vec_sim"] is None


def test_retraction_excludes_scores_and_does_not_take_a_slot(vault):
    client, conn, vectors = vault
    add_note(conn, "gone", strength=10, retracted_at=NOW.isoformat())
    add_note(conn, "visible")
    # L2 distance 1.0 corresponds to cosine = 0.5
    vectors.extend([("gone", 0.01), ("visible", 1.0)])
    data = client.post("/search/v2", json={"query": "gone", "limit": 1}).json()
    assert data["top_raw_vec_sim"] == pytest.approx(0.5) and data["top_raw_bm25"] is None
    assert data["results"][0]["note_id"] == "visible"


def test_company_legacy_wire_keys_and_freshness_alerts(vault, monkeypatch):
    client, conn, vectors = vault
    monkeypatch.setenv("COMPANY_VAULT", "1")
    add_note(conn, "fresh")
    add_note(conn, "expired", valid_until="1970-01-01")
    vectors.extend([("fresh", 0.2), ("expired", 0.3)])
    legacy = client.post("/search/", json={"query": "absent"}).json()
    v2 = client.post("/search/v2", json={"query": "absent"}).json()["results"]
    assert set(v2[0]) - set(legacy[0]) == {
        "freshness_band",
        "refresh_required",
        "last_confirmed_at",
        "outcome_score",
        "distinct_agent_confirmations",
    }
    assert "rights" not in legacy[0] and "rights" not in v2[0]
    # Contract v3 preserves exact keys on legacy /search/ even for expired notes;
    # /search/v2 discloses freshness_band and refresh_required.
    assert "refresh_required" not in legacy[1]
    assert v2[1]["refresh_required"] is True and v2[1]["freshness_band"] == "expired"


@pytest.mark.parametrize(
    "age, band", [(5, "fresh"), (5.01, "aging"), (10, "aging"), (10.01, "stale")]
)
def test_confirmation_age_boundaries(age, band):
    stamp = (NOW - timedelta(days=age)).replace(tzinfo=None).isoformat()
    row = {"stale_after_days": 10, "last_confirmed_at": stamp, "updated_at": stamp}
    state = freshness.evaluate_freshness(row, NOW)
    assert state == {"freshness_band": band, "refresh_required": False, "last_confirmed_at": stamp}


def test_newer_edit_refreshes_older_confirmation():
    old_confirm = (NOW - timedelta(days=120)).isoformat()
    row = {"stale_after_days": 90, "last_confirmed_at": old_confirm, "updated_at": NOW.isoformat()}
    state = freshness.evaluate_freshness(row, NOW)
    assert state["freshness_band"] == "fresh" and state["refresh_required"] is False


def test_expiry_and_age_are_independent():
    row = {"created_at": (NOW - timedelta(days=91)).isoformat(), "strength": 4}
    assert freshness.evaluate_freshness(row, NOW)["refresh_required"]
    row.update(strength=1, synaptic_score=0.3)
    assert freshness.evaluate_freshness(row, NOW)["refresh_required"]
    row.update(updated_at=NOW.isoformat(), valid_until=NOW.date().isoformat())
    assert not freshness.evaluate_freshness(row, NOW)["refresh_required"]
    row["refresh_required"] = 1
    assert freshness.evaluate_freshness(row, NOW)["refresh_required"]
    for expiry in ("1970-01-01", "broken", (NOW.date() - timedelta(days=1)).isoformat()):
        row.update(valid_until=expiry, refresh_required=0, synaptic_score=0)
        state = freshness.evaluate_freshness(row, NOW)
        assert state["freshness_band"] == "expired" and state["refresh_required"]


def test_freshness_reranks_without_hiding_expired(vault):
    client, conn, vectors = vault
    for nid in ("expired", "stale", "confirmed"):
        add_note(
            conn,
            nid,
            stale_after_days=10,
            valid_until="2001-01-01" if nid == "expired" else None,
            last_confirmed_at=NOW.isoformat() if nid == "confirmed" else None,
        )
        vectors.append((nid, 0.1))
    hits = client.post("/search/", json={"query": "absent"}).json()
    assert [hit["freshness_band"] for hit in hits] == ["fresh", "stale", "expired"]
    assert [hit["refresh_required"] for hit in hits] == [False, True, True]
    assert hits[0]["last_confirmed_at"] == NOW.isoformat()
    for hit, factor in zip(hits, (1, 0.85, 0.55)):
        vectors[:] = [(hit["note_id"], 0.1)]
        only = client.post("/search/", json={"query": "absent"}).json()[0]
        assert only["score"] == pytest.approx(0.65 * factor)


def test_one_vote_per_agent_decay_and_reranking(vault):
    client, conn, vectors = vault
    for nid in ("negative", "neutral", "old", "spam", "consensus"):
        add_note(conn, nid)
        vectors.append((nid, 0.1))

    def report(nid, agent, helped, days=0, kind="note"):
        conn.execute(
            """INSERT INTO note_outcomes (item_id, agent_id, helped, created_at, item_type)
               VALUES (?, ?, ?, ?, ?)""",
            (nid, agent, helped, (NOW - timedelta(days=days)).isoformat(), kind),
        )

    for _ in range(20):
        report("spam", "a", 1)
    report("spam", " A ", 1)
    report("negative", "a", 1, 1)
    report("negative", "a", 0)
    report("old", "a", 1, 90)
    report("neutral", "b", 1, kind="playbook")
    report("consensus", "a", 1)
    report("consensus", "b", 1)
    conn.commit()
    hits = client.post("/search/v2", json={"query": "absent"}).json()["results"]
    assert [h["note_id"] for h in hits] == ["consensus", "spam", "old", "neutral", "negative"]
    assert [h["distinct_agent_confirmations"] for h in hits] == [2, 1, 1, 0, 0]
    assert [h["outcome_score"] for h in hits] == pytest.approx(
        [2 / 3, 0.5, 0.25, 0, -0.5], abs=1e-4
    )


def test_queue_flag_and_confirmation_lifecycle(vault):
    client, conn, _ = vault
    add_note(conn, "flag", strength=5, watched_paths='["a", "b"]')
    add_note(conn, "expired", strength=6, valid_until="2000-01-01")
    add_note(conn, "stale", stale_after_days=5)
    add_note(conn, "weak", strength=2, refresh_required=1)
    add_note(conn, "gone", retracted_at=NOW.isoformat(), watched_paths='["a"]', refresh_required=1)
    add_note(conn, "linked", strength=1, refresh_required=1)
    for nid in ("flag", "expired", "stale"):
        conn.execute(
            """INSERT INTO links(source_id, target_id, effective_strength, created_at)
               VALUES ('linked', ?, 1, ?)""",
            (nid, NOW.isoformat()),
        )
    conn.commit()

    def queue():
        return [r["note_id"] for r in client.get("/freshness/refresh-queue").json()]

    def flag(paths):
        return client.post("/freshness/flag-stale", json={"changed_paths": paths}).json()[
            "note_ids"
        ]

    assert queue() == ["expired", "stale", "linked"]
    assert flag(["a", "b", "b"]) == ["flag"]
    assert queue() == ["expired", "flag", "stale", "linked"]
    assert client.post("/freshness/confirm/gone").status_code == 404
    assert client.post("/freshness/confirm/expired").json()["refresh_required"]
    assert (
        client.post("/freshness/confirm/expired", json={"valid_until": None}).json()[
            "freshness_band"
        ]
        == "fresh"
    )
    data = client.post(
        "/freshness/confirm/flag",
        json={"watched_paths": ["c"], "valid_until": "2099-01-01", "stale_after_days": 7},
    ).json()
    assert not data["refresh_required"] and data["last_confirmed_at"]
    row = conn.execute("SELECT * FROM notes WHERE id='flag'").fetchone()
    assert row["valid_until"] == "2099-01-01" and row["stale_after_days"] == 7
    assert queue() == ["stale", "linked"]
    assert flag(["a"]) == [] and flag(["c"]) == ["flag"]


def test_company_maintenance_requires_admin(vault, monkeypatch):
    client, conn, _ = vault
    add_note(conn, "private", refresh_required=1)
    monkeypatch.setenv("COMPANY_VAULT", "1")
    assert client.get("/freshness/refresh-queue").status_code == 403
    assert client.post("/freshness/confirm/private").status_code == 403
    assert client.post("/freshness/flag-stale", json={"changed_paths": []}).status_code == 403
