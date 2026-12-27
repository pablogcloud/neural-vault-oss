"""Outcome ledger (/outcomes) and recall attribution + ROI ledger (/ledger)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain import database
from brain.api import ledger, outcomes
from brain.api.ledger import log_recall_event
from brain.api.outcomes import compute_plasticity_score

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)
SCHEMA = Path(__file__).resolve().parents[1] / "brain" / "schema.sql"


def _row(agent, helped=1, days_ago=0.0):
    created = (NOW - timedelta(days=days_ago)).isoformat()
    return {"agent_id": agent, "helped": helped, "created_at": created}


@pytest.fixture
def db(tmp_path, monkeypatch):
    """A fresh database built from the real schema.sql."""
    database._invalidate_connection()
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "brain.db")
    conn = database.get_connection()
    conn.executescript(SCHEMA.read_text(encoding="utf-8"))
    conn.commit()
    yield conn
    database._invalidate_connection()


@pytest.fixture
def client(db):
    app = FastAPI()
    app.include_router(outcomes.router)
    app.include_router(ledger.router)
    return TestClient(app)


def _add_note(db, note_id, refresh_required=0):
    db.execute(
        "INSERT INTO notes (id, title, body, created_at, updated_at, refresh_required) "
        "VALUES (?, ?, 'body', '2026-01-01', '2026-01-01', ?)",
        (note_id, note_id, refresh_required),
    )
    db.commit()


def _add_playbook(db, slug):
    db.execute(
        "INSERT INTO playbooks (slug, title, created_at, updated_at) "
        "VALUES (?, ?, '2026-01-01', '2026-01-01')",
        (slug, slug),
    )
    db.commit()


def _note(db, note_id):
    return db.execute(
        "SELECT last_confirmed_at, refresh_required, updated_at FROM notes WHERE id = ?",
        (note_id,),
    ).fetchone()


def _report(client, item_id="n1", helped=True, agent="a", item_type="note", **extra):
    response = client.post(
        "/outcomes/report",
        json={
            "item_type": item_type,
            "item_id": item_id,
            "helped": helped,
            "agent_id": agent,
            **extra,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def _age(db, table, row_id, days):
    stamp = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    db.execute(f"UPDATE {table} SET created_at = ? WHERE id = ?", (stamp, row_id))
    db.commit()


# --- scoring ----------------------------------------------------------------


def test_distinct_agents_outweigh_one_repeating_agent():
    spam = compute_plasticity_score([_row("a") for _ in range(10)], NOW)
    three = compute_plasticity_score([_row("a"), _row("b"), _row("c")], NOW)
    assert spam["score"] == 1.0
    assert three["score"] == 3.0
    assert spam["helped_count"] == 10
    assert spam["distinct_helped_agents"] == 1
    assert three["distinct_helped_agents"] == 3


def test_agent_identity_ignores_case_and_padding():
    stats = compute_plasticity_score([_row("Codex"), _row(" codex "), _row("")], NOW)
    assert stats["distinct_helped_agents"] == 2  # codex + unknown


def test_recency_half_life_is_ninety_days():
    assert compute_plasticity_score([_row("a", days_ago=90)], NOW)["score"] == 0.5
    assert compute_plasticity_score([_row("a", days_ago=180)], NOW)["score"] == 0.25


def test_freshest_report_of_an_agent_wins():
    stats = compute_plasticity_score([_row("a", days_ago=365), _row("a")], NOW)
    assert stats["score"] == 1.0
    assert stats["last_confirmed_at"] == NOW.isoformat()


def test_negative_reports_subtract_per_distinct_agent():
    rows = [_row("a"), _row("b", helped=0), _row("c", helped=0), _row("c", helped=0)]
    stats = compute_plasticity_score(rows, NOW)
    assert stats["score"] == -1.0
    assert stats["hurt_count"] == 3
    assert stats["distinct_hurt_agents"] == 2
    assert stats["suppress_candidate"] is True


def test_single_complaint_or_net_positive_is_not_suppressed():
    one = compute_plasticity_score([_row("a", helped=0)], NOW)
    assert one["score"] < 0 and one["suppress_candidate"] is False
    liked = [_row(x) for x in "abcd"] + [_row("e", helped=0), _row("f", helped=0)]
    assert compute_plasticity_score(liked, NOW)["suppress_candidate"] is False


def test_empty_future_and_unreadable_timestamps():
    empty = compute_plasticity_score([], NOW)
    assert empty["score"] == 0 and empty["last_confirmed_at"] is None
    assert compute_plasticity_score([_row("a", days_ago=-30)], NOW)["score"] == 1.0
    bad = compute_plasticity_score(
        [{"agent_id": "a", "helped": 1, "created_at": "not-a-date"}], NOW
    )
    assert bad["score"] == 0 and bad["helped_count"] == 1


# --- /outcomes --------------------------------------------------------------


def test_helped_note_is_confirmed_and_unflagged(client, db):
    _add_note(db, "n1", refresh_required=1)
    body = _report(client, reason="fixed it", tokens_saved_est=500, session_id="s1")
    assert set(body) == {"id", "item_type", "item_id", "helped", "stats"}
    assert body["stats"]["helped_count"] == 1
    note = _note(db, "n1")
    assert note["last_confirmed_at"] == body["stats"]["last_confirmed_at"]
    assert note["refresh_required"] == 0
    assert note["updated_at"] == "2026-01-01"


def test_helped_playbook_is_confirmed(client, db):
    _add_playbook(db, "deploy")
    _report(client, item_id="deploy", item_type="playbook")
    row = db.execute("SELECT last_confirmed_at FROM playbooks WHERE slug='deploy'").fetchone()
    assert row["last_confirmed_at"]


def test_report_for_missing_item_is_still_recorded(client, db):
    assert _report(client, item_id="ghost")["id"] == 1
    assert _report(client, item_id="ghost", helped=False)["id"] == 2
    assert _report(client, item_id="ghost", item_type="playbook")["id"] == 3


def test_one_complaint_does_not_flag_but_two_agents_do(client, db):
    _add_note(db, "n1")
    _report(client, helped=False, agent="a")
    assert _note(db, "n1")["refresh_required"] == 0
    _report(client, helped=False, agent="b")
    assert _note(db, "n1")["refresh_required"] == 1
    assert _note(db, "n1")["last_confirmed_at"] is None


def test_two_recent_complaints_from_one_agent_flag(client, db):
    _add_note(db, "n1")
    _report(client, helped=False, agent="a")
    _report(client, helped=False, agent="a")
    assert _note(db, "n1")["refresh_required"] == 1


def test_old_complaint_from_same_agent_does_not_count_as_recent(client, db):
    _add_note(db, "n1")
    first = _report(client, helped=False, agent="a")
    _age(db, "note_outcomes", first["id"], 200)
    _report(client, helped=False, agent="a")
    assert _note(db, "n1")["refresh_required"] == 0


@pytest.mark.parametrize(
    "patch",
    [
        {"item_type": "page"},
        {"item_id": "   "},
        {"tokens_saved_est": -1},
        {"helped": None},
    ],
)
def test_invalid_reports_are_rejected_and_not_stored(client, db, patch):
    payload = {"item_type": "note", "item_id": "n1", "helped": True, **patch}
    assert client.post("/outcomes/report", json=payload).status_code == 422
    assert db.execute("SELECT COUNT(*) c FROM note_outcomes").fetchone()["c"] == 0


def test_stats_returns_history_newest_first_and_accepts_slash_ids(client, db):
    item = "plugin:foo/bar"
    _report(client, item_id=item, item_type="toolbox", agent="a")
    _report(client, item_id=item, item_type="toolbox", agent="b", helped=False)
    body = client.get(f"/outcomes/stats/toolbox/{item}").json()
    assert body["item_id"] == item
    assert [h["agent_id"] for h in body["history"]] == ["b", "a"]
    assert body["history"][0]["helped"] is False
    assert body["stats"]["distinct_helped_agents"] == 1
    assert client.get("/outcomes/stats/banana/x").status_code == 422


def test_top_ranks_by_distinct_agents_and_filters_type(client, db):
    for _ in range(10):
        _report(client, item_id="spammed", agent="a")
    for agent in ("a", "b", "c"):
        _report(client, item_id="agreed", agent=agent)
    _report(client, item_id="tool", item_type="toolbox")
    items = client.get("/outcomes/top").json()["items"]
    assert items[0]["item_id"] == "agreed"
    only = client.get("/outcomes/top", params={"item_type": "toolbox"}).json()["items"]
    assert [i["item_id"] for i in only] == ["tool"]
    assert len(client.get("/outcomes/top", params={"limit": 1}).json()["items"]) == 1


def test_suppressed_lists_only_repeatedly_negative_items(client, db):
    _report(client, item_id="good", agent="a")
    _report(client, item_id="once", helped=False, agent="a")
    _report(client, item_id="bad", helped=False, agent="a")
    _report(client, item_id="bad", helped=False, agent="b")
    items = client.get("/outcomes/suppressed").json()["items"]
    assert [i["item_id"] for i in items] == ["bad"]


# --- log_recall_event and /ledger -------------------------------------------


def test_log_recall_event_derives_counts(db):
    hit = log_recall_event("q", matched_ids=["n1", "n2"], session_id="s")
    miss = log_recall_event("q2", top_raw_vec_sim=float("nan"), top_raw_bm25=float("inf"))
    rows = {r["id"]: r for r in db.execute("SELECT * FROM recall_ledger").fetchall()}
    assert (rows[hit]["result_count"], rows[hit]["no_match"]) == (2, 0)
    assert (rows[miss]["result_count"], rows[miss]["no_match"]) == (0, 1)
    assert rows[miss]["top_raw_vec_sim"] is None and rows[miss]["top_raw_bm25"] is None


def test_log_recall_event_is_fail_open(db):
    assert log_recall_event("q", trigger_kind="not-a-kind") is None
    db.execute("DROP TABLE recall_ledger")
    db.commit()
    assert log_recall_event("q") is None


def test_log_recall_event_survives_an_unopenable_database(tmp_path, monkeypatch):
    database._invalidate_connection()
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "missing" / "brain.db")
    try:
        assert log_recall_event("q") is None
    finally:
        database._invalidate_connection()


def test_record_endpoint(client, db):
    response = client.post(
        "/ledger/record", json={"query": "how to deploy", "matched_ids": ["n1"]}
    )
    assert response.json() == {"id": 1, "recorded": True}
    bad = client.post("/ledger/record", json={"query": "q", "trigger_kind": "nope"})
    assert bad.status_code == 422
    db.execute("DROP TABLE recall_ledger")
    db.commit()
    assert client.post("/ledger/record", json={"query": "q"}).status_code == 503


def test_session_ledger_is_ordered_and_linked(client, db):
    first = log_recall_event("one", session_id="s1", matched_ids=["n1"])
    log_recall_event("two", session_id="s1", no_match_reason="below_floor")
    other = log_recall_event("elsewhere", session_id="s2", matched_ids=["n9"])

    _report(client, session_id="s1", tokens_saved_est=300)
    _report(client, item_id="n2", helped=False, session_id="s1", tokens_saved_est=999)
    # No session_id: attributed through the recall event.
    _report(client, item_id="n3", recall_event_id=first, tokens_saved_est=200)
    _report(client, item_id="n9", session_id="s2", recall_event_id=other)

    body = client.get("/ledger/session/s1").json()
    assert [e["query"] for e in body["events"]] == ["one", "two"]
    assert body["events"][1]["no_match"] is True
    assert body["events"][0]["matched_ids"] == ["n1"]
    assert [o["item_id"] for o in body["outcomes"]] == ["n1", "n2", "n3"]
    assert body["summary"] == {
        "total_recalls": 2,
        "hits": 1,
        "no_matches": 1,
        "helped": 2,
        "hurt": 1,
        "tokens_saved_est": 500,
    }


def test_session_ledger_unknown_session_is_empty(client):
    body = client.get("/ledger/session/none").json()
    assert body["events"] == [] and body["outcomes"] == []
    assert body["summary"]["total_recalls"] == 0


def test_roi_is_receipt_gated_and_windowed(client, db):
    for _ in range(3):
        log_recall_event("noise", matched_ids=["dud", "good"])
    log_recall_event("twice", matched_ids=["rare"])
    log_recall_event("twice", matched_ids=["rare"])
    log_recall_event("gap")
    old = log_recall_event("ancient", matched_ids=["dud"])
    _age(db, "recall_ledger", old, 30)

    _report(client, item_id="good", agent="a", tokens_saved_est=1000)
    _report(client, item_id="good", agent="b", tokens_saved_est=500)
    _report(client, item_id="dud", agent="c", helped=False, tokens_saved_est=7777)
    stale = _report(client, item_id="dud", agent="a", tokens_saved_est=5000)
    _age(db, "note_outcomes", stale["id"], 30)

    body = client.get("/ledger/roi", params={"days": 7}).json()
    assert body["window_days"] == 7
    assert body["total_recalls"] == 6
    assert (body["hit_count"], body["no_match_count"]) == (5, 1)
    assert body["hit_rate"] == 0.8333 and body["no_match_rate"] == 0.1667
    assert body["outcome_reports"] == 3
    assert (body["helped_count"], body["hurt_count"]) == (2, 1)
    assert body["helped_rate"] == 0.6667
    assert body["distinct_items_reused"] == 1
    assert body["distinct_agents"] == 3
    assert body["receipt_gated_tokens_saved"] == 1500
    assert body["top_reused_items"] == [
        {
            "item_type": "note",
            "item_id": "good",
            "helped_count": 2,
            "distinct_agents": 2,
            "tokens_saved_est": 1500,
        }
    ]
    assert body["zero_value_candidates"] == [
        {"item_id": "dud", "recall_count": 3, "hurt_count": 1}
    ]
    wide = client.get("/ledger/roi", params={"days": 60}).json()
    assert wide["receipt_gated_tokens_saved"] == 6500
    assert wide["zero_value_candidates"] == []


def test_roi_empty_and_bounds(client):
    body = client.get("/ledger/roi").json()
    assert body["total_recalls"] == 0 and body["hit_rate"] == 0.0
    assert body["helped_rate"] == 0.0 and body["receipt_gated_tokens_saved"] == 0
    assert client.get("/ledger/roi", params={"days": 0}).status_code == 422


def test_no_matches_groups_queries_and_respects_window(client, db):
    first = log_recall_event("Rotate  Vercel token", caller_source="codex")
    _age(db, "recall_ledger", first, 1)
    log_recall_event("rotate vercel token", caller_source="claude", no_match_reason="floor")
    log_recall_event("something else")
    log_recall_event("found", matched_ids=["n1"])
    old = log_recall_event("expired gap")
    _age(db, "recall_ledger", old, 30)

    body = client.get("/ledger/no-matches").json()
    assert body["total_no_matches"] == 3
    assert body["distinct_queries"] == 2
    top = body["items"][0]
    assert top["count"] == 2
    assert top["query"] == "rotate vercel token"
    assert top["caller_sources"] == ["claude", "codex"]
    assert top["reasons"] == ["floor"]
    assert top["first_seen_at"] < top["last_seen_at"]
    assert first is not None
    assert len(client.get("/ledger/no-matches", params={"limit": 1}).json()["items"]) == 1
