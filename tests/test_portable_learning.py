"""Personal learning uses only a disposable Vault. No real profile or provider."""
from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
import sqlite3

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from brain import database as db, learning, migrate
from brain.api import learning as api
from brain.learning_contract import InvalidLesson, matches, normalize, render
from brain.workers import ingest_worker, learning_worker as worker

ITEM = {
    "problem": "The atlas import silently removed the last row.",
    "rule": "Compare input and output counts before publishing the atlas.",
    "polarity": "worked",
    "evidence_kind": "test",
    "evidence": "The river atlas fixture kept all 42 entries.",
}
SID = "abc12345-678"
OTHER = "def12345-678"
NOW = "2025-07-10T11:21:00+00:00"


@pytest.fixture
def vault(tmp_path, monkeypatch):
    for option in ("COMPANY_VAULT", "VAULT_LEARNING_ENABLED", "VAULT_APPROVAL_MODE"):
        monkeypatch.delenv(option, raising=False)
    db._invalidate_connection()
    path = tmp_path / "isolated.db"
    for module in (db, migrate):
        monkeypatch.setattr(module, "DB_PATH", path)
    migrate.init_schema()
    app = FastAPI()
    app.include_router(api.router)
    try:
        with TestClient(app) as client:
            yield client
    finally:
        db._invalidate_connection()


def session(sid=SID, summary=ITEM["evidence"], topics=(), closed=True):
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO sessions(id,source,started_at,ended_at,topics,summary) VALUES (?,?,?,?,?,?)",
            (sid, "demo", NOW, NOW if closed else None, json.dumps(topics), summary),
        )


def recall(sid=SID, note="sample"):
    with db.transaction() as conn:
        conn.execute("""INSERT OR IGNORE INTO notes(id,title,body,created_at,updated_at)
                        VALUES (?,?,?,?,?)""", (note, "Demo", "Example note.", NOW, NOW))
        return conn.execute(
            """INSERT INTO recall_ledger(session_id,trigger_kind,query,matched_ids,result_count,created_at)
               VALUES (?,'search_v2','atlas',?,1,?)""", (sid, json.dumps([note]), NOW)
        ).lastrowid


def rate(vault, event, note="sample", helped=True, sid=SID):
    return vault.post("/learning/feedback", json=dict(session_id=sid, event=event, note=note, helped=helped))


def count(table):
    return db.get_connection().execute("SELECT count(*) FROM " + table).fetchone()[0]


@pytest.mark.parametrize("change", [
    {"rule": "be better"}, {"problem": None}, {"evidence": "unknown"}, {"polarity": "maybe"},
    {"evidence_kind": "session"}, {"evidence_kind": "user"}, {"evidence_kind": "commit"},
    {"evidence_kind": "path", "evidence": "../local/example.txt"},
    {"rule": "The atlas is confidential and must stay here."},
    {"rule": "Leave this comment for sample@example.test only."},
    {"evidence": "send the report to sample%40example.test"},
    {"evidence": "Do not collect the password=example_rejected_123"},
    {"evidence": "Do not collect https://user:pass@example.org/a"},
    {"evidence": "See the copy in " + "C:" + "\\Users\\demo\\report"},
    {"unknown": "do not copy host metadata"}, {"rule": ITEM["problem"]},
    {"evidence_kind": "url", "evidence": "https://example.org/a?key=sample"},
])
def test_rejected_before_storage(vault, change):
    data = {**ITEM, **change}
    with pytest.raises(InvalidLesson):
        normalize(data)
    response = vault.post("/learning/lessons", json=data)
    assert response.status_code == 422
    assert not set(response.json()).intersection(data)
    assert count("sessions") == count("ingest_queue") == count("learning_lessons") == 0


def test_invalid_json_does_not_echo_the_request(vault):
    response = vault.post("/learning/lessons", content=b'{"rule":"reserved-example')
    assert response.status_code == 422 and "reserved-example" not in response.text
    assert vault.post("/learning/lessons", content=b"x" * 32769).status_code == 413


def test_concurrent_recorder_and_queue_recovery(vault):
    item = dict(ITEM, evidence="Café & 雨 maps kept all 42\nentries.")
    with ThreadPoolExecutor(4) as pool:
        receipts = list(pool.map(lambda _: vault.post("/learning/lessons", json=item).json(), range(6)))
    assert len({r["artifact_id"] for r in receipts}) == 1
    r = receipts[0]
    path = "/learning/lessons/" + r["rule_id"]
    assert matches(vault.get(path).json(), normalize(item), r)
    assert count("sessions") == count("session_artifacts") == count("learning_lessons") == count("ingest_queue") == 1
    stored = db.read_query("SELECT * FROM session_artifacts")[0]
    body, tags = render(normalize(item), r["session_id"])
    assert stored["content"] == body and len(body.splitlines()) == 6
    assert "Café & 雨" in body and json.loads(stored["metadata"])["tags"] == tags
    assert "Café" not in json.dumps(r, ensure_ascii=False)
    with db.transaction() as conn:
        conn.execute("UPDATE ingest_queue SET status='failed'")
    assert vault.get(path).json()["state"] == "failed"
    assert vault.post("/learning/lessons", json=item).json() == r
    assert count("ingest_queue") == 2
    assert vault.post("/learning/lessons", json=ITEM).status_code == 409
    assert count("session_artifacts") == 1


def test_atomic_failure_does_not_leave_a_record(vault):
    with db.transaction() as conn:
        conn.execute("CREATE TRIGGER stop BEFORE INSERT ON ingest_queue BEGIN SELECT RAISE(ABORT,'stop'); END")
    with pytest.raises(sqlite3.IntegrityError):
        vault.post("/learning/lessons", json=ITEM)
    assert count("learning_lessons") == count("sessions") == count("session_artifacts") == 0


def test_verified_result_controls_review_and_promotion(vault):
    proof = "The river map passed both import checks."
    session(summary="Task: Build atlas Result: Fixed Proof: " + proof + " Next: Publish atlas")
    session(OTHER, "A second session failed the check.")
    event = recall()
    assert rate(vault, event, sid=OTHER).status_code == 422
    assert rate(vault, event, note="different").status_code == 422
    assert rate(vault, True).status_code == 422
    assert count("note_outcomes") == 0
    assert vault.post("/learning/run").json() == {"state": "complete", "audited": 2}
    status = vault.get("/learning/status").json()
    assert status["feedback"] == {"unrated": 2} and status["sessions"] == {"review": 2}
    rows = vault.get("/learning/reviews").json()
    assert len(rows["reviews"]) == 2 and proof not in json.dumps(rows)
    path = f"/learning/reviews/{SID}/approve"
    item = dict(ITEM, evidence_kind="session", evidence=proof)
    assert vault.post(path, json=item).status_code == 409
    receipt = rate(vault, event).json()
    assert receipt["helped"] and receipt == rate(vault, event).json()
    assert vault.get(f"/learning/feedback/{receipt['outcome_id']}").json() == receipt
    assert rate(vault, event, helped=False).status_code == 409
    assert count("note_outcomes") == 1
    assert vault.post(path, json=item).status_code == 409  # late feedback needs a new scan
    worker.run_once(manual=True)
    assert vault.post(path, json=dict(item, evidence="This statement is not in the session.")).status_code == 422
    assert count("learning_lessons") == 0
    result = vault.post(path, json=item).json()
    assert matches(result, item)
    assert vault.post(path, json=item).json() == result
    assert vault.post(f"/learning/reviews/{OTHER}/dismiss").status_code == 200
    assert worker.run_once(manual=True)["audited"] == 2
    assert learning.status()["sessions"] == {"approved": 1, "dismissed": 1}
    assert count("learning_lessons") == count("ingest_queue") == 1


def test_private_quiet_edited_and_open_sessions(vault):
    session(summary="Fixed a previously broken atlas import.")
    session(OTHER, "Completed the atlas import normally.")
    session("abcdef00-101", "A failed check for demo@example.org.")
    session("abcdef00-102", "Failed to import", topics=["no-learn"])
    session("abcdef00-103", "An unfinished task failed", closed=False)
    worker.run_once(manual=True)
    assert learning.status()["sessions"] == {"excluded": 2, "review": 1, "quiet": 1}
    with db.transaction() as conn:
        conn.execute("UPDATE sessions SET topics=? WHERE id=?", ('["private"]', SID))
    assert vault.post(f"/learning/reviews/{SID}/dismiss").status_code == 409
    worker.run_once(manual=True)
    assert vault.get("/learning/reviews").json() == {"reviews": []}
    assert count("learning_votes") == count("learning_lessons") == 0
    assert all(r["fingerprint"] is None for r in db.read_query(
        "SELECT * FROM learning_audits WHERE decision='excluded'"))


def test_only_paired_outcomes_count(vault):
    session(summary="The test detected a failed path.")
    event = recall()
    with db.transaction() as conn:
        for target, item in ((event + 1, "sample"), (event, "other")):
            conn.execute("""INSERT INTO note_outcomes(item_id,session_id,recall_event_id,helped,created_at)
                            VALUES (?,?,?,1,?)""", (item, SID, target, NOW))
    worker.run_once(manual=True)
    assert learning.status()["feedback"] == {"unrated": 1}
    assert rate(vault, event, helped=False).status_code == 200
    worker.run_once(manual=True)
    assert learning.status()["feedback"] == {"verified": 1}
    with db.transaction() as conn:
        conn.execute("""INSERT INTO note_outcomes(item_id,session_id,recall_event_id,helped,created_at)
                        VALUES ('sample',?,?,1,?)""", (SID, event, NOW))
    worker.run_once(manual=True)
    assert learning.status()["feedback"] == {"conflict": 1}


def test_hourly_lease_restart_and_late_sessions(vault, monkeypatch):
    session()
    assert worker.run_once()["state"] == "disabled"
    assert count("learning_clock") == 0
    monkeypatch.setenv("VAULT_LEARNING_ENABLED", "1")
    now = [10000]
    monkeypatch.setattr(worker.time, "time", lambda: now[0])
    assert vault.get("/learning/status").json()["hourly_status"] == "awaiting-first-run"
    assert worker.run_once()["audited"] == 1
    assert vault.get("/learning/status").json()["hourly_status"] == "current"
    session(OTHER)
    now[0] += 3599
    assert worker.run_once(manual=True)["audited"] == 2
    assert learning.status()["last_hourly"] == 10000
    assert worker.run_once()["state"] == "current"
    now[0] += 1
    assert worker.run_once()["audited"] == 2
    with db.transaction() as conn:
        conn.execute("UPDATE learning_clock SET owner='other',lease_until=?", (now[0] + 10,))
    assert worker.run_once(manual=True)["state"] == "busy"
    now[0] += 11
    assert worker.run_once(manual=True)["state"] == "complete"
    assert count("learning_audits") == 2
    now[0] += 4000
    assert vault.get("/learning/status").json()["hourly_status"] == "overdue"


def test_company_mode_denies_worker_and_routes(vault, monkeypatch):
    monkeypatch.setenv("COMPANY_VAULT", "1")
    monkeypatch.setenv("VAULT_LEARNING_ENABLED", "1")
    assert not worker.enabled() and worker.run_once(manual=True)["state"] == "disabled"
    for path in ("status", "digest", "reviews"):
        assert vault.get("/learning/" + path).status_code == 403
    assert vault.post("/learning/lessons", json=ITEM).status_code == 403
    assert vault.post("/learning/run").status_code == 403
    assert count("learning_clock") == count("learning_lessons") == 0


def test_recorded_lesson_is_not_sent_to_a_classifier_or_merged(vault, monkeypatch):
    monkeypatch.setattr(ingest_worker, "classify", lambda *_a, **_kw: pytest.fail("classifier called"))
    monkeypatch.setattr(ingest_worker, "_near_dedup_enabled", lambda: True)
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _: [1.0] + [0.0] * 383)
    monkeypatch.setenv("VAULT_APPROVAL_MODE", "review")
    for item in (ITEM, dict(ITEM, rule=ITEM["rule"] + " Check the export as well.")):
        assert vault.post("/learning/lessons", json=item).status_code == 200
        job = ingest_worker._claim_next_ingest_job()
        assert asyncio.run(ingest_worker.process_artifact(job)) is True
    assert count("notes") == count("learning_lessons") == 2
    assert vault.get("/learning/digest").json() == {"lessons": []}
    first = db.read_query("SELECT note_id FROM learning_lessons ORDER BY rowid")[0]["note_id"]
    with db.transaction() as conn:
        conn.execute("UPDATE notes SET review_status='approved' WHERE id=?", (first,))
    assert vault.get("/learning/digest").json()["lessons"][0]["rule"] == ITEM["rule"]
    session()
    event = recall(note=first)
    assert rate(vault, event, note=first).status_code == 200
    worker.run_once(manual=True)
    worker.run_once(manual=True)
    assert learning.status()["disputed"] == 0
    assert vault.get("/learning/digest").json()["lessons"][0]["helpful_sessions"] == 1
    session(OTHER)
    hurt = recall(sid=OTHER, note=first)
    assert rate(vault, hurt, note=first, sid=OTHER, helped=False).status_code == 200
    worker.run_once(manual=True)
    assert learning.status()["disputed"] == 1
    assert vault.get("/learning/digest").json()["lessons"] == []
    with db.transaction() as conn:
        conn.execute("UPDATE sessions SET topics=? WHERE id=?", ('["sensitive"]', OTHER))
    worker.run_once(manual=True)
    assert learning.status()["disputed"] == 0
    with db.transaction() as conn:
        conn.execute("UPDATE notes SET retracted_at=?", (NOW,))
    assert vault.get("/learning/digest").json()["lessons"] == []


def test_audit_resumes_after_a_failed_batch(vault, monkeypatch):
    monkeypatch.setattr(worker, "BATCH", 1)
    session(summary="The import test failed.")
    session(OTHER, "The import was fixed.")
    with db.transaction() as conn:
        conn.execute("""CREATE TRIGGER interrupt BEFORE INSERT ON learning_audits
                        WHEN new.session_id='def12345-678' BEGIN SELECT RAISE(ABORT,'stopped'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        worker.run_once(manual=True)
    assert count("learning_audits") == 1
    assert learning.status()["last_completed"] is None
    with db.transaction() as conn:
        conn.execute("DROP TRIGGER interrupt")
    assert worker.run_once(manual=True)["audited"] == 2
    assert learning.status()["sessions"] == {"review": 2}


def test_scheduled_loop_waits_until_boot_and_survives_a_failed_pass(vault, monkeypatch):
    monkeypatch.setenv("VAULT_LEARNING_ENABLED", "1")
    session()
    events = []
    original = worker.run_once

    async def boot():
        events.append("boot")

    async def pause(seconds):
        events.append(seconds)
        if seconds == 3600:
            raise asyncio.CancelledError

    def run():
        events.append("pass")
        if events.count("pass") == 1:
            raise sqlite3.OperationalError("busy")
        return original()

    monkeypatch.setattr(worker, "wait_for_health_bind", boot)
    monkeypatch.setattr(worker.asyncio, "sleep", pause)
    monkeypatch.setattr(worker, "run_once", run)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(worker.learning_loop())
    assert events == ["boot", "pass", 60, "pass", 3600]
    assert count("learning_audits") == 1


def test_agent_tools_use_the_verified_receipt_and_respect_organization_mode(vault, monkeypatch):
    from brain import mcp_server as mcp

    async def bridge(method, path, **options):
        return vault.request(method, path, **options).json()

    monkeypatch.setattr(mcp, "_api", bridge)
    ack = json.loads(asyncio.run(mcp.record_verified_lesson(**ITEM)))
    assert matches(ack, ITEM)
    assert json.loads(asyncio.run(mcp.record_verified_lesson(**ITEM))) == ack
    assert count("learning_lessons") == 1
    assert json.loads(asyncio.run(mcp.learning_digest())) == {"lessons": []}
    monkeypatch.setenv("COMPANY_VAULT", "1")
    assert "error" in json.loads(asyncio.run(mcp.record_verified_lesson(**ITEM)))
    assert "error" in json.loads(asyncio.run(mcp.learning_digest()))


def test_migration_preserves_existing_database_and_manual_decision(vault):
    session(summary="The atlas import failed on a missing header.")
    worker.run_once(manual=True)
    assert vault.post(f"/learning/reviews/{SID}/dismiss").status_code == 200
    migrate.init_schema()
    worker.run_once(manual=True)
    assert learning.status()["sessions"] == {"dismissed": 1}
    assert count("sessions") == 1


def test_explicit_lesson_without_summary_and_secret_only_artifact(vault):
    session(summary=None)
    session(OTHER, summary=None)
    with db.transaction() as conn:
        for sid, content in ((SID, ITEM["rule"]), (OTHER, "A restricted example that must be withheld.")):
            conn.execute("""INSERT INTO session_artifacts(session_id,type,metadata,content,created_at)
                            VALUES (?,'insight',?,?,?)""", (sid, json.dumps({"kind": "lesson"}), content, NOW))
    worker.run_once(manual=True)
    assert learning.status()["sessions"] == {"review": 1, "excluded": 1}
    assert vault.get("/learning/reviews").json()["reviews"][0]["session_id"] == SID
