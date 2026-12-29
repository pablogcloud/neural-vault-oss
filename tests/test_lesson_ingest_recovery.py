"""A saved lesson must be either ingested or claimable after explicit replay."""
import asyncio
import sqlite3

import pytest

from brain import database as db, migrate
from brain.api import ingest, sessions
from brain.workers import ingest_worker as worker


BODY = (
    "VERIFIED_LESSON polarity=worked id=abc0123456789def\n"
    "PROBLEM: A stalled import left a report empty.\n"
    "RULE: Check the import row count before accepting the report.\n"
    "EVIDENCE (test): The complete report had exactly five rows.\n"
    "AGENT: sample\nSESSION: -\n"
)


@pytest.fixture
def captures(tmp_path, monkeypatch):
    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    db._invalidate_connection()
    path = tmp_path / "isolated.db"
    monkeypatch.setattr(db, "DB_PATH", path)
    monkeypatch.setattr(migrate, "DB_PATH", path)
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _: None)
    migrate.init_schema()
    try:
        with db.transaction() as conn:
            conn.execute("INSERT INTO sessions (id,source,started_at) VALUES ('scope','demo','2026-01-01')")
        yield path
    finally:
        db._invalidate_connection()


async def capture(text=BODY):
    req = sessions.InsightRequest(content=text, tags=["demo"])
    return (await sessions.session_insight("scope", req))["artifact_id"]


@pytest.mark.parametrize("state", ["failed", "completed", "missing", "pending", "processing", "ingested"])
def test_concurrent_replay_restores_only_unfinished_work(captures, state):
    aid = asyncio.run(capture())
    with db.transaction() as conn:
        if state == "missing":
            conn.execute("DELETE FROM ingest_queue")
        elif state == "ingested":
            conn.execute("UPDATE session_artifacts SET ingested=1")
            conn.execute("UPDATE ingest_queue SET status='completed'")
        else:
            conn.execute("UPDATE ingest_queue SET status=?", (state,))
        before = conn.execute("SELECT * FROM ingest_queue").fetchall()

    async def concurrent():
        return await asyncio.gather(capture(), capture(), capture())

    assert asyncio.run(concurrent()) == [aid, aid, aid]
    with db.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) FROM session_artifacts").fetchone()[0] == 1
        if state in {"pending", "processing", "ingested"}:
            assert conn.execute("SELECT * FROM ingest_queue").fetchall() == before
        jobs = conn.execute(
            "SELECT artifact_id, priority FROM ingest_queue WHERE status IN ('pending','processing')"
        ).fetchall()
        assert [tuple(j) for j in jobs] == ([] if state == "ingested" else [(aid, 1)])
    if state in {"failed", "completed", "missing"}:
        assert worker._claim_next_ingest_job()["artifact_id"] == aid
        assert worker._claim_next_ingest_job() is None


def test_replay_rolls_back_queue_failure_without_losing_the_artifact(captures):
    aid = asyncio.run(capture())
    with db.transaction() as conn:
        conn.execute("DELETE FROM ingest_queue")
        conn.execute("""CREATE TRIGGER stop BEFORE INSERT ON ingest_queue
                        BEGIN SELECT RAISE(ABORT,'queue unavailable'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="queue unavailable"):
        asyncio.run(capture())
    with db.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) FROM ingest_queue").fetchone()[0] == 0
        assert conn.execute("SELECT content FROM session_artifacts WHERE id=?", (aid,)).fetchone()[0] == BODY
        conn.execute("DROP TRIGGER stop")
    assert asyncio.run(capture()) == aid
    assert worker._claim_next_ingest_job()["artifact_id"] == aid


def test_local_drain_leaves_verified_lessons_for_the_real_worker(captures):
    protected = asyncio.run(capture())
    ordinary = asyncio.run(capture("An ordinary observation."))
    for expected in (1, 0):
        result = asyncio.run(ingest.flush_ingest_batch(ingest.FlushBatchRequest()))
        assert (result["drained"], result["still_pending"]) == (expected, 1)
    assert db.read_query("SELECT status FROM ingest_queue WHERE artifact_id=?", (ordinary,))[0]["status"] == "completed"
    assert worker._claim_next_ingest_job()["artifact_id"] == protected
    assert worker._claim_next_ingest_job() is None


def test_failed_artifact_flag_does_not_leave_a_completed_job(captures, monkeypatch):
    aid = asyncio.run(capture())
    with db.transaction() as conn:
        conn.execute("""CREATE TRIGGER stop_flag BEFORE UPDATE OF ingested ON session_artifacts
                        BEGIN SELECT RAISE(ABORT,'cannot finish'); END""")

    async def ready(*args):
        pass

    async def stop(*args):
        raise asyncio.CancelledError()

    monkeypatch.setattr("brain.workers._boot.wait_for_health_bind", ready)
    monkeypatch.setattr(worker, "process_artifact", ready)
    monkeypatch.setattr(worker.asyncio, "sleep", stop)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(worker.ingest_loop())
    with db.transaction() as conn:
        row = conn.execute("SELECT status,processed_at FROM ingest_queue WHERE artifact_id=?", (aid,)).fetchone()
        assert tuple(row) == ("failed", None)
        assert conn.execute("SELECT ingested FROM session_artifacts WHERE id=?", (aid,)).fetchone()[0] == 0


def _run_one_batch(monkeypatch):
    async def ready():
        pass

    async def stop(*args):
        raise asyncio.CancelledError()

    with monkeypatch.context() as controls:
        controls.setattr("brain.workers._boot.wait_for_health_bind", ready)
        controls.setattr(worker.asyncio, "sleep", stop)
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(worker.ingest_loop())


@pytest.mark.parametrize("near_duplicate", [False, True])
def test_lesson_note_and_receipt_commit_once_on_retry(captures, monkeypatch, near_duplicate):
    from types import SimpleNamespace

    aid = asyncio.run(capture())
    monkeypatch.setattr(worker, "_junk_filter_enabled", lambda: False)
    monkeypatch.setattr(worker, "_near_dedup_enabled", lambda: near_duplicate)
    monkeypatch.setattr(worker, "_async_categorization_enabled", lambda: False)
    monkeypatch.setattr(worker, "classify", lambda *_a, **_kw: SimpleNamespace(primary_tag=None, confidence=0))
    monkeypatch.setattr(worker, "find_write_time_duplicate", lambda *_a, **_kw: {"id": "canonical"})

    def embed(_):
        assert not db.get_connection().in_transaction
        return [1.0] + [0.0] * 383

    monkeypatch.setattr("brain.utils.embeddings.embed", embed)
    with db.transaction() as conn:
        conn.execute("""INSERT INTO notes (id,title,body,strength,created_at,updated_at)
                        VALUES ('canonical','Old report','Similar text',4,'2026-01-01','2026-01-01')""")
        conn.execute("""CREATE TRIGGER reject_completion BEFORE UPDATE OF status ON ingest_queue
                        WHEN NEW.status='completed'
                        BEGIN SELECT RAISE(ABORT,'lost completion'); END""")

    def snapshot():
        with db.transaction() as conn:
            return (
                conn.execute("SELECT strength FROM notes WHERE id='canonical'").fetchone()[0],
                conn.execute("SELECT count(*) FROM notes WHERE body=?", (BODY,)).fetchone()[0],
                conn.execute("SELECT ingested FROM session_artifacts WHERE id=?", (aid,)).fetchone()[0],
                conn.execute("SELECT status FROM ingest_queue ORDER BY id DESC LIMIT 1").fetchone()[0],
            )

    _run_one_batch(monkeypatch)
    assert snapshot() == (4, 0, 0, "failed")
    with db.transaction() as conn:
        conn.execute("DROP TRIGGER reject_completion")
    assert asyncio.run(capture()) == aid
    _run_one_batch(monkeypatch)
    expect = (4.5, 0, 1, "completed") if near_duplicate else (4, 1, 1, "completed")
    assert snapshot() == expect
    assert asyncio.run(capture()) == aid
    # Even a pre-existing duplicate job cannot count one capture twice.
    with db.transaction() as conn:
        conn.execute("INSERT INTO ingest_queue (artifact_id,priority,created_at) VALUES (?,1,'2026-01-01')", (aid,))
    _run_one_batch(monkeypatch)
    assert snapshot() == expect
    assert worker._claim_next_ingest_job() is None


def test_lesson_note_failure_does_not_commit_a_receipt(captures, monkeypatch):
    from types import SimpleNamespace

    aid = asyncio.run(capture())
    monkeypatch.setattr(worker, "_junk_filter_enabled", lambda: False)
    monkeypatch.setattr(worker, "_near_dedup_enabled", lambda: False)
    monkeypatch.setattr(worker, "classify", lambda *_a, **_kw: SimpleNamespace(primary_tag=None, confidence=0))
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _: [1.0] + [0.0] * 383)
    with db.transaction() as conn:
        conn.execute("""CREATE TRIGGER reject_note BEFORE INSERT ON notes
                        BEGIN SELECT RAISE(ABORT,'note unavailable'); END""")
    _run_one_batch(monkeypatch)
    with db.transaction() as conn:
        assert conn.execute("SELECT count(*) FROM notes WHERE body=?", (BODY,)).fetchone()[0] == 0
        assert conn.execute("SELECT ingested FROM session_artifacts WHERE id=?", (aid,)).fetchone()[0] == 0
        row = conn.execute("SELECT status,processed_at FROM ingest_queue WHERE artifact_id=?", (aid,)).fetchone()
        assert tuple(row) == ("failed", None)
