"""Regression checks for stalled HTTP clients and incomplete session captures."""
import asyncio
from pathlib import Path
import runpy
import threading
import urllib.request

import pytest
from fastapi import HTTPException

from brain.api import memory, sessions
from brain.workers import embed_worker


def test_timeout_and_ambiguous_delivery(monkeypatch):
    cli = runpy.run_path(str(Path(__file__).resolve().parents[1] / "bin" / "vault"))
    seen = []

    def slow(request, *, timeout):
        seen.append(timeout)
        raise TimeoutError("test timeout")

    monkeypatch.setattr(urllib.request, "urlopen", slow)
    cfg = {"base_url": "https://example.org", "token": "test-only"}
    for value, expected in [(None, 15), ("bad", 15), ("-1", 15), ("inf", 15), ("31", 31)]:
        seen.clear()
        if value is None:
            monkeypatch.delenv("VAULT_TIMEOUT_SECONDS", raising=False)
        else:
            monkeypatch.setenv("VAULT_TIMEOUT_SECONDS", value)
        with pytest.raises(cli["VaultError"], match="(?i)timed out.*unknown"):
            cli["api_post"](cfg, "/sessions/start", {"source": "test"}, idempotent=False)
        assert seen == [expected]


def test_working_memory_sql_is_off_the_event_loop(monkeypatch):
    loop_id = threading.get_ident()
    calls = []

    def query(*args, **kwargs):
        calls.append(threading.get_ident())
        return []

    monkeypatch.setattr(memory, "read_query", query)
    asyncio.run(memory.build_working_memory(personality={}))
    assert calls and loop_id not in calls


def test_truncated_verified_lesson_is_rejected_before_enqueue(monkeypatch):
    writes = []
    monkeypatch.setattr(sessions, "write_query", lambda *args: writes.append(args) or 7)
    monkeypatch.setattr(sessions, "read_query", lambda *_: [])
    monkeypatch.setattr(sessions, "_company_require_write", lambda *_: None)
    req = sessions.InsightRequest(
        content="VERIFIED_LESSON polarity=worked id=abcdef0123456789",
        tags=["verified-lesson", "rule:abcdef0123456789"],
    )
    with pytest.raises(HTTPException) as e:
        asyncio.run(sessions.session_insight("scope", req))
    assert e.value.status_code == 422
    assert writes == []


@pytest.mark.parametrize("content", [
    "VERIFIED_LESSON", "VERIFIED_LESSON ", "VERIFIED_LESSON polarity",
    "VERIFIED_LESSON polarity=", "VERIFIED_LESSON polarity=worked",
    "VERIFIED_LESSON\nPROBLEM: truncated", "  VERIFIED_LESSON",
])
def test_reserved_lesson_marker_cannot_bypass_validation(monkeypatch, content):
    writes = []
    monkeypatch.setattr(sessions, "write_query", lambda *args: writes.append(args) or 1)
    monkeypatch.setattr(sessions, "_company_require_write", lambda *_: None)
    monkeypatch.setattr(sessions, "read_query", lambda *_: [])
    req = sessions.InsightRequest(content=content, tags=["verified-lesson", "rule:abcdef0123456789"])
    with pytest.raises(HTTPException) as exc:
        asyncio.run(sessions.session_insight("scope", req))
    assert exc.value.status_code == 422
    assert writes == []


def test_non_lesson_and_complete_captures_are_allowed():
    sessions._validate_lesson_capture("Notes about VERIFIED_LESSON examples.", ["verified-lesson"])
    sessions._validate_lesson_capture("VERIFIED_LESSONS overview", ["verified-lesson"])
    sessions._validate_lesson_capture("Here is a build note.", [])
    sessions._validate_lesson_capture("Normal content from an earlier client.", ["verified-lesson"])
    lines = [
        "VERIFIED_LESSON polarity=worked id=abcdef0123456789",
        "PROBLEM: Cached packages were stale.",
        "RULE: Include the lockfile hash in the key.",
        "EVIDENCE (test): Two clean builds passed.",
        "AGENT: sample",
        "SESSION: -",
    ]
    tags = ["verified-lesson", "rule:abcdef0123456789"]
    sessions._validate_lesson_capture("\r\n".join(lines) + "\r\n", tags)
    for i in range(1, len(lines)):
        bad = lines[:i] + lines[i+1:]
        with pytest.raises(HTTPException):
            sessions._validate_lesson_capture("\n".join(bad), tags)
    with pytest.raises(HTTPException):
        sessions._validate_lesson_capture("\n".join(lines), ["rule:1111111111111111"])


def test_catchup_needs_both_progress_and_work():
    normal = embed_worker.EMBED_WORKER_INTERVAL_SEC
    assert embed_worker._pass_interval({"embedded": 3, "missing_remaining": 0}) == normal
    assert embed_worker._pass_interval({"embedded": 0, "missing_remaining": 2}) == normal
    assert embed_worker._pass_interval({"failed": 1, "missing_remaining": 1}) == normal
    assert 0 < embed_worker._pass_interval({"embedded": 1, "missing_remaining": 4}) < normal


def test_session_end_timeout_accepts_only_matching_close(monkeypatch, tmp_path):
    from types import SimpleNamespace

    cli = runpy.run_path(str(Path(__file__).resolve().parents[1] / "bin" / "vault"))
    fn = cli["cmd_session_end"]
    sent = []
    submitted = SimpleNamespace(session="scope", summary="Completed the build", topics="build", provenance="test")
    persisted = dict(id="scope", summary=submitted.summary, ended_at="2026-01-03", topics='["build"]')

    def lost(*args, **kwargs):
        sent.append(kwargs["idempotent"])
        raise cli["VaultTimeout"]("no response")

    monkeypatch.setitem(fn.__globals__, "SESSION_STATE_DIR", str(tmp_path))
    monkeypatch.setitem(fn.__globals__, "api_post", lost)
    def legacy_get(payload):
        def get(cfg, path, params=None):
            if path.endswith("/capture-status"):
                assert params == {"receipt": "close"}
                raise cli["VaultError"]("Legacy server", status_code=404)
            return payload
        return get

    monkeypatch.setitem(fn.__globals__, "api_get", legacy_get(persisted))
    fn(submitted, {})
    assert sent == [False]
    for changed in (dict(id="other"), dict(summary="Different"), dict(ended_at=None), dict(topics="[]")):
        monkeypatch.setitem(fn.__globals__, "api_get", legacy_get({**persisted, **changed}))
        with pytest.raises(cli["VaultTimeout"]):
            fn(submitted, {})
    assert len(sent) == 5


def test_replayed_lesson_has_one_durable_job(monkeypatch, tmp_path):
    import sqlite3
    from contextlib import contextmanager

    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    path = tmp_path / "captures.db"

    @contextmanager
    def unit(*, immediate):
        assert immediate
        db = sqlite3.connect(path)
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    with sqlite3.connect(path) as c:
        c.executescript("""
            CREATE TABLE session_artifacts (id INTEGER PRIMARY KEY, session_id, type,
                content, source_url, metadata, created_at, ingested INTEGER DEFAULT 0);
            CREATE TABLE ingest_queue (artifact_id, priority, created_at, status TEXT DEFAULT 'pending');
            CREATE TRIGGER stop_queue BEFORE INSERT ON ingest_queue
            BEGIN SELECT RAISE(ABORT, 'injected failure'); END;
        """)
    monkeypatch.setattr(sessions, "transaction", unit)
    monkeypatch.setattr(sessions, "read_query", lambda *_: [{"source":"sample"}])
    monkeypatch.setattr(sessions, "_company_require_write", lambda *_: None)
    body = ("VERIFIED_LESSON polarity=worked id=abc0123456789def\n"
            "PROBLEM: Cache hit did not match the lockfile.\n"
            "RULE: Include the lockfile hash in the key.\n"
            "EVIDENCE (test): Clean builds passed.\nAGENT: sample\nSESSION: -\n")
    req = sessions.InsightRequest(content=body, tags=["verified-lesson", "rule:abc0123456789def"])

    async def run():
        with pytest.raises(sqlite3.IntegrityError, match="injected"):
            await sessions.session_insight("first", req)
        with sqlite3.connect(path) as conn:
            assert conn.execute("SELECT count(*) FROM session_artifacts").fetchone()[0] == 0
            conn.execute("DROP TRIGGER stop_queue")
        calls = await asyncio.gather(*(sessions.session_insight("first", req) for _ in range(2)))
        assert calls[0]["artifact_id"] == calls[1]["artifact_id"]
        other = await sessions.session_insight("second", req)
        assert other["artifact_id"] != calls[0]["artifact_id"]

    asyncio.run(run())
    with sqlite3.connect(path) as conn:
        stored = conn.execute("SELECT content FROM session_artifacts").fetchall()
        assert stored == [(body,), (body,)]
        assert conn.execute("SELECT count(*) FROM ingest_queue").fetchone()[0] == 2


def test_manual_backfill_respects_changes_and_eligibility():
    import json
    import sqlite3
    from brain.config import EMBEDDING_DIM
    from scripts import backfill_embeddings as backfill

    with sqlite3.connect(":memory:") as db:
        db.executescript("""
            CREATE TABLE notes (id TEXT PRIMARY KEY, title, body, created_at,
                                review_status, retracted_at, is_cluster);
            CREATE TABLE vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding TEXT);
            INSERT INTO notes VALUES
                ('good','a','b',1,'approved',NULL,0),
                ('edit','a','b',1,'approved',NULL,0),
                ('gone','a','b',1,'rejected',NULL,0),
                ('group','a','b',1,'approved',NULL,1),
                ('retired','a','b',1,'approved','old',0);
            INSERT INTO vec_chunks_v2 VALUES ('retired', '[]');
            INSERT INTO vec_chunks_v2 VALUES ('good', NULL);
        """)
        assert backfill._coverage(db) == (2, 0)
        pending = backfill._missing_note_ids(db)
        assert sorted(r[0] for r in pending) == ["edit", "good"]
        db.execute("UPDATE notes SET body = 'updated' WHERE id='edit'")
        db.commit()
        # Only a complete embedding can turn a missing row into a valid hit.
        vector = json.dumps([1.0] + [0.0] * (EMBEDDING_DIM - 1))
        rows = [(vector, *r) for r in pending]
        assert backfill._flush(db, rows) == 1
        assert backfill._flush(db, rows) == 0
        assert backfill._coverage(db) == (2, 1)
        assert db.execute("SELECT embedding FROM vec_chunks_v2 WHERE note_id='good'").fetchone() == (vector,)
        assert [r[0] for r in backfill._missing_note_ids(db)] == ["edit"]
