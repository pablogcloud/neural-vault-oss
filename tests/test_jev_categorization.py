"""Offline gates for hybrid Jev categorization and legacy unsorted recovery."""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from brain import database as DB
from brain.database import DatabaseSwappedError
from brain.api import ingest as ingest_api
from brain.api import notes as notes_api
from brain.api import search as search_api
from brain.models import SearchRequest
from brain.utils.jev import (
    JevDecision,
    JevError,
    build_payload,
    categorize,
    parse_relevance_response,
    parse_response,
)
from brain.workers import categorization_worker as CW
from brain.workers import ingest_worker as IW


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    db_path = tmp_path / "brain.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE notes (
            id TEXT PRIMARY KEY, title TEXT, category TEXT, body TEXT,
            tags TEXT, strength REAL, is_cluster INTEGER NOT NULL DEFAULT 0,
            created_at TEXT, updated_at TEXT, provenance TEXT,
            source_url TEXT, valid_until TEXT
        );
        CREATE TABLE chunks (note_id TEXT, title TEXT, body TEXT, tags TEXT);
        CREATE TABLE vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding TEXT);
        CREATE TABLE links (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id TEXT, target_id TEXT, relation TEXT,
            base_strength REAL, effective_strength REAL, provenance TEXT,
            evidence_json TEXT, created_at TEXT, created_by_run_id TEXT,
            UNIQUE(source_id, target_id, relation)
        );
        CREATE TABLE categorization_jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, note_id TEXT NOT NULL,
            content_hash TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
            primary_tag TEXT, category TEXT, secondary_tags TEXT DEFAULT '[]',
            confidence REAL, provider TEXT, raw_response TEXT, error TEXT,
            attempt_count INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL, processing_started_at TEXT,
            completed_at TEXT, next_eligible_at TEXT,
            last_attempt_no INTEGER NOT NULL DEFAULT 0,
            baseline_category TEXT NOT NULL DEFAULT 'unsorted',
            UNIQUE(note_id, content_hash)
        );
        CREATE TABLE categorization_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, job_id INTEGER NOT NULL,
            attempt_no INTEGER NOT NULL, status TEXT NOT NULL, provider TEXT,
            raw_response TEXT, error TEXT, started_at TEXT NOT NULL,
            finished_at TEXT, UNIQUE(job_id, attempt_no)
        );
        CREATE TABLE categorization_provider_state (
            provider TEXT PRIMARY KEY, not_before TEXT, updated_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr(DB, "DB_PATH", db_path)
    DB._invalidate_connection()
    yield db_path
    DB._invalidate_connection()


def _seed_note(
    db_path, *, note_id="n1", title="Resolved bug", body="The root cause was fixed.",
    category="unsorted"
):
    now = "2026-09-18T00:00:00+00:00"
    tags = json.dumps([f"kind:{category}", "provenance:codex"])
    with DB.transaction() as conn:
        conn.execute(
            "INSERT INTO notes "
            "(id,title,category,body,tags,strength,created_at,updated_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (note_id, title, category, body, tags, 4.0, now, now),
        )
        conn.execute(
            "INSERT INTO chunks (note_id,title,body,tags) VALUES (?,?,?,?)",
            (note_id, title, body, tags),
        )
        conn.execute(
            "INSERT INTO categorization_jobs (note_id,content_hash,baseline_category,created_at,updated_at) VALUES (?,?,?,?,?)",
            (note_id, CW.note_content_hash(title, body), category, now, now),
        )


def test_jev_payload_uses_governed_choice_space(monkeypatch):
    monkeypatch.setattr(
        "brain.utils.jev.category_choices",
        lambda: {"solution": "resolved fix", "unsorted": "ambiguous"},
    )
    payload = build_payload("T", "B")
    assert payload["model"] == "~typesafe/jev-latest"
    assert payload["state"] == {"title": "T", "body": "B"}
    assert payload["questions"]["kind"]["criteria"] == {
        "solution": "resolved fix",
        "unsorted": "ambiguous",
    }
    decision = parse_response(
        {
            "model": "typesafe/jev-test",
            "answers": {
                "kind": {
                    "choice": "solution",
                    "probabilities": {"solution": 0.99, "unsorted": 0.01},
                    "confidence": 0.99,
                }
            },
        }
    )
    assert decision.choice == "solution"


@pytest.mark.parametrize("confidence", [None, "bad", -0.1, 1.1, float("nan")])
def test_jev_rejects_invalid_confidence(monkeypatch, confidence):
    monkeypatch.setattr(
        "brain.utils.jev.category_choices", lambda: {"solution": "resolved fix"}
    )
    with pytest.raises(JevError):
        parse_response(
            {
                "answers": {
                    "kind": {"choice": "solution", "confidence": confidence}
                }
            }
        )


def test_jev_http_client_is_injectable_and_uses_decisions_contract(monkeypatch):
    monkeypatch.setattr(
        "brain.utils.jev.category_choices", lambda: {"solution": "resolved fix"}
    )
    observed = {}

    def handler(request: httpx.Request) -> httpx.Response:
        observed["url"] = str(request.url)
        observed["authorization"] = request.headers["Authorization"]
        observed["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "typesafe/jev-test",
                "answers": {
                    "kind": {"choice": "solution", "confidence": 0.9}
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = categorize("Title", "Body", token="test-token", client=client)
    assert result.choice == "solution"
    assert observed["url"] == "https://openrouter.ai/api/alpha/decisions"
    assert observed["authorization"] == "Bearer test-token"
    assert set(observed["payload"]) == {"model", "state", "questions"}


@pytest.mark.parametrize(
    ("status_code", "transient"),
    [
        (400, False),
        (401, False),
        (402, True),
        (403, False),
        (408, True),
        (429, True),
        (500, True),
        (503, True),
    ],
)
def test_jev_http_errors_are_classified_without_response_body(
    monkeypatch, status_code, transient
):
    secret = "jev-secret-that-must-not-leak"
    monkeypatch.setenv("JEV_API_KEY", secret)
    monkeypatch.setattr(
        "brain.utils.jev.category_choices", lambda: {"solution": "resolved fix"}
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            headers={"x-request-id": "req-safe-123", "retry-after": "91"},
            text=f"echoed {request.headers['Authorization']} and {secret}",
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(JevError) as exc_info:
            categorize("Title", "Body", client=client)
    error = exc_info.value
    assert error.transient is transient
    assert error.status_code == status_code
    assert error.request_id == "req-safe-123"
    # 402 billing pauses floor the retry delay at the backoff default (900s),
    # overriding a shorter provider Retry-After.
    expected_retry = 900.0 if status_code == 402 else (91.0 if transient else None)
    assert error.retry_after_seconds == expected_retry
    assert error.error_class == (
        "payment_required" if status_code == 402 else "http_status"
    )
    assert secret not in str(error)
    assert "echoed" not in str(error)
    assert error.raw_response is None


def test_explicit_token_is_redacted_from_provider_request_id_and_worker_log(
    temp_db, monkeypatch, caplog
):
    secret = "injected-secret"
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    monkeypatch.setattr(
        "brain.utils.jev.category_choices", lambda: {"solution": "resolved fix"}
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            headers={"x-request-id": request.headers["Authorization"]},
            text="denied",
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(JevError) as exc_info:
            categorize("Title", "Body", token=secret, client=client)
        assert secret not in str(exc_info.value)
        assert secret not in (exc_info.value.request_id or "")

        _seed_note(temp_db)
        job = CW._claim_next_job()
        caplog.set_level(logging.WARNING, logger="categorization")
        asyncio.run(
            CW.process_categorization_job(
                job,
                lambda title, body: categorize(
                    title, body, token=secret, client=client
                ),
            )
        )
    assert secret not in caplog.text
    persisted = DB.read_query(
        "SELECT error FROM categorization_jobs WHERE id = ?", (job["id"],)
    )[0]["error"]
    assert secret not in persisted


def test_explicit_token_is_redacted_from_success_evidence_storage_and_logs(
    temp_db, monkeypatch, caplog
):
    secret = "injected-success-secret"
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    monkeypatch.setattr(
        "brain.utils.jev.category_choices", lambda: {"solution": "resolved fix"}
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": secret,
                "provider_echo": {"token": secret},
                "answers": {
                    "kind": {"choice": "solution", "confidence": 0.9}
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        decision = categorize("Title", "Body", token=secret, client=client)
        assert secret not in json.dumps(decision.raw_response)
        assert secret not in json.dumps(CW._decision_evidence(decision))

        _seed_note(temp_db, category="lesson")
        job = CW._claim_next_job()
        caplog.set_level(logging.WARNING, logger="categorization")
        asyncio.run(
            CW.process_categorization_job(
                job,
                lambda title, body: categorize(
                    title, body, token=secret, client=client
                ),
            )
        )

    persisted = {
        "job": DB.read_query(
            "SELECT provider, raw_response, error FROM categorization_jobs "
            "WHERE id = ?",
            (job["id"],),
        ),
        "attempts": DB.read_query(
            "SELECT provider, raw_response, error FROM categorization_attempts "
            "WHERE job_id = ?",
            (job["id"],),
        ),
    }
    assert secret not in caplog.text
    assert secret not in json.dumps(persisted)


@pytest.mark.parametrize("model", [123, "x" * 201, "bad\nmodel"])
def test_jev_rejects_non_string_unbounded_or_nonprintable_model(monkeypatch, model):
    monkeypatch.setattr(
        "brain.utils.jev.category_choices", lambda: {"solution": "resolved fix"}
    )
    with pytest.raises(JevError, match="model"):
        parse_response(
            {
                "model": model,
                "answers": {
                    "kind": {"choice": "solution", "confidence": 0.9}
                },
            }
        )


@pytest.mark.parametrize(
    ("retry_after", "expected"),
    [
        ("inf", None),
        ("nan", None),
        ("-1", None),
        ("not-a-delay", None),
        ("999999999999999999999999", 86400.0),
    ],
)
def test_retry_after_rejects_nonfinite_and_caps_unrepresentable_values(
    monkeypatch, retry_after, expected
):
    monkeypatch.setenv("JEV_API_KEY", "configured")
    monkeypatch.setattr(
        "brain.utils.jev.category_choices", lambda: {"solution": "resolved fix"}
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, headers={"retry-after": retry_after})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(JevError) as exc_info:
            categorize("Title", "Body", client=client)
    assert exc_info.value.retry_after_seconds == expected


def test_huge_retry_after_requeues_with_safe_persisted_eligibility(
    temp_db, monkeypatch
):
    monkeypatch.setenv("JEV_API_KEY", "configured")
    monkeypatch.setattr(
        "brain.utils.jev.category_choices", lambda: {"solution": "resolved fix"}
    )
    fixed_now = datetime(2099, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(CW, "_utcnow", lambda: fixed_now)
    _seed_note(temp_db)
    job = CW._claim_next_job()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            headers={"retry-after": "999999999999999999999999"},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        asyncio.run(
            CW.process_categorization_job(
                job, lambda title, body: categorize(title, body, client=client)
            )
        )

    row = DB.read_query(
        "SELECT status, next_eligible_at FROM categorization_jobs WHERE id = ?",
        (job["id"],),
    )[0]
    assert row == {
        "status": "pending",
        "next_eligible_at": "2099-01-02T00:00:00+00:00",
    }


def test_jev_402_honors_billing_backoff_env_and_larger_retry_after(monkeypatch):
    monkeypatch.setenv("JEV_API_KEY", "configured")
    monkeypatch.setenv("JEV_BILLING_BACKOFF_SECONDS", "120")
    monkeypatch.setattr(
        "brain.utils.jev.category_choices", lambda: {"solution": "resolved fix"}
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, headers={"retry-after": "5000"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(JevError) as exc_info:
            categorize("Title", "Body", client=client)
    assert exc_info.value.transient is True
    assert exc_info.value.error_class == "payment_required"
    # Provider Retry-After wins when it exceeds the billing floor.
    assert exc_info.value.retry_after_seconds == 5000.0


def _http402_client():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, headers={"retry-after": "91"})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_jev_402_pauses_provider_and_preserves_attempt_budget_at_cap(temp_db, monkeypatch):
    monkeypatch.setenv("JEV_API_KEY", "configured")
    monkeypatch.delenv("JEV_BILLING_BACKOFF_SECONDS", raising=False)
    monkeypatch.setattr(
        "brain.utils.jev.category_choices",
        lambda: {"solution": "resolved fix", "unsorted": "ambiguous"},
    )
    _seed_note(temp_db)
    # Start one attempt below the cap so the claimed attempt hits it.
    with DB.transaction() as conn:
        conn.execute(
            "UPDATE categorization_jobs SET attempt_count = ? WHERE note_id = 'n1'",
            (CW._MAX_ATTEMPTS - 1,),
        )
    job = CW._claim_next_job()
    assert job["attempt_count"] == CW._MAX_ATTEMPTS
    with _http402_client() as client:
        delay = asyncio.run(
            CW.process_categorization_job(
                job, lambda title, body: categorize(title, body, client=client)
            )
        )
    assert delay is not None and delay >= 900.0
    row = DB.read_query(
        "SELECT status, attempt_count, error, next_eligible_at FROM categorization_jobs "
        "WHERE id = ?",
        (job["id"],),
    )[0]
    # Billing pause refunds the attempt and never dead-letters to failed.
    assert row["status"] == "pending"
    assert row["attempt_count"] == CW._MAX_ATTEMPTS - 1
    assert "HTTP 402" in row["error"]
    assert row["next_eligible_at"] is not None
    pause = DB.read_query(
        "SELECT not_before FROM categorization_provider_state WHERE provider = 'jev'"
    )[0]
    assert pause["not_before"] > datetime.now(timezone.utc).isoformat()
    # No job is claimable while the provider-wide pause is in force.
    assert CW._claim_next_job() is None


def test_jev_402_auto_recovers_when_provider_returns_200(temp_db, monkeypatch):
    monkeypatch.setenv("JEV_API_KEY", "configured")
    monkeypatch.delenv("JEV_BILLING_BACKOFF_SECONDS", raising=False)
    monkeypatch.setattr(
        "brain.utils.jev.category_choices",
        lambda: {"solution": "resolved fix", "unsorted": "ambiguous"},
    )
    _seed_note(temp_db)
    job = CW._claim_next_job()
    with _http402_client() as client:
        asyncio.run(
            CW.process_categorization_job(
                job, lambda title, body: categorize(title, body, client=client)
            )
        )
    assert DB.read_query("SELECT attempt_count FROM categorization_jobs WHERE id = ?", (job["id"],))[0]["attempt_count"] == 0
    # Credits topped up: billing backoff elapses (pause/next_eligible in the past).
    with DB.transaction() as conn:
        conn.execute(
            "UPDATE categorization_provider_state SET not_before = '2000-01-01T00:00:00+00:00'"
        )
        conn.execute("UPDATE categorization_jobs SET next_eligible_at = NULL WHERE id = ?", (job["id"],))
    recovered = CW._claim_next_job()
    assert recovered is not None and recovered["id"] == job["id"]
    asyncio.run(
        CW.process_categorization_job(
            recovered,
            lambda title, body: JevDecision(choice="solution", confidence=0.9),
        )
    )
    row = DB.read_query(
        "SELECT status, category FROM categorization_jobs WHERE id = ?", (job["id"],)
    )[0]
    assert row["status"] == "completed" and row["category"] == "solution"
    note = DB.read_query("SELECT category FROM notes WHERE id = 'n1'")[0]
    assert note["category"] == "solution"


def test_revive_billing_failed_jobs_revives_only_matching_rows(temp_db):
    _seed_note(temp_db, note_id="revive-me")
    _seed_note(
        temp_db, note_id="hash-mismatch", title="Changed later", body="New body text."
    )
    _seed_note(temp_db, note_id="curated", title="Curated note", body="Curated body.", category="lesson")
    with DB.transaction() as conn:
        conn.execute(
            "UPDATE categorization_jobs SET status = 'failed', attempt_count = 5, "
            "error = 'Jev provider HTTP 402 request_id=x; retry limit reached (5)'"
        )
        # Hash mismatch: note body changed after its job was versioned.
        conn.execute("UPDATE notes SET body = 'edited after failure' WHERE id = 'hash-mismatch'")
        # Curated: note category moved away from the job baseline.
        conn.execute(
            "UPDATE categorization_jobs SET baseline_category = 'unsorted' WHERE note_id = 'curated'"
        )
    assert CW.revive_billing_failed_jobs() == 1
    rows = {
        r["note_id"]: r["status"]
        for r in DB.read_query("SELECT note_id, status FROM categorization_jobs")
    }
    assert rows == {"revive-me": "pending", "hash-mismatch": "failed", "curated": "failed"}
    revived = DB.read_query(
        "SELECT attempt_count, next_eligible_at, error FROM categorization_jobs "
        "WHERE note_id = 'revive-me'"
    )[0]
    assert revived == {"attempt_count": 0, "next_eligible_at": None, "error": None}
    # Idempotent: a second sweep revives nothing new.
    assert CW.revive_billing_failed_jobs() == 0


@pytest.mark.parametrize(
    "provider_error",
    [httpx.ConnectError("network down"), httpx.ReadTimeout("timed out")],
)
def test_jev_transport_errors_are_transient_and_secret_safe(
    monkeypatch, provider_error
):
    secret = "transport-secret"
    monkeypatch.setenv("JEV_API_KEY", secret)
    monkeypatch.setattr(
        "brain.utils.jev.category_choices", lambda: {"solution": "resolved fix"}
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        raise provider_error

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(JevError) as exc_info:
            categorize("Title", "Body", client=client)
    assert exc_info.value.transient is True
    assert exc_info.value.error_class in {"timeout", "network"}
    assert secret not in str(exc_info.value)


@pytest.mark.parametrize(
    ("response", "error_class"),
    [
        (httpx.Response(200, text="not-json"), "invalid_json"),
        (httpx.Response(200, json=["not", "an", "object"]), "invalid_response"),
    ],
)
def test_jev_unparseable_responses_are_permanent(monkeypatch, response, error_class):
    monkeypatch.setenv("JEV_API_KEY", "configured")
    monkeypatch.setattr(
        "brain.utils.jev.category_choices", lambda: {"solution": "resolved fix"}
    )

    with httpx.Client(transport=httpx.MockTransport(lambda _request: response)) as client:
        with pytest.raises(JevError) as exc_info:
            categorize("Title", "Body", client=client)
    assert exc_info.value.transient is False
    assert exc_info.value.error_class == error_class
    assert exc_info.value.raw_response is None


def test_jev_relevance_response_keeps_evidence_score():
    parsed = parse_relevance_response(
        {
            "model": "typesafe/jev-test",
            "answers": {
                "relevance": {
                    "choice": "relevant",
                    "probabilities": {"relevant": 0.91, "irrelevant": 0.09},
                }
            },
        }
    )
    assert parsed.score == 0.91
    assert parsed.raw_response["answers"]["relevance"]["choice"] == "relevant"


def test_claim_is_single_winner_under_concurrency(temp_db):
    _seed_note(temp_db)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        claimed = list(pool.map(lambda _i: CW._claim_next_job(), range(2)))
    assert sum(job is not None for job in claimed) == 1


def test_stale_reclaim_closes_prior_attempt(temp_db, monkeypatch):
    _seed_note(temp_db, category="lesson")
    first = CW._claim_next_job()
    with DB.transaction() as conn:
        conn.execute(
            "UPDATE categorization_jobs SET processing_started_at = ? WHERE id = ?",
            ("2000-01-01T00:00:00+00:00", first["id"]),
        )
    monkeypatch.setattr(CW, "_STALE_AFTER_SECONDS", 1)
    second = CW._claim_next_job()
    assert second["id"] == first["id"]
    attempts = DB.read_query(
        "SELECT attempt_no, status, finished_at FROM categorization_attempts "
        "WHERE job_id = ? ORDER BY attempt_no",
        (first["id"],),
    )
    assert [(row["attempt_no"], row["status"]) for row in attempts] == [
        (1, "failed"),
        (2, "processing"),
    ]
    assert attempts[0]["finished_at"] is not None


def test_note_first_state_is_readable_before_categorization(temp_db):
    _seed_note(temp_db)
    note = asyncio.run(notes_api.get_note("n1"))
    assert note["body"] == "The root cause was fixed."
    assert note["category"] == "unsorted"
    assert note["categorization"]["status"] == "pending"


def test_success_updates_category_and_persists_only_normalized_evidence(temp_db):
    marker = "must-not-be-persisted"
    secret = "test-token"
    response_body = {
        "model": "typesafe/jev-test",
        "answers": {
            "kind": {
                "choice": "solution",
                "confidence": 0.93,
            }
        },
        "extra_marker": marker,
    }

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"x-request-id": "req-safe-123"},
            json=response_body,
        )

    _seed_note(temp_db)
    job = CW._claim_next_job()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        asyncio.run(
            CW.process_categorization_job(
                job,
                lambda title, body: categorize(
                    title, body, token=secret, client=client
                ),
            )
        )
    row = DB.read_query("SELECT category, tags FROM notes WHERE id='n1'")[0]
    assert row["category"] == "solution"
    assert json.loads(row["tags"]) == ["kind:solution", "provenance:codex"]
    job_row = DB.read_query(
        "SELECT status, raw_response, confidence FROM categorization_jobs WHERE id=?",
        (job["id"],),
    )[0]
    assert job_row["status"] == "completed"
    job_evidence = json.loads(job_row["raw_response"])
    assert job_evidence == {
        "baseline_category": "unsorted",
        "outcome": "overridden",
        "choice": "solution",
        "confidence": 0.93,
        "model": "typesafe/jev-test",
        "request_id": "req-safe-123",
    }
    attempt = DB.read_query(
        "SELECT status, raw_response FROM categorization_attempts WHERE job_id=?",
        (job["id"],),
    )[0]
    assert attempt["status"] == "completed"
    assert json.loads(attempt["raw_response"]) == job_evidence
    assert marker not in json.dumps([job_row, attempt])


def test_category_change_synchronizes_structural_hub(temp_db):
    _seed_note(temp_db)
    now = "2026-09-18T00:00:00+00:00"
    with DB.transaction() as conn:
        conn.execute(
            "INSERT INTO notes "
            "(id,title,category,body,tags,strength,created_at,updated_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            ("hub_behaviour", "Hub", "hub", "Hub", "[]", 4.0, now, now),
        )
    job = CW._claim_next_job()
    decision = JevDecision(choice="lesson", confidence=0.9, raw_response={"ok": True})
    asyncio.run(CW.process_categorization_job(job, lambda _title, _body: decision))
    edge = DB.read_query(
        "SELECT evidence_json FROM links WHERE source_id='n1' "
        "AND target_id='hub_behaviour'"
    )
    assert len(edge) == 1
    assert json.loads(edge[0]["evidence_json"])["kind"] == "category_hub"


def test_slow_jev_does_not_block_note_reads(temp_db):
    _seed_note(temp_db)
    job = CW._claim_next_job()
    started = threading.Event()
    release = threading.Event()
    decision = JevDecision(
        choice="solution", confidence=0.9, raw_response={"ok": True}
    )

    def slow(_title, _body):
        started.set()
        assert release.wait(2)
        return decision

    async def run():
        task = asyncio.create_task(CW.process_categorization_job(job, slow))
        assert await asyncio.to_thread(started.wait, 1)
        note = await notes_api.get_note("n1")
        assert note["categorization"]["status"] == "processing"
        release.set()
        await task

    asyncio.run(run())


def test_provider_failure_is_explicit_and_retryable(temp_db):
    _seed_note(temp_db, category="lesson")
    job = CW._claim_next_job()

    def fail(_title, _body):
        raise RuntimeError("provider unavailable")

    asyncio.run(CW.process_categorization_job(job, fail))
    failed = DB.read_query(
        "SELECT status, error FROM categorization_jobs WHERE id=?", (job["id"],)
    )[0]
    assert failed["status"] == "failed"
    assert "provider unavailable" in failed["error"]
    assert CW.requeue_failed_job(job["id"]) is True


def test_transient_failure_persists_backoff_and_claim_skips_until_eligible(
    temp_db, monkeypatch
):
    _seed_note(temp_db, category="lesson")
    job = CW._claim_next_job()
    fixed_now = datetime(2099, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(CW, "_utcnow", lambda: fixed_now)
    monkeypatch.setattr(CW, "_retry_jitter", lambda _delay: 0.0)

    def throttled(*_args):
        raise JevError(
            "safe throttle",
            transient=True,
            status_code=429,
            retry_after_seconds=90.0,
            error_class="http_status",
        )

    pause = asyncio.run(CW.process_categorization_job(job, throttled))
    row = DB.read_query(
        "SELECT status, next_eligible_at, attempt_count FROM categorization_jobs"
    )[0]
    assert row == {
        "status": "pending",
        "next_eligible_at": "2099-01-01T00:01:30+00:00",
        "attempt_count": 1,
    }
    assert pause == 90.0
    assert CW._claim_next_job() is None

    with DB.transaction() as conn:
        conn.execute(
            "UPDATE categorization_jobs SET next_eligible_at = ?",
            ("2000-01-01T00:00:00+00:00",),
        )
        conn.execute(
            "UPDATE categorization_provider_state SET not_before = ? "
            "WHERE provider = 'jev'",
            ("2000-01-01T00:00:00+00:00",),
        )
    second = CW._claim_next_job()
    assert second["attempt_no"] == 2


def test_retry_after_is_not_truncated_by_exponential_backoff_cap(monkeypatch):
    monkeypatch.setattr(CW, "_BACKOFF_MAX_SECONDS", 3600.0)
    monkeypatch.setattr(CW, "_retry_jitter", lambda _delay: 0.0)
    assert CW._retry_delay_seconds(1, retry_after_seconds=7200.0) == 7200.0


@pytest.mark.parametrize("status_code", [408, 503])
def test_transient_failure_dead_letters_at_attempt_cap(
    temp_db, monkeypatch, status_code
):
    _seed_note(temp_db, category="lesson")
    monkeypatch.setattr(CW, "_MAX_ATTEMPTS", 2)
    monkeypatch.setattr(CW, "_retry_jitter", lambda _delay: 0.0)

    def unavailable(*_args):
        raise JevError(
            "provider unavailable",
            transient=True,
            status_code=status_code,
            error_class="http_status",
        )

    first = CW._claim_next_job()
    asyncio.run(CW.process_categorization_job(first, unavailable))
    with DB.transaction() as conn:
        conn.execute(
            "UPDATE categorization_jobs SET next_eligible_at = ?",
            ("2000-01-01T00:00:00+00:00",),
        )
    second = CW._claim_next_job()
    asyncio.run(CW.process_categorization_job(second, unavailable))

    row = DB.read_query(
        "SELECT status, attempt_count, next_eligible_at, error "
        "FROM categorization_jobs"
    )[0]
    assert row["status"] == "failed"
    assert row["attempt_count"] == 2
    assert row["next_eligible_at"] is None
    assert "retry limit reached" in row["error"]


def test_429_pauses_loop_before_another_job_is_claimed(temp_db, monkeypatch):
    _seed_note(temp_db, category="lesson")
    monkeypatch.setenv("JEV_REMOTE_ENABLED", "1")
    monkeypatch.setenv("JEV_API_KEY", "configured")
    job = CW._claim_next_job()
    monkeypatch.setattr(CW, "_retry_jitter", lambda _delay: 0.0)
    claims = iter([job, pytest.fail])
    monkeypatch.setattr(CW, "_claim_next_job", lambda: next(claims))

    async def throttled(_job):
        return 37.0

    monkeypatch.setattr(CW, "process_categorization_job", throttled)
    slept = []

    async def stop_on_pause(delay):
        slept.append(delay)
        raise asyncio.CancelledError

    monkeypatch.setattr(CW.asyncio, "sleep", stop_on_pause)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(CW.categorization_loop())
    assert slept == [37.0]


def test_429_pause_survives_worker_restart_before_next_claim(temp_db, monkeypatch):
    _seed_note(temp_db, note_id="n1", title="First")
    _seed_note(temp_db, note_id="n2", title="Second")
    fixed_now = datetime(2099, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(CW, "_utcnow", lambda: fixed_now)
    monkeypatch.setattr(CW, "_retry_jitter", lambda _delay: 0.0)

    first = CW._claim_next_job()

    def throttled(*_args):
        raise JevError(
            "safe throttle",
            transient=True,
            status_code=429,
            retry_after_seconds=90.0,
            error_class="http_status",
        )

    assert asyncio.run(CW.process_categorization_job(first, throttled)) == 90.0
    state = DB.read_query(
        "SELECT provider, not_before FROM categorization_provider_state"
    )
    assert state == [
        {"provider": "jev", "not_before": "2099-01-01T00:01:30+00:00"}
    ]

    # A restarted worker has no in-memory sleep state; the persisted gate still
    # prevents it from claiming the second job.
    assert CW._claim_next_job() is None
    second = DB.read_query(
        "SELECT status, attempt_count FROM categorization_jobs WHERE note_id='n2'"
    )[0]
    assert second == {"status": "pending", "attempt_count": 0}


def test_429_job_backoff_and_provider_pause_roll_back_together(
    temp_db, monkeypatch
):
    _seed_note(temp_db, category="lesson")
    job = CW._claim_next_job()
    fixed_now = datetime(2099, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(CW, "_utcnow", lambda: fixed_now)
    monkeypatch.setattr(CW, "_retry_jitter", lambda _delay: 0.0)

    def fail_between_writes(*_args, **_kwargs):
        raise RuntimeError("injected provider-pause failure")

    monkeypatch.setattr(CW, "_persist_provider_pause", fail_between_writes)

    def throttled(*_args):
        raise JevError(
            "safe throttle",
            transient=True,
            status_code=429,
            retry_after_seconds=90.0,
            error_class="http_status",
        )

    with pytest.raises(RuntimeError, match="provider-pause failure"):
        asyncio.run(CW.process_categorization_job(job, throttled))

    assert DB.read_query(
        "SELECT status, next_eligible_at FROM categorization_jobs WHERE id = ?",
        (job["id"],),
    ) == [{"status": "processing", "next_eligible_at": None}]
    assert DB.read_query(
        "SELECT status, finished_at FROM categorization_attempts WHERE job_id = ?",
        (job["id"],),
    ) == [{"status": "processing", "finished_at": None}]
    assert DB.read_query("SELECT provider FROM categorization_provider_state") == []


def test_admin_supersession_flow_keeps_attempt_history_bounded(
    temp_db, monkeypatch
):
    _seed_note(temp_db)
    monkeypatch.setattr(CW, "_ATTEMPT_RETENTION_PER_JOB", 3)
    now = "2026-09-19T00:00:00+00:00"
    for index in range(6):
        with DB.transaction() as conn:
            conn.execute(
                "UPDATE notes SET category = 'lesson' WHERE id = 'n1'"
            )
            assert CW.supersede_categorizations_for_note(
                conn,
                note_id="n1",
                reason=f"manual curation {index}",
                now=now,
            ) == 1
            conn.execute(
                "UPDATE notes SET category = 'unsorted' WHERE id = 'n1'"
            )
        job_id = DB.read_query("SELECT id FROM categorization_jobs")[0]["id"]
        assert CW.prepare_categorization_retry(job_id)["requeued"] is True

    attempts = DB.read_query(
        "SELECT attempt_no, provider FROM categorization_attempts ORDER BY id"
    )
    assert len(attempts) <= 3
    assert attempts[-1]["provider"] == "admin"
    assert any(row["provider"] == "curation" for row in attempts)


def test_revival_flow_prunes_after_attempt_zero_insertion(temp_db, monkeypatch):
    _seed_note(temp_db)
    monkeypatch.setattr(CW, "_ATTEMPT_RETENTION_PER_JOB", 2)
    job_id = DB.read_query("SELECT id FROM categorization_jobs")[0]["id"]
    with DB.transaction() as conn:
        conn.execute(
            "UPDATE categorization_jobs SET status = 'failed' WHERE id = ?",
            (job_id,),
        )
        for attempt_no in (1, 2):
            conn.execute(
                """INSERT INTO categorization_attempts
                     (job_id, attempt_no, status, started_at, finished_at)
                   VALUES (?, ?, 'failed', ?, ?)""",
                (job_id, attempt_no, str(attempt_no), str(attempt_no)),
            )
        revived = CW.enqueue_categorization(
            conn,
            note_id="n1",
            title="Resolved bug",
            body="The root cause was fixed.",
            now="2026-09-19T00:00:00+00:00",
        )

    assert revived == job_id
    attempts = DB.read_query(
        "SELECT attempt_no FROM categorization_attempts ORDER BY id"
    )
    assert len(attempts) == 2
    assert attempts[-1]["attempt_no"] == 0


def test_manual_retry_resets_attempt_budget_and_delay(temp_db, monkeypatch):
    _seed_note(temp_db, category="lesson")
    monkeypatch.setattr(CW, "_MAX_ATTEMPTS", 1)
    job = CW._claim_next_job()

    def unavailable(*_args):
        raise JevError(
            "provider unavailable",
            transient=True,
            status_code=503,
            error_class="http_status",
        )

    asyncio.run(CW.process_categorization_job(job, unavailable))
    result = CW.prepare_categorization_retry(job["id"])
    assert result == {"requeued": True, "reason": None}
    row = DB.read_query(
        "SELECT status, attempt_count, next_eligible_at FROM categorization_jobs"
    )[0]
    assert row == {
        "status": "pending",
        "attempt_count": 0,
        "next_eligible_at": None,
    }
    attempts = DB.read_query(
        "SELECT attempt_no, status, provider, error FROM categorization_attempts "
        "WHERE job_id = ? ORDER BY id",
        (job["id"],),
    )
    assert [attempt["attempt_no"] for attempt in attempts] == [1, 0, -1]
    assert attempts[0]["status"] == "failed"
    assert "provider unavailable" in attempts[0]["error"]
    assert attempts[-1]["provider"] == "admin"

    retried = CW._claim_next_job()
    assert retried["attempt_no"] == 2
    assert DB.read_query(
        "SELECT attempt_count FROM categorization_jobs WHERE id = ?",
        (job["id"],),
    ) == [{"attempt_count": 1}]


def test_manual_retry_attempt_number_survives_pruned_evidence(temp_db, monkeypatch):
    _seed_note(temp_db)
    monkeypatch.setattr(CW, "_MAX_ATTEMPTS", 1)
    job = CW._claim_next_job()
    asyncio.run(
        CW.process_categorization_job(
            job,
            lambda *_args: (_ for _ in ()).throw(RuntimeError("terminal")),
        )
    )
    with DB.transaction() as conn:
        conn.execute(
            "UPDATE categorization_jobs SET last_attempt_no = 41 WHERE id = ?",
            (job["id"],),
        )
        conn.execute(
            "DELETE FROM categorization_attempts WHERE job_id = ?",
            (job["id"],),
        )

    assert CW.prepare_categorization_retry(job["id"])["requeued"] is True
    retried = CW._claim_next_job()
    assert retried["attempt_no"] == 42


def test_hostile_provider_body_never_leaks_and_queue_observability_is_authenticated(
    temp_db, monkeypatch, caplog
):
    secret = "jev-key-echoed-by-hostile-provider"
    access_token = "ingest-observability-token"
    monkeypatch.setenv("JEV_API_KEY", secret)
    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", access_token)
    monkeypatch.setattr(
        "brain.utils.jev.category_choices", lambda: {"solution": "resolved fix"}
    )
    _seed_note(temp_db, category="lesson")
    job = CW._claim_next_job()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            headers={"x-request-id": "safe-request-id"},
            text=f"provider echoed {request.headers['Authorization']} {secret}",
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))

    def hostile_provider(title, body):
        return categorize(title, body, client=client)

    caplog.set_level(logging.WARNING, logger="categorization")
    try:
        asyncio.run(CW.process_categorization_job(job, hostile_provider))
    finally:
        client.close()

    job_row = DB.read_query(
        "SELECT status, error, raw_response FROM categorization_jobs WHERE id = ?",
        (job["id"],),
    )[0]
    attempt_row = DB.read_query(
        "SELECT error, raw_response FROM categorization_attempts WHERE job_id = ?",
        (job["id"],),
    )[0]
    note = asyncio.run(notes_api.get_note("n1"))
    persisted_and_logged = json.dumps(
        {
            "job": job_row,
            "attempt": attempt_row,
            "note": note,
            "logs": caplog.text,
        },
        default=str,
    )
    assert secret not in persisted_and_logged
    assert "provider echoed" not in persisted_and_logged
    assert "safe-request-id" in persisted_and_logged
    assert job_row["raw_response"] is None
    assert attempt_row["raw_response"] is None

    app = FastAPI()
    app.include_router(ingest_api.router)
    with TestClient(app) as api_client:
        assert api_client.get("/ingest/categorization/queue?status=failed").status_code == 401
        assert api_client.get("/ingest/categorization/status").status_code == 401
        response = api_client.get(
            "/ingest/categorization/queue?status=failed",
            headers={"Authorization": f"Bearer {access_token}"},
        )
    assert response.status_code == 200
    assert secret not in response.text
    assert "provider echoed" not in response.text


def test_database_swap_requeues_instead_of_permanent_failure(temp_db, monkeypatch):
    _seed_note(temp_db)
    job = CW._claim_next_job()
    decision = JevDecision(choice="solution", confidence=0.9, raw_response={"ok": True})

    def swapped(*_args, **_kwargs):
        raise DatabaseSwappedError("synthetic swap")

    monkeypatch.setattr(CW, "_apply_decision", swapped)
    asyncio.run(CW.process_categorization_job(job, lambda _title, _body: decision))
    row = DB.read_query(
        "SELECT status, error FROM categorization_jobs WHERE id=?", (job["id"],)
    )[0]
    assert row["status"] == "pending"
    assert "synthetic swap" in row["error"]


def test_reclaimed_job_rejects_late_result_from_old_attempt(temp_db, monkeypatch):
    _seed_note(temp_db)
    first = CW._claim_next_job()
    with DB.transaction() as conn:
        conn.execute(
            "UPDATE categorization_jobs SET processing_started_at = ? WHERE id = ?",
            ("2000-01-01T00:00:00+00:00", first["id"]),
        )
    monkeypatch.setattr(CW, "_STALE_AFTER_SECONDS", 1)
    second = CW._claim_next_job()
    decision = JevDecision(choice="solution", confidence=0.9, raw_response={"ok": True})
    asyncio.run(CW.process_categorization_job(first, lambda _title, _body: decision))
    assert DB.read_query("SELECT category FROM notes WHERE id='n1'")[0][
        "category"
    ] == "unsorted"
    assert DB.read_query(
        "SELECT status, attempt_count FROM categorization_jobs WHERE id=?",
        (first["id"],),
    )[0] == {"status": "processing", "attempt_count": 2}
    asyncio.run(CW.process_categorization_job(second, lambda _title, _body: decision))
    assert DB.read_query("SELECT category FROM notes WHERE id='n1'")[0][
        "category"
    ] == "solution"


def test_low_confidence_keeps_legacy_with_normalized_evidence(temp_db):
    _seed_note(temp_db, category="lesson")
    job = CW._claim_next_job()
    decision = JevDecision(
        choice="solution",
        confidence=0.1,
        raw_response={"answers": {"kind": {"choice": "solution"}}},
    )
    asyncio.run(CW.process_categorization_job(job, lambda _title, _body: decision))
    failed = DB.read_query(
        "SELECT status, raw_response FROM categorization_jobs WHERE id=?",
        (job["id"],),
    )[0]
    assert failed["status"] == "kept_legacy"
    assert json.loads(failed["raw_response"]) == {"baseline_category": "lesson", "choice": "solution", "confidence": 0.1, "outcome": "kept-legacy-low-confidence"}


def test_stale_result_cannot_overwrite_changed_note(temp_db):
    _seed_note(temp_db)
    job = CW._claim_next_job()
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET body = ? WHERE id = 'n1'", ("New body",))
    decision = JevDecision(
        choice="solution", confidence=0.9, raw_response={"answer": "old"}
    )
    asyncio.run(CW.process_categorization_job(job, lambda _title, _body: decision))
    assert DB.read_query("SELECT category FROM notes WHERE id='n1'")[0][
        "category"
    ] == "unsorted"
    stale = DB.read_query(
        "SELECT status FROM categorization_jobs WHERE id=?", (job["id"],)
    )[0]
    assert stale["status"] == "superseded"
    current_hash = CW.note_content_hash("Resolved bug", "New body")
    replacement = DB.read_query(
        "SELECT id, status FROM categorization_jobs "
        "WHERE note_id='n1' AND content_hash=?",
        (current_hash,),
    )[0]
    assert replacement["status"] == "pending"


def test_pending_job_is_superseded_by_reclassify_and_never_claimed(
    temp_db, monkeypatch
):
    _seed_note(temp_db)
    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "test-token")
    asyncio.run(
        ingest_api.ingest_reclassify(
            ingest_api.ReclassifyRequest(
                note_id="n1",
                primary_tag="kind:lesson",
                preserve_existing_tags=True,
            ),
            authorization="Bearer test-token",
        )
    )

    assert DB.read_query("SELECT category FROM notes WHERE id='n1'")[0][
        "category"
    ] == "lesson"
    job = DB.read_query("SELECT id, status FROM categorization_jobs")[0]
    assert job["status"] == "superseded"
    assert asyncio.run(
        ingest_api.categorization_status(authorization="Bearer test-token")
    )["superseded"] == 1
    assert DB.read_query(
        "SELECT status FROM categorization_attempts WHERE job_id=?",
        (job["id"],),
    )[0]["status"] == "superseded"

    monkeypatch.setenv("JEV_REMOTE_ENABLED", "1")
    monkeypatch.setenv("JEV_API_KEY", "offline-test-key")
    monkeypatch.setattr(
        CW,
        "categorize",
        lambda *_args, **_kwargs: pytest.fail("superseded job must not run"),
    )

    async def stop_after_idle(_delay):
        raise asyncio.CancelledError

    monkeypatch.setattr(CW.asyncio, "sleep", stop_after_idle)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(CW.categorization_loop())
    assert DB.read_query("SELECT category FROM notes WHERE id='n1'")[0][
        "category"
    ] == "lesson"


def test_claimed_job_cannot_overwrite_reclassify(temp_db, monkeypatch):
    _seed_note(temp_db)
    job = CW._claim_next_job()
    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "test-token")
    asyncio.run(
        ingest_api.ingest_reclassify(
            ingest_api.ReclassifyRequest(
                note_id="n1",
                primary_tag="kind:lesson",
                preserve_existing_tags=True,
            ),
            authorization="Bearer test-token",
        )
    )
    decision = JevDecision(
        choice="solution", confidence=0.99, raw_response={"answer": "solution"}
    )
    asyncio.run(CW.process_categorization_job(job, lambda *_args: decision))

    note = asyncio.run(notes_api.get_note("n1"))
    assert note["category"] == "lesson"
    assert note["categorization"]["status"] == "superseded"
    assert DB.read_query(
        "SELECT status FROM categorization_jobs WHERE id=?", (job["id"],)
    )[0]["status"] == "superseded"
    assert DB.read_query(
        "SELECT status FROM categorization_attempts WHERE job_id=? "
        "ORDER BY id DESC LIMIT 1",
        (job["id"],),
    )[0]["status"] == "superseded"


def test_completed_job_reclassify_reports_current_note_state(
    temp_db, monkeypatch
):
    _seed_note(temp_db)
    job = CW._claim_next_job()
    decision = JevDecision(
        choice="solution", confidence=0.93, raw_response={"answer": "solution"}
    )
    asyncio.run(CW.process_categorization_job(job, lambda *_args: decision))
    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "test-token")
    asyncio.run(
        ingest_api.ingest_reclassify(
            ingest_api.ReclassifyRequest(
                note_id="n1",
                primary_tag="kind:lesson",
                preserve_existing_tags=True,
            ),
            authorization="Bearer test-token",
        )
    )

    note = asyncio.run(notes_api.get_note("n1"))
    assert note["categorization"]["status"] == "superseded"
    assert note["categorization"]["job_category"] == "solution"
    assert note["categorization"]["category"] == "lesson"
    assert search_api._bulk_categorization(["n1"])["n1"]["status"] == "superseded"
    assert search_api._categorization_status_factor("superseded") == 1.0
    assert search_api._bulk_note_meta(["n1"])["n1"]["category"] == "lesson"

    real_read_query = DB.read_query

    def search_read_query(sql, params=()):
        if "FROM chunks WHERE chunks MATCH" in sql:
            return [{"note_id": "n1", "score": -1.0}]
        return real_read_query(sql, params)

    monkeypatch.setattr(search_api, "read_query", search_read_query)
    monkeypatch.setattr(search_api, "embed", lambda _query: [0.0] * 384)
    monkeypatch.setattr(search_api, "_vec_knn", lambda *_args: [])
    monkeypatch.setattr(search_api, "_bulk_synaptic_scores", lambda _ids: {"n1": 0.0})
    matching = asyncio.run(
        search_api.search(SearchRequest(query="lesson", category="lesson", limit=1))
    )
    stale = asyncio.run(
        search_api.search(SearchRequest(query="lesson", category="solution", limit=1))
    )
    assert [result.note_id for result in matching] == ["n1"]
    assert matching[0].categorization_status == "superseded"
    assert stale == []


def test_stale_hash_retry_points_to_current_job_and_current_job_completes(
    temp_db, monkeypatch
):
    _seed_note(temp_db)
    old_job = CW._claim_next_job()
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET body = ? WHERE id = 'n1'", ("New body",))
    old_decision = JevDecision(
        choice="solution", confidence=0.9, raw_response={"answer": "old"}
    )
    asyncio.run(CW.process_categorization_job(old_job, lambda *_args: old_decision))

    jobs = DB.read_query(
        "SELECT id, content_hash, status FROM categorization_jobs ORDER BY id"
    )
    assert jobs[0]["status"] == "superseded"
    assert jobs[1]["status"] == "pending"
    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "test-token")
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            ingest_api.retry_categorization(
                old_job["id"], authorization="Bearer test-token"
            )
        )
    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["current_job_id"] == jobs[1]["id"]
    assert "content hash" in exc_info.value.detail["message"]
    assert DB.read_query(
        "SELECT status FROM categorization_jobs WHERE id=?", (old_job["id"],)
    )[0]["status"] == "superseded"

    monkeypatch.setenv("JEV_REMOTE_ENABLED", "1")
    monkeypatch.setenv("JEV_API_KEY", "offline-test-key")
    monkeypatch.setattr(
        CW,
        "categorize",
        lambda *_args, **_kwargs: JevDecision(
            choice="finding", confidence=0.9, raw_response={"answer": "current"}
        ),
    )

    async def stop_after_idle(_delay):
        raise asyncio.CancelledError

    monkeypatch.setattr(CW.asyncio, "sleep", stop_after_idle)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(CW.categorization_loop())
    assert DB.read_query("SELECT category FROM notes WHERE id='n1'")[0][
        "category"
    ] == "finding"
    assert DB.read_query(
        "SELECT status FROM categorization_jobs WHERE id=?", (jobs[1]["id"],)
    )[0]["status"] == "completed"


def test_hash_churn_retry_revives_original_job_and_loop_completes(
    temp_db, monkeypatch
):
    _seed_note(temp_db, body="B1")
    first = CW._claim_next_job()
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET body = 'B2' WHERE id = 'n1'")
    asyncio.run(
        CW.process_categorization_job(
            first,
            lambda *_args: JevDecision(
                choice="solution", confidence=0.9, raw_response={"version": "B1"}
            ),
        )
    )

    second = CW._claim_next_job()

    def fail_b2(*_args):
        raise RuntimeError("synthetic B2 failure")

    asyncio.run(CW.process_categorization_job(second, fail_b2))
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET body = 'B1' WHERE id = 'n1'")

    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "test-token")
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            ingest_api.retry_categorization(
                second["id"], authorization="Bearer test-token"
            )
        )
    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["current_job_id"] == first["id"]
    assert exc_info.value.detail["current_job_status"] == "pending"
    assert DB.read_query(
        "SELECT status FROM categorization_jobs WHERE id = ?", (first["id"],)
    )[0]["status"] == "pending"

    # DEFECT 1 regression: at this "job1 revived, still unsorted" moment,
    # get_note() (single-job ORDER BY updated_at DESC, id DESC) and search's
    # _bulk_categorization (was MAX(id)) must agree on which job is latest.
    # job2 (the failed B2 attempt) has a larger id than job1 (revived), so
    # MAX(id) would pick job2 (status='failed', factor 0.80) while the note
    # read correctly reports job1 (status='pending', factor 0.90).
    note_detail = asyncio.run(notes_api.get_note("n1"))
    assert note_detail["categorization"]["status"] == "pending"
    bulk = search_api._bulk_categorization(["n1"])
    assert bulk["n1"]["status"] == "pending"
    assert search_api._categorization_status_factor(bulk["n1"]["status"]) == 0.90
    assert (
        note_detail["categorization"]["status"] == bulk["n1"]["status"]
    )

    monkeypatch.setenv("JEV_REMOTE_ENABLED", "1")
    monkeypatch.setenv("JEV_API_KEY", "offline-test-key")
    monkeypatch.setattr(
        CW,
        "categorize",
        lambda *_args, **_kwargs: JevDecision(
            choice="finding", confidence=0.9, raw_response={"version": "B1-revived"}
        ),
    )

    async def stop_after_idle(_delay):
        raise asyncio.CancelledError

    monkeypatch.setattr(CW.asyncio, "sleep", stop_after_idle)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(CW.categorization_loop())

    note = DB.read_query("SELECT body, category FROM notes WHERE id = 'n1'")[0]
    assert note == {"body": "B1", "category": "finding"}
    assert DB.read_query(
        "SELECT status FROM categorization_jobs WHERE id = ?", (first["id"],)
    )[0]["status"] == "completed"

    # DEFECT 1 regression, part 2: once job1 completes, both read paths must
    # report the same job and the same confidence -- not job2 (superseded,
    # confidence None from the reconciliation branch).
    note_detail = asyncio.run(notes_api.get_note("n1"))
    bulk = search_api._bulk_categorization(["n1"])
    assert note_detail["categorization"]["status"] == "completed"
    assert bulk["n1"]["status"] == "completed"
    assert note_detail["categorization"]["confidence"] == bulk["n1"]["confidence"]
    assert bulk["n1"]["confidence"] == 0.9


def test_retry_revives_matching_superseded_job_for_unsorted_note(
    temp_db, monkeypatch
):
    _seed_note(temp_db, body="B1")
    first = CW._claim_next_job()
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET body = 'B2' WHERE id = 'n1'")
    asyncio.run(
        CW.process_categorization_job(
            first,
            lambda *_args: JevDecision(
                choice="solution", confidence=0.9, raw_response={"version": "B1"}
            ),
        )
    )
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET body = 'B1' WHERE id = 'n1'")

    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "test-token")
    response = asyncio.run(
        ingest_api.retry_categorization(
            first["id"], authorization="Bearer test-token"
        )
    )
    assert response == {"job_id": first["id"], "status": "pending"}
    assert DB.read_query(
        "SELECT status FROM categorization_jobs WHERE id = ?", (first["id"],)
    )[0]["status"] == "pending"


def test_retry_and_enqueue_do_not_revive_terminal_job_for_curated_note(
    temp_db, monkeypatch
):
    _seed_note(temp_db, body="B1")
    now = "2026-09-19T00:00:00+00:00"
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET category = 'lesson' WHERE id = 'n1'")
        CW.supersede_categorizations_for_note(
            conn, note_id="n1", reason="manual curation", now=now
        )

    job = DB.read_query("SELECT id, status FROM categorization_jobs")[0]
    with DB.transaction() as conn:
        assert CW.enqueue_categorization(
            conn, note_id="n1", title="Resolved bug", body="B1", now=now
        ) is None
    retry = CW.prepare_categorization_retry(job["id"])
    assert retry == {
        "requeued": False,
        "reason": "curated",
        "message": "note category is curated; categorization retry is disabled",
        "note_category": "lesson",
    }
    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "test-token")
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            ingest_api.retry_categorization(
                job["id"], authorization="Bearer test-token"
            )
        )
    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["note_category"] == "lesson"
    assert DB.read_query("SELECT id, status FROM categorization_jobs") == [job]


def test_revive_uses_attempt_zero_and_preserves_prior_admin_history(temp_db):
    _seed_note(temp_db, body="B1")
    claimed = CW._claim_next_job()
    asyncio.run(
        CW.process_categorization_job(
            claimed,
            lambda *_args: JevDecision(
                choice="solution", confidence=0.1, raw_response={"attempt": 1}
            ),
        )
    )
    now = "2026-09-19T00:00:00+00:00"
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET category = 'lesson' WHERE id = 'n1'")
        CW.supersede_categorizations_for_note(
            conn, note_id="n1", reason="manual curation", now=now
        )
        conn.execute("UPDATE notes SET category = 'unsorted' WHERE id = 'n1'")
        assert CW.enqueue_categorization(
            conn, note_id="n1", title="Resolved bug", body="B1", now=now
        ) is None

    assert CW.prepare_categorization_retry(claimed["id"])["requeued"] is True
    job = DB.read_query("SELECT id, status FROM categorization_jobs")[0]
    assert job["status"] == "pending"
    attempts = DB.read_query(
        """SELECT attempt_no, status, provider, raw_response
             FROM categorization_attempts
            WHERE job_id = ? ORDER BY attempt_no""",
        (job["id"],),
    )
    assert [(row["attempt_no"], row["status"]) for row in attempts] == [
        (-2, "completed"),
        (-1, "superseded"),
        (0, "completed"),
        (1, "kept_legacy"),
    ]
    assert attempts[0]["provider"] == "admin"
    assert attempts[1]["provider"] == "curation"
    assert json.loads(attempts[1]["raw_response"])["supersession_reason"] == (
        "manual curation"
    )
    assert json.loads(attempts[2]["raw_response"])["revive_reason"] == (
        "retry requested for current note content version"
    )


def test_stale_retry_leaves_existing_current_processing_job_unchanged(temp_db):
    _seed_note(temp_db, body="B1")
    first = CW._claim_next_job()
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET body = 'B2' WHERE id = 'n1'")
    asyncio.run(
        CW.process_categorization_job(
            first,
            lambda *_args: JevDecision(
                choice="solution", confidence=0.9, raw_response={"version": "B1"}
            ),
        )
    )
    current = CW._claim_next_job()

    retry = CW.prepare_categorization_retry(first["id"])

    assert retry["reason"] == "content_hash_mismatch"
    assert retry["current_job_id"] == current["id"]
    assert retry["current_job_status"] == "processing"
    assert DB.read_query(
        "SELECT status FROM categorization_jobs WHERE id = ?", (current["id"],)
    )[0]["status"] == "processing"


def test_revive_preserves_attempt_history_and_never_duplicates_rows(temp_db):
    _seed_note(temp_db, body="B1")
    job = CW._claim_next_job()

    def fail(*_args):
        raise RuntimeError("provider evidence to preserve")

    asyncio.run(CW.process_categorization_job(job, fail))
    with DB.transaction() as conn:
        conn.execute(
            """UPDATE categorization_jobs
                  SET primary_tag = 'kind:solution', category = 'solution',
                      secondary_tags = '["extra"]', confidence = 0.9
                WHERE id = ?""",
            (job["id"],),
        )
        first_result = CW.enqueue_categorization(
            conn, note_id="n1", title="Resolved bug", body="B1", now="later"
        )
        second_result = CW.enqueue_categorization(
            conn, note_id="n1", title="Resolved bug", body="B1", now="later-still"
        )

    assert first_result == job["id"]
    assert second_result is None
    rows = DB.read_query(
        """SELECT id, status, primary_tag, category, secondary_tags,
                  confidence, provider, raw_response, error, attempt_count,
                  processing_started_at, completed_at
             FROM categorization_jobs"""
    )
    assert len(rows) == 1
    revived = rows[0]
    assert revived["status"] == "pending"
    assert revived["attempt_count"] == 1
    for field in (
        "primary_tag",
        "category",
        "confidence",
        "provider",
        "raw_response",
        "error",
        "processing_started_at",
        "completed_at",
    ):
        assert revived[field] is None
    assert revived["secondary_tags"] == "[]"

    attempts = DB.read_query(
        """SELECT attempt_no, status, provider, raw_response, error
             FROM categorization_attempts
            WHERE job_id = ? ORDER BY attempt_no""",
        (job["id"],),
    )
    assert [(row["attempt_no"], row["status"]) for row in attempts] == [
        (0, "completed"),
        (1, "failed"),
    ]
    assert json.loads(attempts[0]["raw_response"])["revive_reason"] == (
        "enqueue requested for current note content"
    )
    assert "provider evidence to preserve" in attempts[1]["error"]


def test_ensure_pending_job_is_idempotent_across_concurrent_writers(temp_db):
    _seed_note(temp_db, body="B1")
    with DB.transaction() as conn:
        conn.execute("DELETE FROM categorization_attempts")
        conn.execute("DELETE FROM categorization_jobs")

    barrier = threading.Barrier(2)
    content_hash = CW.note_content_hash("Resolved bug", "B1")

    def ensure_once():
        conn = sqlite3.connect(temp_db, timeout=5)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        try:
            barrier.wait()
            result = CW.ensure_pending_job(
                conn, "n1", content_hash, reason="concurrent enqueue"
            )
            conn.commit()
            return result["action"]
        finally:
            conn.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        actions = list(executor.map(lambda _index: ensure_once(), range(2)))

    assert sorted(actions) == ["inserted", "unchanged"]
    assert DB.read_query(
        "SELECT note_id, content_hash, status FROM categorization_jobs"
    ) == [
        {"note_id": "n1", "content_hash": content_hash, "status": "pending"}
    ]


def test_disabled_categorization_loop_idles_without_claim(monkeypatch):
    monkeypatch.delenv("JEV_REMOTE_ENABLED", raising=False)
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    monkeypatch.setattr(
        CW, "_claim_next_job", lambda: pytest.fail("disabled loop must not claim")
    )
    slept = []

    async def stop_after_one(delay):
        slept.append(delay)
        raise asyncio.CancelledError

    monkeypatch.setattr(CW.asyncio, "sleep", stop_after_one)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(CW.categorization_loop())
    assert len(slept) == 1


def test_pending_note_survives_search_and_category_filter(monkeypatch):
    # Both lexical hits clear the strict threshold. This test exercises the
    # categorization queue, distinct from the human review queue.
    monkeypatch.setenv("SEARCH_MIN_BM25_SCORE", "1")
    monkeypatch.setattr(search_api, "_sanitize_fts_query", lambda query: "vault")
    monkeypatch.setattr(
        search_api,
        "read_query",
        lambda _sql, _params=(): [
            {"note_id": "pending-note", "score": -1.5},
            {"note_id": "other-note", "score": -1.2},
        ],
    )
    monkeypatch.setattr(search_api, "embed", lambda _query: [0.0] * 384)
    monkeypatch.setattr(search_api, "_vec_knn", lambda *_args: [])
    monkeypatch.setattr(search_api, "get_connection", lambda: object())
    monkeypatch.setattr(
        search_api, "_bulk_strengths", lambda ids: {nid: 4.0 for nid in ids}
    )
    monkeypatch.setattr(
        search_api, "_bulk_synaptic_scores", lambda ids: {nid: 0.0 for nid in ids}
    )
    monkeypatch.setattr(
        search_api,
        "_bulk_created_at",
        lambda ids: {nid: "2026-09-18T00:00:00+00:00" for nid in ids},
    )
    monkeypatch.setattr(
        search_api,
        "_bulk_note_meta",
        lambda ids: {
            "pending-note": {
                "id": "pending-note",
                "title": "Fresh evidence",
                "category": "unsorted",
                "body": "raw evidence",
            },
            "other-note": {
                "id": "other-note",
                "title": "Old noise",
                "category": "problem",
                "body": "noise",
            },
        },
    )
    monkeypatch.setattr(
        search_api,
        "_bulk_categorization",
        lambda ids: {
            "pending-note": {"status": "pending", "confidence": None, "note_category": "unsorted"},
            "other-note": {"status": "completed", "confidence": 0.9},
        },
    )

    results = asyncio.run(search_api.search(SearchRequest(query="vault", limit=2)))
    assert {r.note_id for r in results} == {"pending-note", "other-note"}
    pending = next(r for r in results if r.note_id == "pending-note")
    assert pending.categorization_status == "pending"
    filtered = asyncio.run(
        search_api.search(SearchRequest(query="vault", category="unsorted", limit=2))
    )
    assert [r.note_id for r in filtered] == ["pending-note"]


def test_search_models_clamp_jev_timeout():
    with pytest.raises(ValidationError):
        SearchRequest(query="x", jev_timeout_ms=99)
    with pytest.raises(ValidationError):
        SearchRequest(query="x", jev_timeout_ms=1501)


def _stub_search_endpoint(monkeypatch):
    # Both notes must reach reranking even with the strict lexical floor.
    monkeypatch.setenv("SEARCH_MIN_BM25_SCORE", "1")
    monkeypatch.setattr(search_api, "_sanitize_fts_query", lambda _query: "vault")
    monkeypatch.setattr(
        search_api,
        "read_query",
        lambda _sql, _params=(): [
            {"note_id": "first", "score": -1.5},
            {"note_id": "second", "score": -1.2},
        ],
    )
    monkeypatch.setattr(search_api, "embed", lambda _query: [0.0] * 384)
    monkeypatch.setattr(search_api, "_vec_knn", lambda *_args: [])
    monkeypatch.setattr(search_api, "get_connection", lambda: object())
    monkeypatch.setattr(
        search_api, "_bulk_strengths", lambda ids: {nid: 4.0 for nid in ids}
    )
    monkeypatch.setattr(
        search_api, "_bulk_synaptic_scores", lambda ids: {nid: 0.0 for nid in ids}
    )
    monkeypatch.setattr(
        search_api,
        "_bulk_created_at",
        lambda ids: {nid: "2026-09-18T00:00:00+00:00" for nid in ids},
    )
    monkeypatch.setattr(
        search_api,
        "_bulk_note_meta",
        lambda ids: {
            nid: {
                "id": nid,
                "title": nid.title(),
                "category": "solution",
                "body": f"{nid} body",
            }
            for nid in ids
        },
    )
    monkeypatch.setattr(
        search_api,
        "_bulk_categorization",
        lambda ids: {
            nid: {"status": "completed", "confidence": 0.9} for nid in ids
        },
    )
    app = FastAPI()
    app.include_router(search_api.router)
    return TestClient(app)


@pytest.mark.parametrize(
    ("rerank_enabled", "api_key"),
    [(None, "test-key"), ("true", None)],
    ids=["default-off", "missing-api-key"],
)
def test_search_jev_rerank_ignores_disabled_or_unconfigured_provider(
    monkeypatch, rerank_enabled, api_key
):
    # The categorization flag must not enable this separate paid-call surface.
    monkeypatch.setenv("JEV_REMOTE_ENABLED", "true")
    if rerank_enabled is None:
        monkeypatch.delenv("JEV_RERANK_ENABLED", raising=False)
    else:
        monkeypatch.setenv("JEV_RERANK_ENABLED", rerank_enabled)
    if api_key is None:
        monkeypatch.delenv("JEV_API_KEY", raising=False)
    else:
        monkeypatch.setenv("JEV_API_KEY", api_key)
    monkeypatch.setenv("VAULT_API_TOKEN", "search-token")
    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "internal-token")
    monkeypatch.setattr(
        search_api,
        "score_relevance",
        lambda *_args, **_kwargs: pytest.fail("provider must not be called"),
    )

    with _stub_search_endpoint(monkeypatch) as client:
        response = client.post(
            "/search/",
            headers={"Authorization": "Bearer search-token"},
            json={"query": "vault", "limit": 2, "jev_rerank": True},
        )

    assert response.status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong-token"},
        {"Authorization": "Bearer internal-token"},
    ],
    ids=["missing-bearer", "invalid-bearer", "ingest-token-is-not-edge-token"],
)
def test_search_jev_rerank_ignores_missing_or_invalid_bearer(monkeypatch, headers):
    monkeypatch.setenv("JEV_REMOTE_ENABLED", "true")
    monkeypatch.setenv("JEV_RERANK_ENABLED", "true")
    monkeypatch.setenv("JEV_API_KEY", "test-key")
    monkeypatch.setenv("VAULT_API_TOKEN", "search-token")
    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "internal-token")
    monkeypatch.setattr(
        search_api,
        "score_relevance",
        lambda *_args, **_kwargs: pytest.fail("provider must not be called"),
    )

    with _stub_search_endpoint(monkeypatch) as client:
        response = client.post(
            "/search/",
            headers=headers,
            json={"query": "vault", "limit": 2, "jev_rerank": True},
        )

    assert response.status_code == 200


def test_search_jev_rerank_allows_enabled_authenticated_request(monkeypatch):
    monkeypatch.setenv("JEV_RERANK_ENABLED", "true")
    monkeypatch.setenv("JEV_API_KEY", "test-key")
    monkeypatch.setenv("VAULT_API_TOKEN", "search-token")
    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "internal-token")
    calls = []

    def score(query, title, body, **kwargs):
        calls.append((query, title, body, kwargs))
        return type("Score", (), {"score": 0.5})()

    monkeypatch.setattr(search_api, "score_relevance", score)
    with _stub_search_endpoint(monkeypatch) as client:
        response = client.post(
            "/search/",
            headers={"Authorization": "Bearer search-token"},
            json={"query": "vault", "limit": 2, "jev_rerank": True},
        )

    assert response.status_code == 200
    assert len(calls) == 2


def test_search_jev_rerank_rate_limit_is_shared_across_requests(monkeypatch):
    monkeypatch.setenv("JEV_RERANK_ENABLED", "true")
    monkeypatch.setenv("JEV_API_KEY", "test-key")
    monkeypatch.setenv("VAULT_API_TOKEN", "search-token")
    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "internal-token")
    monotonic = iter([1.0, 1.0, 1.0, 1.0])
    monkeypatch.setattr(
        search_api,
        "_JEV_RERANK_RATE_LIMIT",
        search_api._JevRerankRateLimiter(
            max_calls=2, window_seconds=60.0, clock=lambda: next(monotonic)
        ),
    )
    calls = []

    def score(*_args, **_kwargs):
        calls.append(True)
        return type("Score", (), {"score": 0.5})()

    monkeypatch.setattr(search_api, "score_relevance", score)
    with _stub_search_endpoint(monkeypatch) as client:
        responses = [
            client.post(
                "/search/",
                headers={"Authorization": "Bearer search-token"},
                json={"query": "vault", "limit": 2, "jev_rerank": True},
            )
            for _ in range(2)
        ]

    assert [response.status_code for response in responses] == [200, 200]
    assert len(calls) == 2
    assert [item["note_id"] for item in responses[1].json()] == [
        item["note_id"] for item in responses[0].json()
    ]


def test_jev_rerank_rate_limiter_is_safe_across_threads():
    limiter = search_api._JevRerankRateLimiter(
        max_calls=3, window_seconds=60.0, clock=lambda: 1.0
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        granted = list(executor.map(lambda _index: limiter.try_acquire(), range(32)))

    assert sum(granted) == 3


def test_optional_jev_rerank_keeps_unscored_candidate_in_baseline_position(
    monkeypatch,
):
    monkeypatch.setenv("JEV_RERANK_ENABLED", "true")
    monkeypatch.setenv("JEV_API_KEY", "test-key")
    monkeypatch.setattr(
        search_api,
        "_JEV_RERANK_RATE_LIMIT",
        search_api._JevRerankRateLimiter(
            max_calls=2, window_seconds=60.0, clock=lambda: 1.0
        ),
    )

    def score(_query, title, _body, **_kwargs):
        return type("Score", (), {"score": 1.0 if title == "second" else 0.0})()

    monkeypatch.setattr(search_api, "score_relevance", score)
    baseline = ["first", "second", "unscored"]
    ranked = asyncio.run(
        search_api._optional_jev_rerank(
            "query",
            baseline,
            {nid: {"title": nid, "body": nid} for nid in baseline},
            {"first": 0.5, "second": 0.5, "unscored": 0.1},
            0.5,
        )
    )

    assert ranked == ["second", "first", "unscored"]


def test_optional_jev_rerank_is_bounded_and_preserves_note_content(monkeypatch):
    monkeypatch.setenv("JEV_RERANK_ENABLED", "true")
    monkeypatch.setenv("JEV_API_KEY", "test-key")
    calls = []

    def score(query, title, body, **kwargs):
        calls.append((query, title, body, kwargs))
        return type("Score", (), {"score": 0.99 if title == "Fresh" else 0.01})()

    monkeypatch.setattr(search_api, "score_relevance", score)
    baseline = [f"n{i}" for i in range(10)]
    meta = {
        nid: {
            "title": "Fresh" if nid == "n1" else "Old" + "x" * 400,
            "body": "raw" + "x" * 5000,
        }
        for nid in baseline
    }
    original = meta["n1"]["body"]
    ranked = asyncio.run(
        search_api._optional_jev_rerank(
            "query", baseline, meta, {nid: 1.0 - i / 20 for i, nid in enumerate(baseline)}, 0.5
        )
    )
    assert ranked[0] == "n1"
    assert len(calls) == 8
    assert all(len(title) <= 300 and len(body) <= 4000 for _, title, body, _ in calls)
    assert meta["n1"]["body"] == original
    assert [nid for nid in ranked if nid in baseline[8:]] == baseline[8:]
    assert ranked.index("n9") < ranked.index("n7")


def test_optional_jev_rerank_failure_keeps_baseline_and_redacts_key(
    monkeypatch, caplog
):
    monkeypatch.setenv("JEV_RERANK_ENABLED", "true")
    api_key = "sentinel-rerank-api-key"
    monkeypatch.setenv("JEV_API_KEY", api_key)
    monkeypatch.setattr(
        search_api,
        "score_relevance",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError(f"provider echoed {api_key}")
        ),
    )
    baseline = ["first", "second"]
    meta = {nid: {"title": nid, "body": nid} for nid in baseline}
    with caplog.at_level(logging.WARNING, logger="search"):
        ranked = asyncio.run(
            search_api._optional_jev_rerank(
                "query", baseline, meta, {"first": 0.9, "second": 0.1}, 0.5
            )
        )

    assert ranked == baseline
    assert api_key not in caplog.text
    assert "[REDACTED]" in caplog.text


def test_optional_jev_rerank_disabled_makes_no_call(monkeypatch):
    monkeypatch.delenv("JEV_RERANK_ENABLED", raising=False)
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    monkeypatch.setattr(
        search_api,
        "score_relevance",
        lambda *_args, **_kwargs: pytest.fail("provider must not be called"),
    )
    baseline = ["first"]
    ranked = asyncio.run(
        search_api._optional_jev_rerank(
            "query",
            baseline,
            {"first": {"title": "first", "body": "private"}},
            {"first": 0.9},
            0.5,
        )
    )
    assert ranked == baseline


def test_same_title_different_content_is_not_dropped(temp_db, monkeypatch):
    monkeypatch.setattr(
        "brain.utils.embeddings.build_embed_text", lambda title, body: title + body
    )
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _text: [0.0] * 384)
    monkeypatch.setattr("brain.utils.anchor.resolve_fallback_anchor", lambda *_: None)
    monkeypatch.setattr("brain.utils.anchor.anchor_category_hub", lambda *_: False)
    first = IW._create_note("Same title", "first body", category="unsorted")
    second = IW._create_note("Same title", "second body", category="unsorted")
    assert first == "same_title"
    assert second and second != first
    assert len(DB.read_query("SELECT id FROM notes")) == 2


def test_hash_suffixed_duplicate_replay_revives_failed_categorization(
    temp_db, monkeypatch
):
    monkeypatch.setattr(
        "brain.utils.embeddings.build_embed_text", lambda title, body: title + body
    )
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _text: [0.0] * 384)
    monkeypatch.setattr("brain.utils.anchor.resolve_fallback_anchor", lambda *_: None)
    monkeypatch.setattr("brain.utils.anchor.anchor_category_hub", lambda *_: False)

    IW._create_note(
        "Same title", "first body", category="lesson", enqueue_categorization=True
    )
    duplicate_id = IW._create_note(
        "Same title", "second body", category="lesson", enqueue_categorization=True
    )
    duplicate_job = DB.read_query(
        "SELECT id FROM categorization_jobs WHERE note_id = ?", (duplicate_id,)
    )[0]
    with DB.transaction() as conn:
        conn.execute(
            "UPDATE categorization_jobs SET status = 'failed' WHERE id = ?",
            (duplicate_job["id"],),
        )

    replayed = IW._create_note(
        "Same title", "second body", category="lesson", enqueue_categorization=True
    )

    assert replayed is None
    assert DB.read_query(
        "SELECT status FROM categorization_jobs WHERE id = ?", (duplicate_job["id"],)
    ) == [{"status": "pending"}]


@pytest.mark.parametrize("enqueue_categorization", [False, True])
@pytest.mark.parametrize("hash_suffixed", [False, True])
def test_exact_duplicate_replay_skips_embedding_before_base_or_hash_lookup(
    temp_db, monkeypatch, enqueue_categorization, hash_suffixed
):
    monkeypatch.setattr(
        "brain.utils.embeddings.build_embed_text", lambda title, body: title + body
    )
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _text: [0.0] * 384)
    monkeypatch.setattr("brain.utils.anchor.resolve_fallback_anchor", lambda *_: None)
    monkeypatch.setattr("brain.utils.anchor.anchor_category_hub", lambda *_: False)

    IW._create_note(
        "Replay title",
        "first body",
        category="lesson",
        enqueue_categorization=enqueue_categorization,
    )
    replay_body = "first body"
    replay_id = "replay_title"
    if hash_suffixed:
        replay_body = "second body"
        replay_id = IW._create_note(
            "Replay title",
            replay_body,
            category="lesson",
            enqueue_categorization=enqueue_categorization,
        )

    if enqueue_categorization:
        with DB.transaction() as conn:
            conn.execute(
                "UPDATE categorization_jobs SET status = 'failed', attempt_count = 1 "
                "WHERE note_id = ?",
                (replay_id,),
            )

    monkeypatch.setattr(
        "brain.utils.embeddings.embed",
        lambda _text: (_ for _ in ()).throw(RuntimeError("embedding unavailable")),
    )
    assert IW._create_note(
        "Replay title",
        replay_body,
        category="lesson",
        enqueue_categorization=enqueue_categorization,
    ) is None

    if enqueue_categorization:
        assert DB.read_query(
            "SELECT status FROM categorization_jobs WHERE note_id = ?",
            (replay_id,),
        ) == [{"status": "pending"}]


@pytest.mark.parametrize(
    ("attempt_count", "expected_status"), [(1, "pending"), (2, "failed")]
)
def test_automatic_hash_replay_revives_only_jobs_below_attempt_cap(
    temp_db, monkeypatch, attempt_count, expected_status
):
    monkeypatch.setattr(CW, "_MAX_ATTEMPTS", 2)
    monkeypatch.setattr(
        "brain.utils.embeddings.build_embed_text", lambda title, body: title + body
    )
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _text: [0.0] * 384)
    monkeypatch.setattr("brain.utils.anchor.resolve_fallback_anchor", lambda *_: None)
    monkeypatch.setattr("brain.utils.anchor.anchor_category_hub", lambda *_: False)

    IW._create_note(
        "Capped replay", "first body", category="lesson",
        enqueue_categorization=True,
    )
    duplicate_id = IW._create_note(
        "Capped replay", "second body", category="lesson",
        enqueue_categorization=True,
    )
    with DB.transaction() as conn:
        conn.execute(
            "UPDATE categorization_jobs SET status = 'failed', attempt_count = ? "
            "WHERE note_id = ?",
            (attempt_count, duplicate_id),
        )

    assert IW._create_note(
        "Capped replay", "second body", category="lesson",
        enqueue_categorization=True,
    ) is None
    assert DB.read_query(
        "SELECT status, attempt_count FROM categorization_jobs WHERE note_id = ?",
        (duplicate_id,),
    ) == [{"status": expected_status, "attempt_count": attempt_count}]


def test_note_and_job_enqueue_are_one_transaction(temp_db, monkeypatch):
    monkeypatch.setattr(
        "brain.utils.embeddings.build_embed_text", lambda title, body: title + body
    )
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _text: [0.0] * 384)
    monkeypatch.setattr("brain.utils.anchor.resolve_fallback_anchor", lambda *_: None)
    monkeypatch.setattr("brain.utils.anchor.anchor_category_hub", lambda *_: False)
    monkeypatch.setattr(
        CW,
        "enqueue_categorization",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("queue failed")),
    )
    with pytest.raises(RuntimeError, match="queue failed"):
        IW._create_note(
            "Atomic note",
            "body",
            category="lesson",
            enqueue_categorization=True,
        )
    assert DB.read_query("SELECT id FROM notes") == []


def test_search_and_note_read_tolerate_missing_categorization_tables(
    temp_db, monkeypatch
):
    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "test-token")
    _seed_note(temp_db)
    with DB.transaction() as conn:
        conn.execute("DROP TABLE categorization_attempts")
        conn.execute("DROP TABLE categorization_jobs")
    real_read_query = DB.read_query

    def read_query(sql, params=()):
        if "FROM chunks WHERE chunks MATCH" in sql:
            return [{"note_id": "n1", "score": -1.0}]
        return real_read_query(sql, params)

    monkeypatch.setattr(search_api, "read_query", read_query)
    monkeypatch.setattr(search_api, "embed", lambda _query: [0.0] * 384)
    monkeypatch.setattr(search_api, "_vec_knn", lambda *_args: [])
    results = asyncio.run(search_api.search(SearchRequest(query="fixed", limit=1)))
    assert [r.note_id for r in results] == ["n1"]
    assert results[0].categorization_status == "completed"
    note = asyncio.run(notes_api.get_note("n1"))
    assert note["categorization"]["status"] == "completed"
    assert asyncio.run(
        ingest_api.categorization_status(authorization="Bearer test-token")
    ) == {
        "pending": 0,
        "processing": 0,
        "completed": 0,
        "failed": 0,
        "superseded": 0,
        "kept_legacy": 0,
        "outcomes": {"overridden": 0, "confirmed-same": 0,
                     "kept-legacy-low-confidence": 0, "kept-legacy-unsorted": 0, "failed": 0},
    }


def test_init_schema_adds_categorization_tables_to_fresh_and_legacy_db(
    tmp_path, monkeypatch
):
    from brain import migrate

    # Model a populated vault before the categorization tables were added.
    # Source archives and forks need no particular remote or commit history.
    paths = [tmp_path / "fresh.db", tmp_path / "legacy.db"]
    legacy = sqlite3.connect(paths[1])
    legacy.executescript(Path(migrate.__file__).with_name("schema.sql").read_text(encoding="utf-8"))
    legacy.executescript("""
        DROP TABLE categorization_attempts;
        DROP TABLE categorization_jobs;
        DROP TABLE categorization_provider_state;
        INSERT INTO notes(id,title,body,created_at,updated_at) VALUES ('kept','Existing','Body','t','t');
    """)
    legacy.close()

    for path in paths:
        monkeypatch.setattr(migrate, "DB_PATH", path)
        migrate.init_schema()
        conn = sqlite3.connect(path)
        objects = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','index')"
            )
        }
        job_ddl = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' "
            "AND name='categorization_jobs'"
        ).fetchone()[0]
        attempt_ddl = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' "
            "AND name='categorization_attempts'"
        ).fetchone()[0]
        if path == paths[1]:
            assert conn.execute("SELECT title FROM notes WHERE id='kept'").fetchone() == ("Existing",)
        conn.close()
        assert {
            "categorization_jobs",
            "categorization_attempts",
            "idx_categorization_status",
            "idx_categorization_note",
            "idx_categorization_attempt_job",
        } <= objects
        assert "superseded" in job_ddl
        assert "superseded" in attempt_ddl


def test_host_runner_returns_nonzero_when_either_loop_exits(monkeypatch):
    from scripts import run_ingest_worker as runner

    cancelled = []

    async def exits_immediately():
        return None

    async def runs_until_cancelled():
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(True)

    monkeypatch.setattr(IW, "ingest_loop", exits_immediately)
    monkeypatch.setattr(CW, "categorization_loop", runs_until_cancelled)
    assert asyncio.run(runner.main()) == 1
    assert cancelled == [True]


def test_active_pause_still_reclaims_stale_lease(temp_db):
    _seed_note(temp_db)
    job = CW._claim_next_job()
    with DB.transaction() as conn:
        conn.execute(
            "UPDATE categorization_jobs SET processing_started_at = ? WHERE id = ?",
            ("2000-01-01T00:00:00+00:00", job["id"]),
        )
        conn.execute(
            "INSERT INTO categorization_provider_state VALUES ('jev', ?, ?)",
            ("2999-01-01T00:00:00+00:00", "2026-09-18T00:00:00+00:00"),
        )
    assert CW._claim_next_job() is None
    row = DB.read_query("SELECT status, processing_started_at FROM categorization_jobs")[0]
    assert row == {"status": "pending", "processing_started_at": None}
    attempt = DB.read_query("SELECT status, finished_at FROM categorization_attempts")[0]
    assert attempt["status"] == "failed"
    assert attempt["finished_at"] is not None


def test_reclassify_reads_category_after_concurrent_apply(temp_db, monkeypatch):
    _seed_note(temp_db)
    with DB.transaction() as conn:
        conn.execute("INSERT INTO notes (id, title) VALUES ('hub_behaviour', 'Behaviour')")
    job = CW._claim_next_job()
    original_transaction = ingest_api.transaction

    @contextmanager
    def apply_before_write(**kwargs):
        # The apply lands after the old out-of-transaction read, but before
        # reclassify acquires its writer lock and reads the current category.
        CW._apply_decision(job, JevDecision(choice="lesson", confidence=0.99, raw_response={}))
        assert DB.read_query("SELECT target_id FROM links WHERE source_id = 'n1'")
        with original_transaction(**kwargs) as conn:
            yield conn

    monkeypatch.setattr(ingest_api, "transaction", apply_before_write)
    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "test-token")
    result = asyncio.run(ingest_api.ingest_reclassify(
        ingest_api.ReclassifyRequest(note_id="n1", primary_tag="kind:solution"),
        authorization="Bearer test-token",
    ))
    assert DB.read_query("SELECT category FROM notes WHERE id = 'n1'")[0]["category"] == "solution"
    assert DB.read_query("SELECT target_id FROM links WHERE source_id = 'n1'") == []
    assert result["previous_category"] == "lesson"


def test_duplicate_title_variant_uses_stored_content_hash(temp_db, monkeypatch):
    _seed_note(temp_db, note_id="resolved_bug")
    with DB.transaction() as conn:
        conn.execute("DELETE FROM categorization_jobs")
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _text: pytest.fail("duplicate embedded"))
    assert IW._create_note(
        "RESOLVED BUG!", "The root cause was fixed.", enqueue_categorization=True,
    ) is None
    jobs = DB.read_query("SELECT content_hash FROM categorization_jobs")
    assert jobs == [{"content_hash": CW.note_content_hash("Resolved bug", "The root cause was fixed.")}]
    job = CW._claim_next_job()
    CW._apply_decision(job, JevDecision(choice="solution", confidence=0.99, raw_response={}))
    assert DB.read_query("SELECT status FROM categorization_jobs") == [{"status": "completed"}]
    assert CW._claim_next_job() is None


def test_curated_note_cannot_enqueue_new_hash(temp_db):
    _seed_note(temp_db)
    with DB.transaction() as conn:
        conn.execute("DELETE FROM categorization_jobs")
        conn.execute("UPDATE notes SET category = 'lesson' WHERE id = 'n1'")
        assert CW.enqueue_categorization(
            conn, note_id="n1", title="Resolved bug", body="The root cause was fixed.",
            now="2026-09-18T00:00:00+00:00",
        ) is None
    assert DB.read_query("SELECT id FROM categorization_jobs") == []


def test_curated_note_with_pending_job_is_not_claimed(temp_db):
    _seed_note(temp_db)
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET category = 'lesson' WHERE id = 'n1'")
    assert CW._claim_next_job() is None
    assert DB.read_query("SELECT status FROM categorization_jobs")[0]["status"] == "superseded"
    assert DB.read_query("SELECT attempt_no, status FROM categorization_attempts") == [
        {"attempt_no": -1, "status": "superseded"},
    ]
    assert DB.read_query("SELECT category FROM notes")[0]["category"] == "lesson"


def test_reranked_search_scores_match_blended_order(monkeypatch):
    monkeypatch.setenv("JEV_RERANK_ENABLED", "true")
    monkeypatch.setenv("JEV_API_KEY", "test-key")
    monkeypatch.setenv("VAULT_API_TOKEN", "test-token")
    monkeypatch.setattr(search_api, "_JEV_RERANK_RATE_LIMIT", search_api._JevRerankRateLimiter(
        max_calls=8, window_seconds=60, clock=lambda: 1.0,
    ))
    monkeypatch.setattr(search_api, "score_relevance", lambda _q, title, _b, **_kw:
                        type("Score", (), {"score": 1.0 if title == "Second" else 0.0})())
    with _stub_search_endpoint(monkeypatch) as client:
        baseline = client.post("/search/", json={"query": "vault", "limit": 2}).json()
        ranked = client.post("/search/", json={"query": "vault", "limit": 2, "jev_rerank": True},
                             headers={"Authorization": "Bearer test-token"}).json()
    assert [r["note_id"] for r in ranked] == ["second", "first"]
    assert [r["score"] for r in ranked] == sorted((r["score"] for r in ranked), reverse=True)
    assert min(r["score"] for r in ranked) == pytest.approx(min(r["score"] for r in baseline))
    assert max(r["score"] for r in ranked) == pytest.approx(max(r["score"] for r in baseline))


@pytest.mark.parametrize("same_body", [True, False])
@pytest.mark.parametrize("enqueue", [False, True])
def test_create_note_serializes_post_embedding_dedup(temp_db, monkeypatch, same_body, enqueue):
    body = "The captured content must survive the competing writer."
    competing_body = body if same_body else "Different content from the competing writer."
    conn = DB.get_connection()
    embedded = False
    competed = False
    blocked = False

    def competing_insert(note_id="race"):
        with sqlite3.connect(temp_db, timeout=0) as other:
            other.execute(
                "INSERT INTO notes (id, title, body, category) VALUES (?, 'Race', ?, 'unsorted')",
                (note_id, competing_body),
            )

    class Cursor:
        def __init__(self, cursor):
            self.cursor = cursor

        def fetchone(self):
            nonlocal competed, blocked
            row = self.cursor.fetchone()
            # Close the SELECT before the other connection writes. Without
            # BEGIN IMMEDIATE, this is precisely the check/insert race.
            self.cursor.close()
            competed = True
            try:
                competing_insert()
            except sqlite3.OperationalError as exc:
                assert "locked" in str(exc)
                blocked = True
            return row

    class Connection:
        def execute(self, sql, params=()):
            cursor = conn.execute(sql, params)
            if embedded and not competed and sql.startswith("SELECT") and "FROM notes WHERE id" in sql:
                return Cursor(cursor)
            return cursor

        def __getattr__(self, name):
            return getattr(conn, name)

    def embed(_text):
        nonlocal embedded
        assert not conn.in_transaction, "embedding must run outside the writer lock"
        embedded = True
        return [0.0] * 384

    monkeypatch.setattr(DB, "get_connection", lambda: Connection())
    monkeypatch.setattr("brain.utils.embeddings.embed", embed)
    monkeypatch.setattr("brain.utils.anchor.resolve_fallback_anchor", lambda *_args: None)
    IW._create_note("Race", body, category="unsorted", enqueue_categorization=enqueue)
    assert competed
    if blocked and not same_body:
        # The competing writer retries after commit using the collision id.
        competing_insert("race_" + CW.note_content_hash("Race", competing_body)[:10])
    rows = DB.read_query("SELECT body FROM notes")
    assert {r["body"] for r in rows} == {body, competing_body}
    assert len(rows) == (1 if same_body else 2)
    assert len(DB.read_query("SELECT note_id FROM chunks")) == (0 if same_body and not blocked else 1)


@pytest.mark.parametrize("hash_suffix", [False, True])
def test_embedding_failure_rechecks_concurrent_duplicate(temp_db, monkeypatch, hash_suffix):
    title, body = "Race", "The duplicate inserted while embedding was unavailable."
    if hash_suffix:
        _seed_note(temp_db, note_id="race", title=title, body="Different base content")
    note_id = "race_" + CW.note_content_hash(title, body)[:10] if hash_suffix else "race"

    def embed(_text):
        assert not DB.get_connection().in_transaction
        with sqlite3.connect(temp_db) as other:
            other.execute(
                "INSERT INTO notes (id, title, body, category) VALUES (?, ?, ?, 'unsorted')",
                (note_id, title, body),
            )
        raise RuntimeError("embedding unavailable")

    monkeypatch.setattr("brain.utils.embeddings.embed", embed)
    assert IW._create_note(title, body, category="unsorted", enqueue_categorization=True) is None
    assert DB.read_query("SELECT body FROM notes WHERE id = ?", (note_id,)) == [{"body": body}]
    assert DB.read_query("SELECT content_hash FROM categorization_jobs WHERE note_id = ?", (note_id,)) == [
        {"content_hash": CW.note_content_hash(title, body)},
    ]


@pytest.mark.parametrize("paused", [False, True])
@pytest.mark.parametrize("stale", [False, True])
@pytest.mark.parametrize("deleted", [False, True])
def test_claim_supersedes_out_of_band_category(temp_db, paused, stale, deleted):
    _seed_note(temp_db)
    if stale:
        CW._claim_next_job()
    with DB.transaction() as conn:
        if deleted:
            conn.execute("DELETE FROM notes WHERE id = 'n1'")
        else:
            conn.execute("UPDATE notes SET category = 'lesson' WHERE id = 'n1'")
        if stale:
            conn.execute("UPDATE categorization_jobs SET processing_started_at = '2000-01-01'")
        if paused:
            conn.execute(
                "INSERT INTO categorization_provider_state VALUES ('jev', '2999-01-01', '2026-01-01')"
            )
    assert CW._claim_next_job() is None
    job = DB.read_query("SELECT * FROM categorization_jobs")[0]
    assert job["status"] == "superseded"
    assert job["completed_at"] is not None
    assert job["error"]
    assert json.loads(job["raw_response"])
    events = DB.read_query("SELECT * FROM categorization_attempts WHERE attempt_no < 0")
    assert len(events) == 1 and events[0]["status"] == "superseded"
    assert CW._claim_next_job() is None
    assert len(DB.read_query("SELECT * FROM categorization_attempts WHERE attempt_no < 0")) == 1


@pytest.mark.parametrize("script", ["backfill", "seed"])
@pytest.mark.parametrize("queue_tables", [True, False])
def test_category_scripts_supersede_jobs(temp_db, monkeypatch, script, queue_tables):
    from scripts import backfill_domain_tags, seed_hubs

    _seed_note(temp_db)
    conn = DB.get_connection()
    if not queue_tables:
        conn.executescript("DROP TABLE categorization_attempts; DROP TABLE categorization_jobs;")
    if script == "backfill":
        backfill_domain_tags.apply_update(
            note_id="n1", new_tags=["kind:lesson"], new_category="lesson",
            new_strength=4.0, hub_id=None, run_id="test",
        )
    else:
        # The OSS taxonomy uses inline hub descriptions, with no private workspace files.
        monkeypatch.setattr(seed_hubs, "_load_taxonomy", lambda: {
            "hubs": {"n1": {"description": "Curated reference", "title": "Example", "kind": "lesson"}},
        })
        monkeypatch.setattr("brain.utils.embeddings.embed", lambda _text: [0.0] * 384)
        assert seed_hubs.seed(live=True, force=True) == 0
    assert DB.read_query("SELECT category FROM notes")[0]["category"] == "lesson"
    if queue_tables:
        assert DB.read_query("SELECT status FROM categorization_jobs")[0]["status"] == "superseded"
        assert DB.read_query("SELECT status FROM categorization_attempts")[0]["status"] == "superseded"
    assert not conn.in_transaction


def test_sweep_preserves_completed_and_failed_history(temp_db):
    _seed_note(temp_db)
    first = CW._claim_next_job()

    def unavailable(*_args):
        raise JevError("provider unavailable", transient=True, status_code=503)

    asyncio.run(CW.process_categorization_job(first, unavailable))
    assert DB.read_query("SELECT status FROM categorization_jobs") == [{"status": "pending"}]
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET body = 'Edited body' WHERE id = 'n1'")
        CW.enqueue_categorization(
            conn, note_id="n1", title="Resolved bug", body="Edited body",
            now="2026-09-19T00:00:00+00:00",
        )
    second = CW._claim_next_job()
    assert second["id"] != first["id"]
    CW._apply_decision(second, JevDecision(choice="lesson", confidence=0.99, raw_response={}))
    with DB.transaction() as conn:
        conn.execute("""INSERT INTO categorization_jobs
            (note_id, content_hash, status, created_at, updated_at)
            VALUES ('n1', 'old-failed', 'failed', 'old', 'old')""")
    history = DB.read_query("SELECT * FROM categorization_jobs WHERE status IN ('completed', 'failed')")
    attempts = DB.read_query("SELECT * FROM categorization_attempts WHERE job_id = ?", (second["id"],))
    assert CW._claim_next_job() is None
    assert DB.read_query("SELECT * FROM categorization_jobs WHERE status IN ('completed', 'failed')") == history
    assert DB.read_query("SELECT * FROM categorization_attempts WHERE job_id = ?", (second["id"],)) == attempts
    assert DB.read_query("SELECT status FROM categorization_jobs WHERE id = ?", (first["id"],)) == [
        {"status": "superseded"},
    ]
    evidence = DB.read_query("SELECT status, raw_response FROM categorization_attempts WHERE job_id = ? AND attempt_no < 0", (first["id"],))
    assert len(evidence) == 1
    assert evidence[0]["status"] == "superseded"
    assert "out-of-band" in evidence[0]["raw_response"]


def test_sweep_backlog_drains_in_batches_of_100(temp_db):
    _seed_note(temp_db)
    with DB.transaction() as conn:
        conn.executemany("""INSERT INTO categorization_jobs
            (note_id, content_hash, created_at, updated_at)
            VALUES ('n1', ?, 'old', 'old')""", [(str(i),) for i in range(204)])
        conn.execute("UPDATE notes SET category = 'lesson'")
    for pending, superseded in [(105, 100), (5, 200), (0, 205)]:
        assert CW._claim_next_job() is None
        assert DB.read_query("SELECT count(*) AS n FROM categorization_jobs WHERE status = 'pending'") == [{"n": pending}]
        assert DB.read_query("SELECT count(*) AS n FROM categorization_attempts WHERE status = 'superseded'") == [{"n": superseded}]


@pytest.mark.parametrize("outer_immediate", [False, True])
@pytest.mark.parametrize("write_before_inner", [False, True])
def test_nested_immediate_transaction_rejected(temp_db, outer_immediate, write_before_inner):
    with pytest.raises(RuntimeError, match="nested.*immediate|immediate.*nested"):
        with DB.transaction(immediate=outer_immediate) as conn:
            if write_before_inner:
                conn.execute("INSERT INTO notes (id) VALUES ('A')")
            with DB.transaction(immediate=True) as inner:
                inner.execute("INSERT INTO notes (id) VALUES ('B')")
            conn.execute("INSERT INTO notes (id) VALUES ('C')")
    assert DB.read_query("SELECT id FROM notes") == []
    assert not DB.get_connection().in_transaction
    # An exceptional exit must not leave the thread marked as nested.
    with DB.transaction(immediate=True) as conn:
        conn.execute("INSERT INTO notes (id) VALUES ('recovered')")


@pytest.mark.parametrize("outer_fails", [False, True])
def test_plain_nested_transaction_keeps_existing_commit_behavior(temp_db, outer_fails):
    try:
        with DB.transaction() as conn:
            conn.execute("INSERT INTO notes (id) VALUES ('A')")
            DB.write_query("INSERT INTO notes (id) VALUES ('B')")
            assert not conn.in_transaction  # Existing inner context commits A and B.
            conn.execute("INSERT INTO notes (id) VALUES ('C')")
            if outer_fails:
                raise RuntimeError("outer failure")
    except RuntimeError:
        if not outer_fails:
            raise
    assert DB.read_query("SELECT id FROM notes ORDER BY id") == [
        {"id": value} for value in ("AB" if outer_fails else "ABC")
    ]


def test_out_of_order_transaction_exit_does_not_strand_depth(temp_db):
    outer = DB.transaction()
    outer.__enter__()
    inner = DB.transaction()
    inner.__enter__()
    outer.__exit__(None, None, None)
    inner.__exit__(None, None, None)
    with DB.transaction(immediate=True) as tx:
        tx.execute("INSERT INTO notes (id, title) VALUES ('after', 'Committed')")
    assert DB.read_query("SELECT id FROM notes") == [{"id": "after"}]


def test_immediate_transaction_rolls_back_leftover(temp_db, caplog):
    conn = DB.get_connection()
    conn.execute("INSERT INTO notes (id, title) VALUES ('leaked', 'Uncommitted')")
    with caplog.at_level(logging.WARNING, logger="database"):
        with DB.transaction(immediate=True) as tx:
            assert tx.in_transaction
            assert tx.execute("SELECT id FROM notes WHERE id = 'leaked'").fetchone() is None
            tx.execute("INSERT INTO notes (id, title) VALUES ('kept', 'Committed')")
    assert DB.read_query("SELECT id FROM notes") == [{"id": "kept"}]
    assert not conn.in_transaction
    assert "leftover" in caplog.text.lower()
    assert "BEGIN IMMEDIATE" in caplog.text


@pytest.mark.parametrize("path", ["promote", "reinforce", "promote-swapped"])
def test_failed_raw_link_write_rolls_back(temp_db, monkeypatch, path, caplog):
    from brain.workers import tier_worker

    conn = DB.get_connection()
    conn.executescript("""
        ALTER TABLE links ADD COLUMN reinforcement REAL DEFAULT 0;
        ALTER TABLE links ADD COLUMN decay_factor REAL DEFAULT 1;
        ALTER TABLE links ADD COLUMN traversal_count INTEGER DEFAULT 0;
        ALTER TABLE links ADD COLUMN last_traversed TEXT;
        INSERT INTO links (source_id, target_id, relation, base_strength)
            VALUES ('n1', 'n2', 'related', 1), ('n1', 'n3', 'related', 1);
        CREATE TABLE links_archive AS SELECT * FROM links WHERE id = 1;
        DELETE FROM links WHERE id = 1;
        CREATE TABLE demote_log (
            link_pair_key TEXT, direction TEXT, reason TEXT,
            effective_strength_at_event REAL, traversal_count_at_event INTEGER, event_at TEXT
        );
    """)
    expected_error = sqlite3.IntegrityError
    message = "injected raw write failure"
    if path == "promote-swapped":
        monkeypatch.setattr(tier_worker, "_current_inode", lambda: None)
        expected_error = DatabaseSwappedError
        message = "DB_PATH changed identity"
        call = lambda: tier_worker.promote("1")
    elif path == "promote":
        conn.execute("""CREATE TRIGGER fail_log BEFORE INSERT ON demote_log
                        BEGIN SELECT RAISE(ABORT, 'injected raw write failure'); END""")
        call = lambda: tier_worker.promote("1")
    else:
        conn.execute("""CREATE TRIGGER fail_update BEFORE UPDATE ON links
                        BEGIN SELECT RAISE(ABORT, 'injected raw write failure'); END""")
        call = lambda: search_api._reinforce_links("n1")
    conn.commit()
    before = DB.read_query("SELECT * FROM links")
    with pytest.raises(expected_error, match=message):
        call()
    assert not DB.get_connection().in_transaction
    assert DB.read_query("SELECT * FROM links") == before
    assert len(DB.read_query("SELECT * FROM links_archive")) == 1
    assert "rollback failed" not in caplog.text


@pytest.fixture
def tier_db(temp_db):
    conn = DB.get_connection()
    conn.executescript("""
        ALTER TABLE links ADD COLUMN reinforcement REAL DEFAULT 0;
        ALTER TABLE links ADD COLUMN decay_factor REAL DEFAULT 1;
        ALTER TABLE links ADD COLUMN traversal_count INTEGER DEFAULT 0;
        ALTER TABLE links ADD COLUMN last_traversed TEXT;
        INSERT INTO links (source_id, target_id, relation, effective_strength, created_at)
            VALUES ('n1', 'n2', 'related', 0.1, '2000-01-01'),
                   ('n1', 'n3', 'related', 0.2, '2000-01-01');
        CREATE TABLE links_archive AS SELECT * FROM links WHERE 0;
        ALTER TABLE links_archive ADD COLUMN archived_at TEXT;
        ALTER TABLE links_archive ADD COLUMN archive_reason TEXT;
        CREATE TABLE demote_log (
            link_pair_key TEXT, direction TEXT, reason,
            effective_strength_at_event REAL, traversal_count_at_event INTEGER, event_at TEXT
        );
    """)
    return conn


@pytest.mark.parametrize("failure", ["delete", "log"])
def test_tier_demotion_failure_is_atomic(tier_db, monkeypatch, failure):
    from brain.workers import tier_worker

    monkeypatch.setattr(tier_worker, "DRY_RUN", False)
    if failure == "delete":
        tier_db.execute("""CREATE TRIGGER fail_delete BEFORE DELETE ON links
            WHEN OLD.id = 1 BEGIN SELECT RAISE(ABORT, 'injected delete failure'); END""")
    else:
        tier_db.execute("""CREATE TRIGGER fail_log BEFORE INSERT ON demote_log
            WHEN NEW.link_pair_key = 'n1|n2|related'
            BEGIN SELECT RAISE(ABORT, 'injected log failure'); END""")
    tier_db.commit()
    assert asyncio.run(tier_worker.run_tier_pass()) == {"candidates": 2, "demoted": 1}
    assert DB.read_query("SELECT target_id FROM links ORDER BY id") == [{"target_id": "n2"}]
    assert DB.read_query("SELECT target_id FROM links_archive") == [{"target_id": "n3"}]
    assert DB.read_query("SELECT link_pair_key FROM demote_log") == [{"link_pair_key": "n1|n3|related"}]
    assert not tier_db.in_transaction


def test_tier_commit_failure_rolls_back(tier_db, monkeypatch):
    from brain.workers import tier_worker

    monkeypatch.setattr(tier_worker, "DRY_RUN", False)

    class FailedCommitConnection:
        def __getattr__(self, name):
            return getattr(tier_db, name)

        def commit(self):
            raise sqlite3.OperationalError("injected commit failure")

    monkeypatch.setattr(tier_worker, "get_connection", lambda: FailedCommitConnection())
    with pytest.raises(sqlite3.OperationalError, match="injected commit failure"):
        asyncio.run(tier_worker.run_tier_pass())
    assert not tier_db.in_transaction
    assert DB.read_query("SELECT target_id FROM links ORDER BY id") == [
        {"target_id": "n2"}, {"target_id": "n3"},
    ]
    assert DB.read_query("SELECT * FROM links_archive") == []
    assert DB.read_query("SELECT * FROM demote_log") == []


def test_tier_dry_run_does_not_start_transaction(tier_db, monkeypatch):
    from brain.workers import tier_worker

    monkeypatch.setattr(tier_worker, "DRY_RUN", True)
    monkeypatch.setattr(tier_worker, "get_connection", lambda: pytest.fail("dry run opened writer"))
    assert asyncio.run(tier_worker.run_tier_pass()) == {"candidates": 2, "demoted": 0, "dry_run": 1}
    assert len(DB.read_query("SELECT id FROM links")) == 2
    assert DB.read_query("SELECT * FROM links_archive") == []
    assert not tier_db.in_transaction


@pytest.mark.parametrize("failure", ["begin", "select", "hash-select"])
def test_embedding_error_survives_failed_immediate_recheck(temp_db, monkeypatch, failure):
    embedding_error = RuntimeError("embedding unavailable")
    conn = DB.get_connection()

    class BusyConnection:
        def __getattr__(self, name):
            return getattr(conn, name)

        def execute(self, sql, *args):
            if (
                (failure == "begin" and sql == "BEGIN IMMEDIATE")
                or (failure == "select" and sql.startswith("SELECT id, title, body"))
                or (failure == "hash-select" and conn.in_transaction
                    and sql.startswith("SELECT title, body"))
            ):
                raise sqlite3.OperationalError("database is locked")
            return conn.execute(sql, *args)

    def fail_embed(_text):
        if failure == "hash-select":
            with DB.transaction() as tx:
                tx.execute("INSERT INTO notes (id, body) VALUES ('new', 'Other body')")
        raise embedding_error

    monkeypatch.setattr(DB, "get_connection", lambda: BusyConnection())
    monkeypatch.setattr("brain.utils.embeddings.build_embed_text", lambda title, body: title + body)
    monkeypatch.setattr("brain.utils.embeddings.embed", fail_embed)
    with pytest.raises(sqlite3.OperationalError, match="database is locked") as caught:
        IW._create_note(title="New", body="New body")
    assert caught.value.__cause__ is embedding_error
    assert not conn.in_transaction


@pytest.mark.parametrize("scores", [
    {"first": 0.03, "second": 0.02, "unscored": 0.019},
    {"first": 0.5, "second": 0.5, "unscored": 0.49},
])
def test_rerank_unscored_uses_baseline_relevance(monkeypatch, scores):
    monkeypatch.setenv("JEV_RERANK_ENABLED", "1")
    monkeypatch.setenv("JEV_API_KEY", "test-key")
    monkeypatch.setattr(search_api, "_JEV_RERANK_RATE_LIMIT", search_api._JevRerankRateLimiter(
        max_calls=2, window_seconds=60, clock=lambda: 1.0,
    ))
    monkeypatch.setattr(search_api, "score_relevance", lambda *args, **kwargs:
                        type("Score", (), {"score": 0.0})())
    ranked = asyncio.run(search_api._optional_jev_rerank(
        "query", list(scores), {nid: {"title": nid, "body": nid} for nid in scores}, scores, 0.5,
    ))
    assert ranked.index("unscored") < ranked.index("second")
    assert [scores[nid] for nid in ranked] == sorted(scores.values(), reverse=True)


@pytest.mark.parametrize("category", ["lesson", "unsorted"])
@pytest.mark.parametrize("choice,confidence,outcome,status", [
    ("solution", 0.55, "overridden", "completed"),
    ("lesson", 0.9, "confirmed-same", "completed"),
    ("solution", 0.54, "kept-legacy-low-confidence", "kept_legacy"),
    ("unsorted", 0.99, "kept-legacy-unsorted", "kept_legacy"),
])
def test_hybrid_decision_preserves_enrichment_and_records_agreement(
    temp_db, monkeypatch, category, choice, confidence, outcome, status,
):
    from brain.utils.anchor import anchor_category_hub

    monkeypatch.setenv("JEV_MIN_CONFIDENCE", "0.55")
    _seed_note(temp_db, category=category)
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET strength=8.25, tags=? WHERE id='n1'",
                     (json.dumps([f"kind:{category}", "industry:construction", "provenance:codex"]),))
        for hub in ("hub_behaviour", "hub_solutions"):
            conn.execute("INSERT INTO notes (id,title,category,body,tags) VALUES (?,?, 'hub', '', '[]')", (hub, hub))
        anchor_category_hub(conn, "n1", category, "old")
        conn.execute("INSERT INTO links (source_id,target_id,relation,provenance,evidence_json) VALUES ('n1','domain-hub','derives_from','manual','{}')")
    before = DB.read_query("SELECT * FROM notes WHERE id='n1'")[0]
    links_before = DB.read_query("SELECT * FROM links")
    job = CW._claim_next_job()
    assert job is not None, "legacy-labelled jobs must be claimable"
    assert job["baseline_category"] == category
    decision = JevDecision(choice=choice, confidence=confidence, raw_response={"secret_body": "never-store"})
    asyncio.run(CW.process_categorization_job(job, lambda *_a: decision))
    after = DB.read_query("SELECT * FROM notes WHERE id='n1'")[0]
    changed = status == "completed" and choice != category
    if not changed:
        assert after == before
        assert DB.read_query("SELECT * FROM links") == links_before
    else:
        assert after["category"] == choice
        assert json.loads(after["tags"]) == [f"kind:{choice}", "industry:construction", "provenance:codex"]
        assert after["strength"] == 8.25
        assert DB.read_query("SELECT tags FROM chunks WHERE note_id='n1'")[0]["tags"] == after["tags"]
        assert DB.read_query("SELECT 1 FROM links WHERE target_id='domain-hub'")
        if category == "lesson" and choice == "solution":
            assert not DB.read_query("SELECT 1 FROM links WHERE target_id='hub_behaviour'")
    if status == "completed":
        outcome = "overridden" if changed else "confirmed-same"
    saved = DB.read_query("SELECT * FROM categorization_jobs")[0]
    assert saved["status"] == status
    assert saved["category"] == (choice if status == "completed" else None)
    assert saved["primary_tag"] == (f"kind:{choice}" if status == "completed" else None)
    assert saved["confidence"] == confidence
    evidence = json.loads(saved["raw_response"])
    assert evidence == {"baseline_category": category, "choice": choice, "confidence": confidence, "outcome": outcome}
    attempt = DB.read_query("SELECT status,raw_response FROM categorization_attempts")[0]
    assert attempt == {"status": status, "raw_response": saved["raw_response"]}
    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "test-token")
    counts = asyncio.run(ingest_api.categorization_status(authorization="Bearer test-token"))
    assert counts["outcomes"][outcome] == 1
    assert sum(counts["outcomes"].values()) == 1
    assert search_api._bulk_categorization(["n1"])["n1"]["status"] == status
    detail = asyncio.run(notes_api.get_note("n1"))["categorization"]
    assert detail["status"] == status
    assert detail["job_category"] == saved["category"]
    assert detail["primary_tag"] == saved["primary_tag"]
    app = FastAPI()
    app.include_router(ingest_api.router)
    with TestClient(app) as client:
        response = client.get(f"/ingest/categorization/queue?status={status}", headers={"Authorization": "Bearer test-token"})
        assert response.status_code == 200
        assert response.json()[0]["baseline_category"] == category
        assert response.json()[0]["category"] == saved["category"]
        assert response.json()[0]["primary_tag"] == saved["primary_tag"]


@pytest.mark.parametrize("stage", ["pending", "processing"])
@pytest.mark.parametrize("confidence", [0.1, 0.9])
def test_hybrid_curation_wins_at_claim_and_apply(temp_db, stage, confidence):
    _seed_note(temp_db, category="lesson")
    job = CW._claim_next_job() if stage == "processing" else None
    if stage == "processing":
        assert job is not None
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET category='decision', tags='[\"kind:decision\"]' WHERE id='n1'")
    before = DB.read_query("SELECT * FROM notes")
    if job:
        asyncio.run(CW.process_categorization_job(job, lambda *_a: JevDecision(choice="solution", confidence=confidence, raw_response={})))
    else:
        assert CW._claim_next_job() is None
    assert DB.read_query("SELECT * FROM notes") == before
    assert DB.read_query("SELECT status FROM categorization_jobs") == [{"status": "superseded"}]


@pytest.mark.parametrize("status", ["pending", "processing", "failed", "kept_legacy"])
@pytest.mark.parametrize("category", ["lesson", "unsorted"])
def test_hybrid_search_penalty_only_for_unsorted(monkeypatch, status, category):
    _stub_search_endpoint(monkeypatch)
    # Freeze freshness so score comparisons measure only queue penalties.
    monkeypatch.setattr(search_api, "_freshness", lambda *_a: 0.5)
    monkeypatch.setattr(search_api, "_bulk_categorization", lambda ids: {
        nid: {"status": status, "note_category": category} for nid in ids
    })
    results = asyncio.run(search_api.search(SearchRequest(query="vault", limit=3)))
    # Hold the category (and thus the kind utility weight) constant across runs.
    monkeypatch.setattr(search_api, "_bulk_categorization", lambda ids: {
        nid: {"status": "completed", "note_category": category} for nid in ids
    })
    baseline = asyncio.run(search_api.search(SearchRequest(query="vault", limit=3)))
    assert {r.note_id for r in results} == {r.note_id for r in baseline} == {"first", "second"}
    factor = {"pending": 0.9, "processing": 0.9, "failed": 0.8}.get(status, 1.0) if category == "unsorted" else 1.0
    baseline_scores = {r.note_id: r.score for r in baseline}
    for result in results:
        assert result.score == pytest.approx(baseline_scores[result.note_id] * factor, abs=1e-6)
    assert search_api._categorization_status_factor(status, category) == factor


def test_hybrid_ingest_enqueues_baseline_once_and_replay_respects_curation(temp_db, monkeypatch):
    from brain.utils.classification import ClassificationResult, SalienceResult

    monkeypatch.setenv("JEV_REMOTE_ENABLED", "1")
    monkeypatch.setenv("JEV_API_KEY", "offline")
    monkeypatch.setattr(IW, "classify", lambda *_a, **_kw: ClassificationResult(primary_tag="kind:lesson", secondary_tags=["industry:construction"], confidence=0.9))
    monkeypatch.setattr(IW, "score_salience", lambda *_a, **_kw: SalienceResult(strength=8.25))
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _text: [0.0] * 384)
    artifact = {"type": "insight", "content": "Hybrid captured note", "metadata": '{"author":"codex"}'}
    for _ in range(2):
        asyncio.run(IW.process_artifact(artifact))
    note = DB.read_query("SELECT * FROM notes")[0]
    assert note["category"] == "lesson"
    assert note["strength"] == 8.25
    assert DB.read_query("SELECT baseline_category,status FROM categorization_jobs") == [{"baseline_category": "lesson", "status": "pending"}]
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET category='decision'")
    asyncio.run(IW.process_artifact(artifact))
    assert CW._claim_next_job() is None
    assert DB.read_query("SELECT category FROM notes") == [{"category": "decision"}]
    assert DB.read_query("SELECT baseline_category,status FROM categorization_jobs") == [{"baseline_category": "lesson", "status": "superseded"}]


@pytest.mark.parametrize("enabled,key", [("0", "configured"), ("1", ""), ("1", "   ")])
def test_hybrid_disabled_creates_no_jobs(temp_db, monkeypatch, enabled, key):
    from brain.utils.classification import ClassificationResult, SalienceResult

    monkeypatch.setenv("JEV_REMOTE_ENABLED", enabled)
    monkeypatch.setenv("JEV_API_KEY", key)
    monkeypatch.setattr(IW, "classify", lambda *_a, **_kw: ClassificationResult(primary_tag="kind:lesson", confidence=0.9))
    monkeypatch.setattr(IW, "score_salience", lambda *_a, **_kw: SalienceResult(strength=8.25))
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _text: [0.0] * 384)
    asyncio.run(IW.process_artifact({"type": "insight", "content": "Legacy only note"}))
    assert DB.read_query("SELECT category,strength FROM notes") == [{"category": "lesson", "strength": 8.25}]
    assert DB.read_query("SELECT * FROM categorization_jobs") == []


def test_hybrid_agreement_counts_include_failed_and_exclude_superseded(temp_db, monkeypatch):
    _seed_note(temp_db, category="lesson")
    with DB.transaction() as conn:
        conn.execute("UPDATE categorization_jobs SET status='failed'")
    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "test-token")
    counts = asyncio.run(ingest_api.categorization_status(authorization="Bearer test-token"))
    assert counts["outcomes"] == {"overridden": 0, "confirmed-same": 0, "kept-legacy-low-confidence": 0, "kept-legacy-unsorted": 0, "failed": 1}
    with DB.transaction() as conn:
        conn.execute("UPDATE categorization_jobs SET status='superseded'")
    counts = asyncio.run(ingest_api.categorization_status(authorization="Bearer test-token"))
    assert sum(counts["outcomes"].values()) == 0


@pytest.mark.parametrize("transient", [False, True])
def test_hybrid_dead_letter_preserves_note_and_replay_budget(temp_db, monkeypatch, transient):
    _seed_note(temp_db, category="lesson")
    before = DB.read_query("SELECT * FROM notes")
    monkeypatch.setattr(CW, "_MAX_ATTEMPTS", 1)
    job = CW._claim_next_job()
    assert job is not None
    def fail(*_a):
        raise JevError("provider unavailable", transient=transient)
    asyncio.run(CW.process_categorization_job(job, fail))
    assert DB.read_query("SELECT * FROM notes") == before
    assert DB.read_query("SELECT status FROM categorization_jobs") == [{"status": "failed"}]
    with DB.transaction() as conn:
        assert CW.enqueue_categorization(conn, note_id="n1", title=job["title"], body=job["body"], now="later") is None
    assert CW.prepare_categorization_retry(job["id"])["requeued"] is True
    assert CW._claim_next_job() is not None


@pytest.mark.parametrize("choice,confidence", [("lesson", 0.9), ("solution", 0.1)])
def test_hybrid_terminal_decision_replay_is_noop(temp_db, choice, confidence):
    _seed_note(temp_db, category="lesson")
    job = CW._claim_next_job()
    assert job is not None
    CW._apply_decision(job, JevDecision(choice=choice, confidence=confidence, raw_response={}))
    before = DB.read_query("SELECT * FROM categorization_jobs")
    with DB.transaction() as conn:
        assert CW.enqueue_categorization(conn, note_id="n1", title=job["title"], body=job["body"], now="later") is None
    assert DB.read_query("SELECT * FROM categorization_jobs") == before


@pytest.mark.parametrize("curate", [False, True])
@pytest.mark.parametrize("supersede_via", ["worker", "retry"])
def test_content_hash_supersession_replay_respects_later_curation(temp_db, monkeypatch, curate, supersede_via):
    _seed_note(temp_db, category="decision", body="B1")
    job = CW._claim_next_job()
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET body='B2' WHERE id='n1'")
    if supersede_via == "worker":
        CW._apply_decision(job, JevDecision(choice="lesson", confidence=0.99, raw_response={}))
    else:
        assert CW.prepare_categorization_retry(job["id"])["reason"] == "content_hash_mismatch"
    if curate:
        monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "test-token")
        asyncio.run(ingest_api.ingest_reclassify(
            ingest_api.ReclassifyRequest(note_id="n1", primary_tag="kind:decision"),
            authorization="Bearer test-token",
        ))
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET body='B1' WHERE id='n1'")
        revived = CW.enqueue_categorization(conn, note_id="n1", title=job["title"], body="B1", now="later")
    assert revived == (None if curate else job["id"])


def test_hybrid_same_kind_curation_survives_artifact_replay(temp_db, monkeypatch):
    from brain.utils.classification import ClassificationResult, SalienceResult

    monkeypatch.setenv("JEV_REMOTE_ENABLED", "1")
    monkeypatch.setenv("JEV_API_KEY", "offline")
    monkeypatch.setattr(IW, "classify", lambda *_a, **_kw: ClassificationResult(primary_tag="kind:decision", confidence=0.9))
    monkeypatch.setattr(IW, "score_salience", lambda *_a, **_kw: SalienceResult(strength=8.25))
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _text: [0.0] * 384)
    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "test-token")
    artifact = {"type": "insight", "content": "A curated decision survives replay"}
    asyncio.run(IW.process_artifact(artifact))
    note = DB.read_query("SELECT * FROM notes")[0]
    asyncio.run(ingest_api.ingest_reclassify(
        ingest_api.ReclassifyRequest(note_id=note["id"], primary_tag="kind:decision"),
        authorization="Bearer test-token",
    ))
    asyncio.run(IW.process_artifact(artifact))
    claimed = CW._claim_next_job()
    if claimed:
        CW._apply_decision(claimed, JevDecision(choice="lesson", confidence=0.99, raw_response={}))
    assert DB.read_query("SELECT category FROM notes") == [{"category": "decision"}]
    assert DB.read_query("SELECT status FROM categorization_jobs") == [{"status": "superseded"}]
    # Only the authenticated retry explicitly overrides same-kind curation.
    job_id = DB.read_query("SELECT id FROM categorization_jobs")[0]["id"]
    response = asyncio.run(ingest_api.retry_categorization(job_id, authorization="Bearer test-token"))
    assert response == {"job_id": job_id, "status": "pending"}


def test_same_kind_curation_blocks_new_job_after_in_place_body_change(temp_db, monkeypatch):
    _seed_note(temp_db, category="decision")
    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "test-token")
    asyncio.run(ingest_api.ingest_reclassify(
        ingest_api.ReclassifyRequest(note_id="n1", primary_tag="kind:decision"),
        authorization="Bearer test-token",
    ))
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET body='Edited in place after curation.' WHERE id='n1'")
        CW.ensure_pending_job(
            conn, "n1", CW.note_content_hash("Resolved bug", "Edited in place after curation."),
            reason="test", baseline_category="decision",
        )
    claimed = CW._claim_next_job()
    if claimed:
        CW._apply_decision(claimed, JevDecision(choice="lesson", confidence=0.99, raw_response={}))
    assert DB.read_query("SELECT category FROM notes") == [{"category": "decision"}]
    assert DB.read_query("SELECT status FROM categorization_jobs WHERE status != 'superseded'") == []


@pytest.mark.parametrize("stage", ["sweep", "apply"])
def test_out_of_band_curation_cannot_revive_when_baseline_restored(temp_db, stage):
    _seed_note(temp_db, category="decision")
    job = CW._claim_next_job() if stage == "apply" else None
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET category='lesson' WHERE id='n1'")
    if job:
        CW._apply_decision(job, JevDecision(choice="solution", confidence=0.99, raw_response={}))
    else:
        assert CW._claim_next_job() is None
    with DB.transaction() as conn:
        conn.execute("UPDATE notes SET category='decision' WHERE id='n1'")
        assert CW.enqueue_categorization(conn, note_id="n1", title="Resolved bug", body="The root cause was fixed.", now="later") is None


def test_hybrid_unsorted_outcome_is_counted_separately(temp_db, monkeypatch):
    _seed_note(temp_db, category="decision")
    job = CW._claim_next_job()
    CW._apply_decision(job, JevDecision(choice="unsorted", confidence=0.99, raw_response={}))
    saved = DB.read_query("SELECT raw_response FROM categorization_jobs")[0]
    assert json.loads(saved["raw_response"])["outcome"] == "kept-legacy-unsorted"
    monkeypatch.setattr(ingest_api, "INGEST_CLASSIFIED_TOKEN", "test-token")
    outcomes = asyncio.run(ingest_api.categorization_status(authorization="Bearer test-token"))["outcomes"]
    assert outcomes["kept-legacy-unsorted"] == 1
    assert outcomes["kept-legacy-low-confidence"] == 0
