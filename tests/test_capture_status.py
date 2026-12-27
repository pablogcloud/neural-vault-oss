"""Content-free capture-status.v1 contract for session completion gates."""
from __future__ import annotations

import json
import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain.api import sessions as sessions_mod


_CAPTURE_STATUS_KEYS = {
    "schema_version",
    "session_id",
    "lifecycle_status",
    "insight_count",
    "artifact_count",
    "capture_count",
    "capture_ready",
}


@pytest.fixture
def capture_status_db(monkeypatch):
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            started_at TEXT NOT NULL,
            ended_at TEXT
        );
        CREATE TABLE session_artifacts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            type TEXT NOT NULL,
            content TEXT NOT NULL,
            source_url TEXT,
            metadata TEXT DEFAULT '{}',
            created_at TEXT NOT NULL
        );
        """
    )

    def read(sql, params=()):
        return [dict(row) for row in conn.execute(sql, params).fetchall()]

    monkeypatch.setattr(sessions_mod, "read_query", read)

    app = FastAPI()
    app.include_router(sessions_mod.router)
    with TestClient(app) as client:
        yield conn, client
    conn.close()


def _insert_session(conn, *, ended_at=None, artifact_types=()):
    session_id = "session-under-test"
    conn.execute(
        "INSERT INTO sessions (id, source, started_at, ended_at) VALUES (?, ?, ?, ?)",
        (session_id, "codex-laptop", "2026-08-31T00:00:00+00:00", ended_at),
    )
    for index, artifact_type in enumerate(artifact_types):
        conn.execute(
            """INSERT INTO session_artifacts
               (session_id, type, content, source_url, metadata, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                session_id,
                artifact_type,
                f"private-content-{index}",
                f"https://private.example/{index}",
                json.dumps({"private": f"metadata-{index}"}),
                "2026-08-31T00:01:00+00:00",
            ),
        )
    return session_id


@pytest.mark.parametrize(
    ("case", "ended_at", "artifact_types", "expected"),
    [
        ("empty-open", None, (), ("open", 0, 0, 0, False)),
        ("insight", None, ("insight",), ("open", 1, 0, 1, True)),
        ("semantic-artifact", None, ("url",), ("open", 0, 1, 1, True)),
        ("activity-excluded", None, ("activity",), ("open", 0, 0, 0, False)),
        (
            "mixed-counts",
            None,
            ("insight", "code", "activity", "insight", "document"),
            ("open", 2, 2, 4, True),
        ),
        (
            "closed",
            "2026-08-31T01:00:00+00:00",
            (),
            ("closed", 0, 0, 0, False),
        ),
    ],
    ids=lambda value: value if isinstance(value, str) and "+" not in value else None,
)
def test_capture_status_counts_only_semantic_capture(
    capture_status_db, case, ended_at, artifact_types, expected
):
    del case
    conn, client = capture_status_db
    session_id = _insert_session(
        conn, ended_at=ended_at, artifact_types=artifact_types
    )

    response = client.get(f"/sessions/{session_id}/capture-status")

    assert response.status_code == 200, response.text
    payload = response.json()
    lifecycle, insights, artifacts, total, ready = expected
    assert payload == {
        "schema_version": "capture-status.v1",
        "session_id": session_id,
        "lifecycle_status": lifecycle,
        "insight_count": insights,
        "artifact_count": artifacts,
        "capture_count": total,
        "capture_ready": ready,
    }


def test_capture_status_missing_session_is_explicit_404(capture_status_db):
    _, client = capture_status_db

    response = client.get("/sessions/missing/capture-status")

    assert response.status_code == 404
    assert response.json() == {"detail": "Session not found"}


def test_capture_status_whitelists_keys_and_never_returns_raw_fields(
    capture_status_db,
):
    conn, client = capture_status_db
    sentinel = "RAW_CAPTURE_SENTINEL_MUST_NOT_LEAK"
    session_id = _insert_session(
        conn, artifact_types=("insight", "url", "activity")
    )
    conn.execute(
        """UPDATE session_artifacts
           SET content = ?, source_url = ?, metadata = ?
           WHERE session_id = ?""",
        (
            sentinel,
            f"https://private.example/{sentinel}",
            json.dumps({"secret": sentinel}),
            session_id,
        ),
    )

    response = client.get(f"/sessions/{session_id}/capture-status")

    assert response.status_code == 200, response.text
    payload = response.json()
    assert set(payload) == _CAPTURE_STATUS_KEYS
    assert payload["insight_count"] == 1
    assert payload["artifact_count"] == 1
    assert payload["capture_count"] == 2
    assert payload["capture_ready"] is True
    blob = response.text
    assert sentinel not in blob
    for forbidden in (
        "content",
        "metadata",
        "source_url",
        "summary",
        "topics",
        "started_at",
        "ended_at",
        "artifacts",
    ):
        assert forbidden not in payload
