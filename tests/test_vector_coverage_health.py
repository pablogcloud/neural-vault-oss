# tests/test_vector_coverage_health.py
"""Focused deterministic tests for truthful vector coverage and health reporting."""
from __future__ import annotations

import json
import sqlite3
import struct
from datetime import datetime, timezone
from pathlib import Path

import pytest

from brain import database, migrate
from brain.api import lint as lint_mod
from brain.api import search as search_mod
from brain.api.lint import _vault_health_uncached
from brain.models import VaultHealth
from brain.utils.review_visibility import is_pending_or_rejected, unapproved_ids


VECTOR384 = [1.0] + [0.0] * 383
VECTOR384_JSON = json.dumps(VECTOR384)
REPAIR384 = [0.25] + [0.0] * 383
REPAIR384_JSON = json.dumps(REPAIR384)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _create_fallback_vec_table(db_path: Path, *, primary_key: bool = True) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        # An installed vec0 extension may have created a real virtual table
        # during migration. Load it on this connection before replacing it.
        ddl = conn.execute("SELECT sql FROM sqlite_master WHERE name='vec_chunks_v2'").fetchone()
        if ddl and "using vec0" in ddl[0].lower():
            import sqlite_vec
            conn.enable_load_extension(True)
            try:
                sqlite_vec.load(conn)
            finally:
                conn.enable_load_extension(False)
        conn.execute("DROP TABLE IF EXISTS vec_chunks_v2")
        if primary_key:
            conn.execute(
                "CREATE TABLE vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding TEXT)"
            )
        else:
            conn.execute(
                "CREATE TABLE vec_chunks_v2 (note_id TEXT, embedding TEXT)"
            )
        conn.commit()
    finally:
        conn.close()


def _insert_note(
    conn: sqlite3.Connection,
    note_id: str,
    *,
    title: str = "Note title",
    body: str = "Note body content",
    is_cluster: int = 0,
    retracted_at: str | None = None,
    review_status: str = "approved",
) -> None:
    now = _now_iso()
    conn.execute(
        """INSERT INTO notes
             (id, title, category, body, tags, strength, is_cluster,
              created_at, updated_at, retracted_at, review_status)
           VALUES (?, ?, 'solution', ?, '[]', 5.0, ?, ?, ?, ?, ?)""",
        (note_id, title, body, is_cluster, now, now, retracted_at, review_status),
    )


def _link_all_notes(conn: sqlite3.Connection, note_ids: list[str]) -> None:
    now = _now_iso()
    for idx in range(len(note_ids) - 1):
        conn.execute(
            """INSERT OR IGNORE INTO links
                 (source_id, target_id, relation, base_strength, reinforcement,
                  effective_strength, decay_factor, traversal_count, created_at,
                  provenance, evidence_json)
               VALUES (?, ?, 'related_to', 0.5, 0.0, 0.5, 1.0, 0, ?, 'manual', '{}')""",
            (note_ids[idx], note_ids[idx + 1], now),
        )


def _insert_vec(conn: sqlite3.Connection, note_id: str | None) -> None:
    conn.execute(
        "INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)",
        (note_id, VECTOR384_JSON),
    )


@pytest.fixture
def isolated_vault_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_path = tmp_path / "brain.db"
    database._invalidate_connection()
    monkeypatch.setattr(database, "DB_PATH", db_path)
    monkeypatch.setattr(migrate, "DB_PATH", db_path)
    monkeypatch.setattr(
        search_mod,
        "vec_health",
        lambda: {"ok": True, "degraded_events": 0, "last_error": None},
    )
    lint_mod._HEALTH_CACHE["value"] = None
    lint_mod._HEALTH_CACHE["expires_at"] = 0.0
    migrate.init_schema()
    _create_fallback_vec_table(db_path, primary_key=True)
    database._invalidate_connection()
    yield db_path
    database._invalidate_connection()


def test_negative_control_eligible_coverage_matches_worker_scope(isolated_vault_db: Path):
    """Negative control (fails on base): full coverage of all eligible primary
    notes must report 100% coverage and 0 missing vectors even when clusters,
    retracted notes, and rejected notes inflate total_notes."""
    now = _now_iso()
    all_ids: list[str] = []
    conn = sqlite3.connect(str(isolated_vault_db))
    try:
        # 10 approved + 2 pending = 12 eligible primary notes, all with vectors.
        for i in range(10):
            nid = f"approved_{i}"
            _insert_note(conn, nid, review_status="approved")
            _insert_vec(conn, nid)
            all_ids.append(nid)
        for i in range(2):
            nid = f"pending_{i}"
            _insert_note(conn, nid, review_status="pending")
            _insert_vec(conn, nid)
            all_ids.append(nid)
        # 6 ineligible notes (3 clusters, 2 retracted, 1 rejected) with no vectors.
        for i in range(3):
            nid = f"cluster_{i}"
            _insert_note(conn, nid, is_cluster=1)
            all_ids.append(nid)
        for i in range(2):
            nid = f"retracted_{i}"
            _insert_note(conn, nid, retracted_at=now)
            all_ids.append(nid)
        _insert_note(conn, "rejected_0", review_status="rejected")
        all_ids.append("rejected_0")
        _link_all_notes(conn, all_ids)
        conn.commit()
    finally:
        conn.close()

    health = _vault_health_uncached()
    assert isinstance(health, VaultHealth)
    assert health.total_notes == 18
    assert health.embedding_count == 12
    assert health.embedding_coverage == 1.0
    assert health.eligible_notes == 12
    assert health.eligible_embedding_count == 12
    assert health.missing_embedding_count == 0
    assert health.tombstoned_vector_count == 0
    assert health.vec_search_ok is True
    assert not any("embedding coverage" in issue for issue in health.issues)
    assert not any("missing vectors" in issue for issue in health.issues)
    assert health.score == 100.0


def test_stale_tombstoned_and_duplicate_vectors_excluded_from_coverage(
    isolated_vault_db: Path,
):
    """Stale vectors (retracted/rejected/clustered/deleted/NULL) and duplicate
    rows must never mask genuinely missing eligible notes, while existing total
    metrics and tombstone diagnostics remain intact."""
    _create_fallback_vec_table(isolated_vault_db, primary_key=False)
    database._invalidate_connection()

    now = _now_iso()
    conn = sqlite3.connect(str(isolated_vault_db))
    try:
        # 10 eligible primary notes: 8 embedded, 2 missing vectors.
        for i in range(10):
            nid = f"elig_{i}"
            _insert_note(conn, nid)
            if i < 8:
                _insert_vec(conn, nid)
        # Duplicate vector row for elig_0 (must count only once).
        _insert_vec(conn, "elig_0")
        # Ineligible notes that still hold stale vectors.
        _insert_note(conn, "stale_retracted", retracted_at=now)
        _insert_vec(conn, "stale_retracted")
        _insert_note(conn, "stale_rejected", review_status="rejected")
        _insert_vec(conn, "stale_rejected")
        _insert_note(conn, "stale_cluster", is_cluster=1)
        _insert_vec(conn, "stale_cluster")
        # Tombstoned vectors (deleted notes + NULL note_id).
        _insert_vec(conn, "deleted_a")
        _insert_vec(conn, "deleted_b")
        _insert_vec(conn, None)
        conn.commit()
    finally:
        conn.close()

    health = _vault_health_uncached()
    assert health.total_notes == 13
    assert health.eligible_notes == 10
    assert health.embedding_count == 15
    assert health.eligible_embedding_count == 8
    assert health.missing_embedding_count == 2
    assert health.embedding_coverage == 0.8
    assert health.tombstoned_vector_count == 3
    assert any(
        "embedding coverage 80%" in issue and "2 eligible notes missing vectors" in issue
        for issue in health.issues
    )
    assert any("3 tombstoned vectors" in issue for issue in health.issues)


def test_pending_notes_counted_in_eligibility_and_hidden_from_recall(
    isolated_vault_db: Path,
):
    """Pending notes are eligible for vector indexing (matching worker scope),
    while rejected notes are excluded and pending recall gating stays intact."""
    conn = sqlite3.connect(str(isolated_vault_db))
    try:
        _insert_note(conn, "app_1", review_status="approved")
        _insert_vec(conn, "app_1")
        _insert_note(conn, "pend_1", review_status="pending")
        _insert_vec(conn, "pend_1")
        _insert_note(conn, "pend_missing", review_status="pending")
        _insert_note(conn, "rej_1", review_status="rejected")
        _insert_vec(conn, "rej_1")
        conn.commit()
    finally:
        conn.close()

    health = _vault_health_uncached()
    assert health.total_notes == 4
    assert health.eligible_notes == 3
    assert health.embedding_count == 3
    assert health.eligible_embedding_count == 2
    assert health.missing_embedding_count == 1
    assert health.embedding_coverage == round(2 / 3, 4)

    # Recall gating semantics for pending/rejected remain untouched.
    assert is_pending_or_rejected({"review_status": "pending"}) is True
    assert is_pending_or_rejected({"review_status": "rejected"}) is True
    assert is_pending_or_rejected({"review_status": "approved"}) is False
    assert unapproved_ids(["app_1", "pend_1", "pend_missing", "rej_1"], database.read_query) == {
        "pend_1",
        "pend_missing",
        "rej_1",
    }


def test_zero_eligible_notes_avoids_division_by_zero(isolated_vault_db: Path):
    """Empty vault or vault with only ineligible notes avoids division by zero."""
    # Case A: completely empty vault with readable vec_chunks_v2.
    empty_health = _vault_health_uncached()
    assert empty_health.total_notes == 0
    assert empty_health.eligible_notes == 0
    assert empty_health.embedding_count == 0
    assert empty_health.eligible_embedding_count == 0
    assert empty_health.missing_embedding_count == 0
    assert empty_health.embedding_coverage == 1.0
    assert empty_health.vec_search_ok is True
    assert empty_health.score == 100.0
    assert empty_health.issues == []

    # Case B: only cluster/retracted/rejected notes + stale vector row.
    now = _now_iso()
    conn = sqlite3.connect(str(isolated_vault_db))
    try:
        _insert_note(conn, "c1", is_cluster=1)
        _insert_note(conn, "r1", retracted_at=now)
        _insert_note(conn, "x1", review_status="rejected")
        _insert_vec(conn, "r1")
        _link_all_notes(conn, ["c1", "r1", "x1"])
        conn.commit()
    finally:
        conn.close()

    health = _vault_health_uncached()
    assert health.total_notes == 3
    assert health.eligible_notes == 0
    assert health.embedding_count == 1
    assert health.eligible_embedding_count == 0
    assert health.missing_embedding_count == 0
    assert health.embedding_coverage == 1.0
    assert not any("missing vectors" in issue for issue in health.issues)


def test_unavailable_vectors_never_falsely_green(
    isolated_vault_db: Path, monkeypatch: pytest.MonkeyPatch
):
    """Unavailable vector storage or failed vector health must never score green,
    even when eligible_notes is zero."""
    # Drop vec_chunks_v2 on an empty vault (0 eligible notes).
    conn = sqlite3.connect(str(isolated_vault_db))
    try:
        conn.execute("DROP TABLE vec_chunks_v2")
        conn.commit()
    finally:
        conn.close()
    database._invalidate_connection()

    empty_unavail = _vault_health_uncached()
    assert empty_unavail.eligible_notes == 0
    assert empty_unavail.embedding_count == 0
    assert empty_unavail.eligible_embedding_count == 0
    assert empty_unavail.missing_embedding_count == 0
    assert empty_unavail.embedding_coverage == 0.0
    assert empty_unavail.vec_search_ok is False
    assert empty_unavail.score < 100.0
    assert any("vector index unavailable" in issue for issue in empty_unavail.issues)
    assert any("vector search DOWN" in issue for issue in empty_unavail.issues)

    # Now add 4 eligible notes with vec_chunks_v2 still missing.
    conn = sqlite3.connect(str(isolated_vault_db))
    try:
        ids = [f"n{i}" for i in range(4)]
        for nid in ids:
            _insert_note(conn, nid)
        _link_all_notes(conn, ids)
        conn.commit()
    finally:
        conn.close()

    pop_unavail = _vault_health_uncached()
    assert pop_unavail.eligible_notes == 4
    assert pop_unavail.missing_embedding_count == 4
    assert pop_unavail.embedding_coverage == 0.0
    assert pop_unavail.vec_search_ok is False
    assert pop_unavail.score < 100.0
    assert any("4 eligible notes missing vectors" in issue for issue in pop_unavail.issues)
    assert any("vector search DOWN" in issue for issue in pop_unavail.issues)

    # Restore vec_chunks_v2 with 100% rows, but break vec_health() itself.
    _create_fallback_vec_table(isolated_vault_db, primary_key=True)
    database._invalidate_connection()
    conn = sqlite3.connect(str(isolated_vault_db))
    try:
        for i in range(4):
            _insert_vec(conn, f"n{i}")
        conn.commit()
    finally:
        conn.close()

    def _boom_vec_health():
        raise RuntimeError("vec probe crashed")

    monkeypatch.setattr(search_mod, "vec_health", _boom_vec_health)
    probe_broken = _vault_health_uncached()
    assert probe_broken.eligible_embedding_count == 4
    assert probe_broken.missing_embedding_count == 0
    assert probe_broken.vec_search_ok is False
    assert probe_broken.score < 100.0
    assert any("vector search DOWN" in issue for issue in probe_broken.issues)


def test_older_schemas_compatibility_and_no_hidden_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Coverage queries support older schemas lacking optional columns while
    re-raising unrelated SQL errors."""
    monkeypatch.setattr(
        search_mod,
        "vec_health",
        lambda: {"ok": True, "degraded_events": 0, "last_error": None},
    )

    # Schema 1: has is_cluster and retracted_at, but lacks review_status.
    db_no_review = tmp_path / "legacy_no_review.db"
    conn = sqlite3.connect(str(db_no_review))
    now = _now_iso()
    conn.executescript(
        f"""
        CREATE TABLE notes (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            is_cluster INTEGER NOT NULL DEFAULT 0,
            retracted_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE links (source_id TEXT, target_id TEXT);
        CREATE TABLE links_archive (id INTEGER PRIMARY KEY);
        CREATE TABLE worker_state (worker_name TEXT, last_success_at TEXT);
        CREATE TABLE patterns (type TEXT, confidence REAL);
        CREATE TABLE chunks (note_id TEXT);
        CREATE TABLE ingest_queue (
            id INTEGER PRIMARY KEY,
            artifact_id INTEGER,
            status TEXT,
            created_at TEXT,
            processed_at TEXT,
            processing_started_at TEXT,
            failed_at TEXT
        );
        CREATE TABLE session_artifacts (id INTEGER PRIMARY KEY, ingested INTEGER);
        CREATE TABLE vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding TEXT);

        INSERT INTO notes VALUES ('n1', 'A', 'body', 0, NULL, '{now}', '{now}');
        INSERT INTO notes VALUES ('n2', 'B', 'body', 0, NULL, '{now}', '{now}');
        INSERT INTO notes VALUES ('cl', 'C', 'body', 1, NULL, '{now}', '{now}');
        INSERT INTO notes VALUES ('rt', 'R', 'body', 0, '{now}', '{now}', '{now}');
        INSERT INTO links VALUES ('n1', 'n2'), ('n2', 'cl'), ('cl', 'rt');
        INSERT INTO vec_chunks_v2 VALUES ('n1', '{VECTOR384_JSON}');
        INSERT INTO vec_chunks_v2 VALUES ('rt', '{VECTOR384_JSON}');
        """
    )
    conn.commit()
    conn.close()

    database._invalidate_connection()
    monkeypatch.setattr(database, "DB_PATH", db_no_review)
    health_1 = _vault_health_uncached()
    assert health_1.total_notes == 4
    assert health_1.eligible_notes == 2
    assert health_1.embedding_count == 2
    assert health_1.eligible_embedding_count == 1
    assert health_1.missing_embedding_count == 1
    assert health_1.embedding_coverage == 0.5

    # Schema 2: minimal notes table without is_cluster, retracted_at, or review_status.
    db_minimal = tmp_path / "legacy_minimal.db"
    conn = sqlite3.connect(str(db_minimal))
    conn.executescript(
        f"""
        CREATE TABLE notes (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE links (source_id TEXT, target_id TEXT);
        CREATE TABLE links_archive (id INTEGER PRIMARY KEY);
        CREATE TABLE worker_state (worker_name TEXT, last_success_at TEXT);
        CREATE TABLE patterns (type TEXT, confidence REAL);
        CREATE TABLE chunks (note_id TEXT);
        CREATE TABLE ingest_queue (
            id INTEGER PRIMARY KEY,
            artifact_id INTEGER,
            status TEXT,
            created_at TEXT,
            processed_at TEXT,
            processing_started_at TEXT,
            failed_at TEXT
        );
        CREATE TABLE session_artifacts (id INTEGER PRIMARY KEY, ingested INTEGER);
        CREATE TABLE vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding TEXT);

        INSERT INTO notes VALUES ('m1', 'A', 'body', '{now}', '{now}');
        INSERT INTO notes VALUES ('m2', 'B', 'body', '{now}', '{now}');
        INSERT INTO links VALUES ('m1', 'm2');
        INSERT INTO vec_chunks_v2 VALUES ('m1', '{VECTOR384_JSON}');
        INSERT INTO vec_chunks_v2 VALUES ('m2', '{VECTOR384_JSON}');
        """
    )
    conn.commit()
    conn.close()

    database._invalidate_connection()
    monkeypatch.setattr(database, "DB_PATH", db_minimal)
    health_2 = _vault_health_uncached()
    assert health_2.total_notes == 2
    assert health_2.eligible_notes == 2
    assert health_2.eligible_embedding_count == 2
    assert health_2.missing_embedding_count == 0
    assert health_2.embedding_coverage == 1.0

    # Unrelated SQL error must NOT be silently swallowed by the eligibility helper.
    from brain.utils.vector_eligibility import run_with_eligibility_columns

    def _bad_query(_cols):
        raise sqlite3.OperationalError("no such column: n.unrelated_col")

    with pytest.raises(sqlite3.OperationalError, match="unrelated_col"):
        run_with_eligibility_columns(_bad_query)
    database._invalidate_connection()


def test_lint_health_http_endpoint_serializes_truthful_coverage(
    isolated_vault_db: Path, monkeypatch: pytest.MonkeyPatch
):
    """GET /lint/health exposes existing totals plus truthful coverage/missing fields."""
    from fastapi.testclient import TestClient
    from brain.main import app

    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    monkeypatch.delenv("VAULT_API_TOKEN", raising=False)

    conn = sqlite3.connect(str(isolated_vault_db))
    try:
        _insert_note(conn, "h1", review_status="approved")
        _insert_note(conn, "h2", review_status="pending")
        _insert_note(conn, "h_cluster", is_cluster=1)
        _insert_vec(conn, "h1")
        _link_all_notes(conn, ["h1", "h2", "h_cluster"])
        conn.commit()
    finally:
        conn.close()

    client = TestClient(app)
    resp = client.get("/lint/health")
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["total_notes"] == 3
    assert payload["eligible_notes"] == 2
    assert payload["embedding_count"] == 1
    assert payload["eligible_embedding_count"] == 1
    assert payload["missing_embedding_count"] == 1
    assert payload["embedding_coverage"] == 0.5
    assert payload["tombstoned_vector_count"] == 0
    assert payload["vec_search_ok"] is True


def test_health_counts_use_one_database_snapshot(isolated_vault_db, monkeypatch):
    with sqlite3.connect(isolated_vault_db) as db:
        for key in ("a", "b", "missing"):
            _insert_note(db, key)
        _insert_vec(db, "a")
        _insert_vec(db, "b")

    original = lint_mod.read_query
    changed = False

    def interleave(sql, params=()):
        nonlocal changed
        result = original(sql, params)
        if not changed and "COUNT(" in sql and "FROM notes n WHERE" in sql:
            with sqlite3.connect(isolated_vault_db) as writer:
                _insert_note(writer, "c")
                _insert_note(writer, "missing-two")
                _insert_vec(writer, "c")
            changed = True
        return result

    monkeypatch.setattr(lint_mod, "read_query", interleave)
    before = _vault_health_uncached()
    assert changed
    assert (before.eligible_notes, before.eligible_embedding_count, before.missing_embedding_count) == (3, 2, 1)
    after = _vault_health_uncached()
    assert (after.eligible_notes, after.eligible_embedding_count, after.missing_embedding_count) == (5, 3, 2)


def test_null_vector_is_counted_and_repaired_once(isolated_vault_db, monkeypatch):
    import asyncio
    from brain.workers import embed_worker

    with sqlite3.connect(isolated_vault_db) as db:
        _insert_note(db, "good")
        _insert_note(db, "broken")
        _insert_vec(db, "good")
        db.execute("INSERT INTO vec_chunks_v2 VALUES ('broken', NULL)")
    before = _vault_health_uncached()
    assert before.embedding_count == 2
    assert before.embedding_coverage == 0.5
    assert before.missing_embedding_count == embed_worker._missing_count() == 1
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _: REPAIR384)
    repair = asyncio.run(embed_worker.run_embed_pass())
    assert repair["embedded"] == 1
    assert repair["failed"] == 0
    assert _vault_health_uncached().embedding_coverage == 1.0
    assert asyncio.run(embed_worker.run_embed_pass())["embedded"] == 0




def test_missing_index_fallback_keeps_total_and_eligible_in_one_snapshot(
    isolated_vault_db: Path, monkeypatch: pytest.MonkeyPatch
):
    """A missing vector index must not mix total and eligible counts from
    different SQLite read snapshots when a concurrent writer commits."""
    with sqlite3.connect(isolated_vault_db) as db:
        db.execute("DROP TABLE vec_chunks_v2")
        _insert_note(db, "previous")

    original = lint_mod.read_query
    changed = False

    def interleave(sql, params=()):
        nonlocal changed
        result = original(sql, params)
        if not changed and "count(" in sql.lower():
            with sqlite3.connect(isolated_vault_db) as writer:
                _insert_note(writer, "new")
            changed = True
        return result

    monkeypatch.setattr(lint_mod, "read_query", interleave)
    first = _vault_health_uncached()
    second = _vault_health_uncached()
    assert changed and not first.vec_search_ok and not second.vec_search_ok
    assert (
        first.total_notes,
        first.eligible_notes,
        first.embedding_count,
        first.eligible_embedding_count,
        first.missing_embedding_count,
        first.embedding_coverage,
    ) in {(1, 1, 0, 0, 1, 0.0), (2, 2, 0, 0, 2, 0.0)}
    assert (
        second.total_notes,
        second.eligible_notes,
        second.embedding_count,
        second.eligible_embedding_count,
        second.missing_embedding_count,
        second.embedding_coverage,
    ) == (2, 2, 0, 0, 2, 0.0)


def test_fallback_payload_validation_duplicate_siblings_and_worker_repair(
    isolated_vault_db: Path, monkeypatch: pytest.MonkeyPatch
):
    """Only real 384-dimensional vectors count as indexed: numeric JSON arrays
    and correct-length native blobs. Malformed text, nonnumeric arrays, wrong
    dimensions, and wrong-length blobs stay missing and are repairable."""
    import asyncio
    from brain.workers import embed_worker

    _create_fallback_vec_table(isolated_vault_db, primary_key=False)
    database._invalidate_connection()

    valid_blob = struct.pack("<384f", *VECTOR384)
    bad_blob = struct.pack("<4f", 1.0, 0.0, 0.0, 0.0)
    nonnumeric = json.dumps([0.0] * 383 + ["x"])
    null_item = json.dumps([0.0] * 383 + [None])
    short_array = json.dumps([0.0] * 383)

    with sqlite3.connect(isolated_vault_db) as db:
        for key in (
            "good_json",
            "good_blob",
            "dup",
            "bad_garbage",
            "bad_short",
            "bad_nonnumeric",
            "bad_null",
            "bad_blob",
            "missing",
        ):
            _insert_note(db, key)
        rows = [
            ("good_json", VECTOR384_JSON),
            ("good_blob", valid_blob),
            ("dup", VECTOR384_JSON),
            ("dup", VECTOR384_JSON),
            ("dup", "not a vector"),
            ("bad_garbage", "not a vector"),
            ("bad_short", short_array),
            ("bad_nonnumeric", nonnumeric),
            ("bad_null", null_item),
            ("bad_blob", bad_blob),
        ]
        db.executemany("INSERT INTO vec_chunks_v2 VALUES (?, ?)", rows)

    before = _vault_health_uncached()
    assert before.total_notes == 9
    assert before.eligible_notes == 9
    assert before.embedding_count == 10
    assert before.eligible_embedding_count == 3
    assert before.missing_embedding_count == 6
    assert before.embedding_coverage == round(3 / 9, 4)
    assert embed_worker._missing_count() == 6

    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _: REPAIR384)
    repair = asyncio.run(embed_worker.run_embed_pass())
    assert repair["embedded"] == 6
    assert repair["failed"] == 0
    assert repair["missing_remaining"] == 0

    after = _vault_health_uncached()
    assert after.eligible_embedding_count == 9
    assert after.missing_embedding_count == 0
    assert after.embedding_coverage == 1.0

    with sqlite3.connect(isolated_vault_db) as db:
        stored_good = db.execute(
            "SELECT embedding FROM vec_chunks_v2 WHERE note_id='good_json'"
        ).fetchone()[0]
        stored_blob = db.execute(
            "SELECT embedding FROM vec_chunks_v2 WHERE note_id='good_blob'"
        ).fetchone()[0]
        dup_rows = db.execute(
            "SELECT embedding FROM vec_chunks_v2 WHERE note_id='dup' ORDER BY rowid"
        ).fetchall()
    assert stored_good == VECTOR384_JSON
    assert stored_blob == valid_blob
    # Both pre-existing valid duplicate siblings are preserved untouched.
    assert dup_rows[0][0] == VECTOR384_JSON and dup_rows[1][0] == VECTOR384_JSON
    assert asyncio.run(embed_worker.run_embed_pass())["embedded"] == 0


def test_recall_keeps_review_filter_even_without_retracted_at(isolated_vault_db):
    import asyncio
    from brain.api import memory

    with sqlite3.connect(isolated_vault_db) as db:
        db.executescript("""
            DROP TABLE notes;
            CREATE TABLE notes(id TEXT PRIMARY KEY, title, category, body, review_status);
            INSERT INTO notes VALUES ('open', 'A', 'lesson', 'one', 'approved');
            INSERT INTO notes VALUES ('wait', 'B', 'lesson', 'two', 'pending');
            INSERT INTO notes VALUES ('held', 'C', 'lesson', 'three', 'rejected');
        """)
        db.execute("INSERT INTO paths(name, note_ids, search_query, created_at) VALUES(?,?,?,?)",
                   ("work", json.dumps(["open", "wait", "held"]), "check", _now_iso()))
    result = asyncio.run(memory.recall_path("work"))
    assert [n["id"] for n in result["notes"]] == ["open"]
