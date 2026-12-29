# tests/test_embed_worker_hardening.py
"""Focused deterministic tests for OSS embed_worker commit-time hardening."""
from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pytest

from brain import database, migrate
from brain.api import lint as lint_mod
from brain.api import search as search_mod
from brain.api.lint import _vault_health_uncached
from brain.workers import embed_worker


def vector384(*head: float) -> list[float]:
    return list(head) + [0.0] * (384 - len(head))


VECTOR384 = vector384(1.0)
VECTOR384_JSON = json.dumps(VECTOR384)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _insert_note(
    conn: sqlite3.Connection,
    note_id: str,
    title: str,
    body: str,
    *,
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


@pytest.fixture
def isolated_oss_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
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
    conn = sqlite3.connect(str(db_path))
    try:
        ddl = conn.execute("SELECT sql FROM sqlite_master WHERE name='vec_chunks_v2'").fetchone()
        if ddl and "using vec0" in ddl[0].lower():
            import sqlite_vec
            conn.enable_load_extension(True)
            try:
                sqlite_vec.load(conn)
            finally:
                conn.enable_load_extension(False)
        conn.execute("DROP TABLE IF EXISTS vec_chunks_v2")
        conn.execute(
            "CREATE TABLE vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding TEXT)"
        )
        conn.commit()
    finally:
        conn.close()
    database._invalidate_connection()
    yield db_path
    database._invalidate_connection()


def test_negative_control_oss_worker_rejects_race_mutations_and_counts_real_inserts(
    isolated_oss_db: Path, monkeypatch: pytest.MonkeyPatch
):
    """Negative control (fails on base): OSS embed_worker must exclude rejected
    notes, reject stale/deleted/retracted/clustered/rejected notes at commit
    time, and count only genuine new vector inserts."""
    now = _now_iso()
    conn = sqlite3.connect(str(isolated_oss_db))
    try:
        # Initially eligible missing notes.
        _insert_note(conn, "clean_approved", "Clean Approved", "marker_clean_approved")
        _insert_note(
            conn,
            "clean_pending",
            "Clean Pending",
            "marker_clean_pending",
            review_status="pending",
        )
        _insert_note(conn, "race_edited", "Race Edited", "marker_race_edited")
        _insert_note(conn, "race_deleted", "Race Deleted", "marker_race_deleted")
        _insert_note(conn, "race_retracted", "Race Retracted", "marker_race_retracted")
        _insert_note(conn, "race_clustered", "Race Clustered", "marker_race_clustered")
        _insert_note(conn, "race_rejected", "Race Rejected", "marker_race_rejected")
        _insert_note(conn, "race_concurrent", "Race Concurrent", "marker_race_concurrent")

        # Already ineligible notes that must never be picked up by the worker.
        _insert_note(conn, "pre_rejected", "Pre Rejected", "marker_pre_rejected", review_status="rejected")
        _insert_note(conn, "pre_cluster", "Pre Cluster", "marker_pre_cluster", is_cluster=1)
        _insert_note(conn, "pre_retracted", "Pre Retracted", "marker_pre_retracted", retracted_at=now)
        conn.commit()
    finally:
        conn.close()

    def _racy_embed(text: str) -> list[float]:
        c = sqlite3.connect(str(isolated_oss_db))
        try:
            t_now = _now_iso()
            if "marker_race_edited" in text:
                c.execute(
                    "UPDATE notes SET body = 'updated body after snapshot' WHERE id = 'race_edited'"
                )
            elif "marker_race_deleted" in text:
                c.execute("DELETE FROM notes WHERE id = 'race_deleted'")
            elif "marker_race_retracted" in text:
                c.execute(
                    "UPDATE notes SET retracted_at = ? WHERE id = 'race_retracted'",
                    (t_now,),
                )
            elif "marker_race_clustered" in text:
                c.execute("UPDATE notes SET is_cluster = 1 WHERE id = 'race_clustered'")
            elif "marker_race_rejected" in text:
                c.execute(
                    "UPDATE notes SET review_status = 'rejected' WHERE id = 'race_rejected'"
                )
            elif "marker_race_concurrent" in text:
                c.execute(
                    "INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES ('race_concurrent', ?)",
                    (json.dumps(vector384(9.0)),),
                )
            c.commit()
        finally:
            c.close()
        return vector384(1.0)

    monkeypatch.setattr("brain.utils.embeddings.embed", _racy_embed)

    res = asyncio.run(embed_worker.run_embed_pass())
    assert res["embedded"] == 2
    assert res["failed"] == 0
    assert res["missing_remaining"] == 1  # race_edited still needs fresh embedding

    conn = sqlite3.connect(str(isolated_oss_db))
    try:
        rows = dict(conn.execute("SELECT note_id, embedding FROM vec_chunks_v2").fetchall())
        assert set(rows.keys()) == {"clean_approved", "clean_pending", "race_concurrent"}
        # Concurrent writer's vector was preserved, not overwritten or double-counted.
        assert json.loads(rows["race_concurrent"]) == vector384(9.0)
    finally:
        conn.close()

    # Second pass picks up race_edited with its updated body and drains remaining to 0.
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _t: vector384(0.5, 0.5))
    res2 = asyncio.run(embed_worker.run_embed_pass())
    assert res2["embedded"] == 1
    assert res2["failed"] == 0
    assert res2["missing_remaining"] == 0

    health = _vault_health_uncached()
    assert health.eligible_notes == 4  # clean_approved, clean_pending, race_concurrent, race_edited
    assert health.eligible_embedding_count == 4
    assert health.missing_embedding_count == 0
    assert health.embedding_coverage == 1.0


def test_oss_worker_sqlite_vec_compatibility_no_insert_or_ignore_and_indeterminate_rowcount(
    isolated_oss_db: Path, monkeypatch: pytest.MonkeyPatch
):
    """Worker writes must be compatible with sqlite-vec vec0 virtual tables:
    no INSERT OR IGNORE, handles rowcount == -1 on virtual-table inserts,
    does not count already-present rows, and surfaces real write errors."""
    conn = sqlite3.connect(str(isolated_oss_db))
    try:
        _insert_note(conn, "v1", "Vec One", "body one")
        _insert_note(conn, "v2", "Vec Two", "body two")
        conn.commit()
    finally:
        conn.close()

    class _Vec0CursorProxy:
        def __init__(self, real_cursor: sqlite3.Cursor, indeterminate_rowcount: bool):
            self._cur = real_cursor
            self.rowcount = -1 if indeterminate_rowcount else real_cursor.rowcount

        def fetchone(self):
            return self._cur.fetchone()

        def fetchall(self):
            return self._cur.fetchall()

    class _Vec0ConnProxy:
        def __init__(self, real_conn: sqlite3.Connection):
            self._conn = real_conn

        def execute(self, sql: str, params=()):
            sql_norm = " ".join(sql.split()).lower()
            if "insert or ignore into vec_chunks_v2" in sql_norm:
                raise sqlite3.OperationalError(
                    "INSERT OR IGNORE is not supported on vec0 virtual table"
                )
            cur = self._conn.execute(sql, params)
            is_vec_insert = sql_norm.startswith("insert into vec_chunks_v2")
            return _Vec0CursorProxy(cur, indeterminate_rowcount=is_vec_insert)

    real_transaction = embed_worker.transaction

    @contextmanager
    def _vec0_transaction(*, immediate: bool = False):
        with real_transaction(immediate=immediate) as real_conn:
            yield _Vec0ConnProxy(real_conn)

    monkeypatch.setattr(embed_worker, "transaction", _vec0_transaction)
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _t: vector384(0.25, 0.75))

    res = asyncio.run(embed_worker.run_embed_pass())
    assert res["embedded"] == 2
    assert res["failed"] == 0
    assert res["missing_remaining"] == 0

    # Re-running when already populated is a clean 0-insert no-op.
    res_again = asyncio.run(embed_worker.run_embed_pass())
    assert res_again == {"embedded": 0, "failed": 0, "missing_remaining": 0}

    # Genuine write failures count as failed and never increment embedded.
    conn = sqlite3.connect(str(isolated_oss_db))
    try:
        _insert_note(conn, "v_fail", "Vec Fail", "body fail")
        conn.commit()
    finally:
        conn.close()

    class _FailingVecConnProxy:
        def __init__(self, real_conn: sqlite3.Connection):
            self._conn = real_conn

        def execute(self, sql: str, params=()):
            if "insert into vec_chunks_v2" in " ".join(sql.split()).lower():
                raise sqlite3.OperationalError("simulated vec write failure")
            return self._conn.execute(sql, params)

    @contextmanager
    def _failing_transaction(*, immediate: bool = False):
        with real_transaction(immediate=immediate) as real_conn:
            yield _FailingVecConnProxy(real_conn)

    monkeypatch.setattr(embed_worker, "transaction", _failing_transaction)
    res_fail = asyncio.run(embed_worker.run_embed_pass())
    assert res_fail == {"embedded": 0, "failed": 1, "missing_remaining": 1}


def test_oss_worker_older_schemas_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """OSS embed_worker handles older schemas missing review_status or
    retracted_at/is_cluster without masking unrelated errors."""
    now = _now_iso()

    # Schema A: missing review_status (has is_cluster and retracted_at).
    db_a = tmp_path / "oss_legacy_no_review.db"
    conn = sqlite3.connect(str(db_a))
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
        CREATE TABLE vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding TEXT);
        INSERT INTO notes VALUES ('ok1', 'OK', 'body_ok', 0, NULL, '{now}', '{now}');
        INSERT INTO notes VALUES ('cl1', 'CL', 'body_cl', 1, NULL, '{now}', '{now}');
        INSERT INTO notes VALUES ('rt1', 'RT', 'body_rt', 0, '{now}', '{now}', '{now}');
        INSERT INTO notes VALUES ('ed1', 'ED', 'body_ed_old', 0, NULL, '{now}', '{now}');
        """
    )
    conn.commit()
    conn.close()

    database._invalidate_connection()
    monkeypatch.setattr(database, "DB_PATH", db_a)

    def _embed_a(text: str) -> list[float]:
        if "body_ed_old" in text:
            c = sqlite3.connect(str(db_a))
            try:
                c.execute("UPDATE notes SET body = 'body_ed_new' WHERE id = 'ed1'")
                c.commit()
            finally:
                c.close()
        return vector384(0.1, 0.2)

    monkeypatch.setattr("brain.utils.embeddings.embed", _embed_a)

    assert embed_worker._missing_count() == 2
    res_a = asyncio.run(embed_worker.run_embed_pass())
    assert res_a == {"embedded": 1, "failed": 0, "missing_remaining": 1}

    # Schema B: minimal legacy table missing is_cluster, retracted_at, review_status.
    db_b = tmp_path / "oss_legacy_minimal.db"
    conn = sqlite3.connect(str(db_b))
    conn.executescript(
        f"""
        CREATE TABLE notes (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding TEXT);
        INSERT INTO notes VALUES ('min1', 'M1', 'minimal_body', '{now}', '{now}');
        """
    )
    conn.commit()
    conn.close()

    database._invalidate_connection()
    monkeypatch.setattr(database, "DB_PATH", db_b)
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _t: vector384(0.4, 0.3))

    assert embed_worker._missing_count() == 1
    res_b = asyncio.run(embed_worker.run_embed_pass())
    assert res_b == {"embedded": 1, "failed": 0, "missing_remaining": 0}
    database._invalidate_connection()


def test_oss_worker_damaged_nonnull_rows_and_duplicate_valid_siblings(
    isolated_oss_db: Path, monkeypatch: pytest.MonkeyPatch
):
    """Damaged non-NULL fallback payloads are repairable, while valid rows —
    including one valid sibling in a duplicate set — are preserved."""
    conn = sqlite3.connect(str(isolated_oss_db))
    try:
        conn.execute("DROP TABLE vec_chunks_v2")
        conn.execute("CREATE TABLE vec_chunks_v2 (note_id TEXT, embedding TEXT)")
        _insert_note(conn, "valid", "Valid", "body valid")
        _insert_note(conn, "broken", "Broken", "body broken")
        _insert_note(conn, "dup", "Dup", "body dup")
        _insert_note(conn, "missing", "Missing", "body missing")
        rows = [
            ("valid", VECTOR384_JSON),
            ("broken", "not a vector"),
            ("dup", VECTOR384_JSON),
            ("dup", "not a vector"),
        ]
        conn.executemany("INSERT INTO vec_chunks_v2 VALUES (?, ?)", rows)
        conn.commit()
    finally:
        conn.close()

    assert embed_worker._missing_count() == 2
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _t: vector384(0.25))
    res = asyncio.run(embed_worker.run_embed_pass())
    assert res == {"embedded": 2, "failed": 0, "missing_remaining": 0}

    conn = sqlite3.connect(str(isolated_oss_db))
    try:
        all_rows = conn.execute(
            "SELECT note_id, embedding FROM vec_chunks_v2 ORDER BY note_id, rowid"
        ).fetchall()
    finally:
        conn.close()
    by_note = {}
    for note_id, embedding in all_rows:
        by_note.setdefault(note_id, []).append(embedding)
    assert by_note["valid"] == [VECTOR384_JSON]
    assert by_note["broken"] == [json.dumps(vector384(0.25))]
    assert by_note["missing"] == [json.dumps(vector384(0.25))]
    assert by_note["dup"][0] == VECTOR384_JSON
    assert len(by_note["dup"]) == 2


def test_oss_health_and_worker_parity_end_to_end(
    isolated_oss_db: Path, monkeypatch: pytest.MonkeyPatch
):
    """Health missing_embedding_count matches embed_worker._missing_count()
    before and after a catch-up pass, even with stale vectors present."""
    now = _now_iso()
    conn = sqlite3.connect(str(isolated_oss_db))
    try:
        _insert_note(conn, "e1", "E1", "body 1")
        _insert_note(conn, "e2", "E2", "body 2", review_status="pending")
        _insert_note(conn, "e3", "E3", "body 3")
        _insert_note(conn, "rej", "Rej", "body rej", review_status="rejected")
        _insert_note(conn, "cl", "Cl", "body cl", is_cluster=1)
        _insert_note(conn, "ret", "Ret", "body ret", retracted_at=now)
        # Pre-seed e1 and stale vectors for rej + deleted note.
        conn.execute("INSERT INTO vec_chunks_v2 VALUES ('e1', ?)", (VECTOR384_JSON,))
        conn.execute("INSERT INTO vec_chunks_v2 VALUES ('rej', ?)", (VECTOR384_JSON,))
        conn.execute("INSERT INTO vec_chunks_v2 VALUES ('ghost', ?)", (VECTOR384_JSON,))
        conn.commit()
    finally:
        conn.close()

    before = _vault_health_uncached()
    assert before.missing_embedding_count == embed_worker._missing_count() == 2
    assert before.eligible_notes == 3
    assert before.eligible_embedding_count == 1
    assert before.tombstoned_vector_count == 1

    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _t: vector384(0.1, 0.2))
    res = asyncio.run(embed_worker.run_embed_pass())
    assert res == {"embedded": 2, "failed": 0, "missing_remaining": 0}

    after = _vault_health_uncached()
    assert after.missing_embedding_count == embed_worker._missing_count() == 0
    assert after.eligible_notes == 3
    assert after.eligible_embedding_count == 3
    assert after.embedding_coverage == 1.0
    assert after.tombstoned_vector_count == 1
