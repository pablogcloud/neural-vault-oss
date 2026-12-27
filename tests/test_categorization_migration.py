"""Regression coverage for categorization queue schema upgrades."""

from pathlib import Path
import sqlite3


_OLD_QUEUE_DDL = """
CREATE TABLE categorization_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    note_id TEXT NOT NULL REFERENCES notes(id),
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'processing', 'completed', 'failed')),
    primary_tag TEXT,
    category TEXT,
    secondary_tags TEXT DEFAULT '[]',
    confidence REAL,
    provider TEXT,
    raw_response TEXT,
    error TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    processing_started_at TEXT,
    completed_at TEXT,
    UNIQUE(note_id, content_hash)
);
CREATE INDEX idx_categorization_status
    ON categorization_jobs(status, created_at);
CREATE INDEX idx_categorization_note
    ON categorization_jobs(note_id, updated_at DESC);
CREATE INDEX idx_categorization_job_provider_legacy
    ON categorization_jobs(provider) WHERE provider IS NOT NULL;

CREATE TABLE categorization_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES categorization_jobs(id),
    attempt_no INTEGER NOT NULL,
    status TEXT NOT NULL
        CHECK (status IN ('processing', 'completed', 'failed')),
    provider TEXT,
    raw_response TEXT,
    error TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    UNIQUE(job_id, attempt_no)
);
CREATE INDEX idx_categorization_attempt_job
    ON categorization_attempts(job_id, attempt_no DESC);
CREATE INDEX idx_categorization_attempt_finished_legacy
    ON categorization_attempts(finished_at) WHERE finished_at IS NOT NULL;
"""


def test_init_schema_rebuilds_legacy_categorization_status_checks(
    tmp_path, monkeypatch
):
    from brain import migrate

    db_path = tmp_path / "legacy-categorization.db"
    schema = (Path(migrate.__file__).parent / "schema.sql").read_text()
    conn = sqlite3.connect(db_path)
    conn.executescript(schema)
    conn.executescript(
        "DROP TABLE categorization_attempts; DROP TABLE categorization_jobs;"
    )
    conn.executescript(_OLD_QUEUE_DDL)
    conn.execute(
        """INSERT INTO notes
            (id, title, category, body, tags, strength, created_at, updated_at)
           VALUES ('note-1', 'Legacy note', 'unsorted', 'unchanged body', '[]',
                   4.0, '2026-09-19T00:00:00Z', '2026-09-19T00:00:00Z')"""
    )
    conn.execute(
        """INSERT INTO categorization_jobs
            (id, note_id, content_hash, status, primary_tag, category,
             secondary_tags, confidence, provider, raw_response, error,
             attempt_count, created_at, updated_at, processing_started_at,
             completed_at)
           VALUES (41, 'note-1', 'legacy-hash', 'completed', 'kind:decision',
                   'decision', '["kind:decision"]', 0.91, 'legacy-jev',
                   '{"kind":"decision"}', NULL, 1,
                   '2026-09-19T00:00:01Z', '2026-09-19T00:00:03Z',
                   '2026-09-19T00:00:02Z', '2026-09-19T00:00:03Z')"""
    )
    conn.execute(
        """INSERT INTO categorization_attempts
            (id, job_id, attempt_no, status, provider, raw_response, error,
             started_at, finished_at)
           VALUES (73, 41, 1, 'completed', 'legacy-jev',
                   '{"kind":"decision"}', NULL,
                   '2026-09-19T00:00:02Z', '2026-09-19T00:00:03Z')"""
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(migrate, "DB_PATH", db_path)
    migrate.init_schema()
    migrate.init_schema()

    conn = sqlite3.connect(db_path)
    job = conn.execute(
        """SELECT id, note_id, content_hash, status, primary_tag, category,
                  secondary_tags, confidence, provider, raw_response, error,
                  attempt_count, created_at, updated_at, processing_started_at,
                  completed_at
           FROM categorization_jobs"""
    ).fetchone()
    attempt = conn.execute(
        """SELECT id, job_id, attempt_no, status, provider, raw_response,
                  error, started_at, finished_at
           FROM categorization_attempts"""
    ).fetchone()
    assert job == (
        41, "note-1", "legacy-hash", "completed", "kind:decision", "decision",
        '["kind:decision"]', 0.91, "legacy-jev", '{"kind":"decision"}',
        None, 1, "2026-09-19T00:00:01Z", "2026-09-19T00:00:03Z",
        "2026-09-19T00:00:02Z", "2026-09-19T00:00:03Z",
    )
    assert attempt == (
        73, 41, 1, "completed", "legacy-jev", '{"kind":"decision"}', None,
        "2026-09-19T00:00:02Z", "2026-09-19T00:00:03Z",
    )
    indexes = {
        row[0]
        for row in conn.execute(
            """SELECT name FROM sqlite_master
               WHERE type = 'index'
                 AND tbl_name IN ('categorization_jobs', 'categorization_attempts')"""
        )
    }
    assert {
        "idx_categorization_status",
        "idx_categorization_note",
        "idx_categorization_attempt_job",
        "idx_categorization_job_provider_legacy",
        "idx_categorization_attempt_finished_legacy",
    } <= indexes
    job_ddl = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='categorization_jobs'"
    ).fetchone()[0]
    attempt_ddl = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='categorization_attempts'"
    ).fetchone()[0]
    assert "superseded" in job_ddl
    assert "superseded" in attempt_ddl
    job_columns = {
        row[1] for row in conn.execute("PRAGMA table_info(categorization_jobs)")
    }
    assert "next_eligible_at" in job_columns
    assert "last_attempt_no" in job_columns
    assert conn.execute(
        "SELECT next_eligible_at FROM categorization_jobs WHERE id=41"
    ).fetchone()[0] is None
    assert conn.execute(
        "SELECT last_attempt_no FROM categorization_jobs WHERE id=41"
    ).fetchone()[0] == 1

    conn.execute(
        "UPDATE categorization_jobs SET status='superseded' WHERE id=41"
    )
    conn.execute(
        "UPDATE categorization_attempts SET status='superseded' WHERE id=73"
    )
    conn.commit()
    assert conn.execute(
        "SELECT status FROM categorization_jobs WHERE id=41"
    ).fetchone()[0] == "superseded"
    assert conn.execute(
        "SELECT status FROM categorization_attempts WHERE id=73"
    ).fetchone()[0] == "superseded"
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    conn.close()


def _seed_base_db(db_path) -> sqlite3.Connection:
    """Current schema.sql plus one note, ready for a hand-built crash state."""
    from brain import migrate

    schema = (Path(migrate.__file__).parent / "schema.sql").read_text()
    conn = sqlite3.connect(db_path)
    conn.executescript(schema)
    conn.execute(
        """INSERT INTO notes
            (id, title, category, body, tags, strength, created_at, updated_at)
           VALUES ('note-1', 'Orphaned note', 'unsorted', 'body', '[]',
                   4.0, '2026-09-19T00:00:00Z', '2026-09-19T00:00:00Z')"""
    )
    conn.commit()
    return conn


def _stage_orphaned_rebuild(conn: sqlite3.Connection) -> None:
    """Populate `*_cq_new` staging tables as an interrupted rebuild would."""
    from brain import migrate

    migrate._create_categorization_jobs_table(conn, "categorization_jobs_cq_new")
    migrate._create_categorization_attempts_table(
        conn,
        "categorization_attempts_cq_new",
        job_table="categorization_jobs_cq_new",
    )
    conn.execute(
        """INSERT INTO categorization_jobs_cq_new
            (id, note_id, content_hash, status, primary_tag, category,
             secondary_tags, confidence, provider, raw_response, error,
             attempt_count, created_at, updated_at, processing_started_at,
             completed_at)
           VALUES (41, 'note-1', 'orphan-hash', 'completed', 'kind:decision',
                   'decision', '["kind:decision"]', 0.91, 'legacy-jev',
                   '{"kind":"decision"}', NULL, 1,
                   '2026-09-19T00:00:01Z', '2026-09-19T00:00:03Z',
                   '2026-09-19T00:00:02Z', '2026-09-19T00:00:03Z')"""
    )
    conn.execute(
        """INSERT INTO categorization_attempts_cq_new
            (id, job_id, attempt_no, status, provider, raw_response, error,
             started_at, finished_at)
           VALUES (73, 41, 1, 'completed', 'legacy-jev',
                   '{"kind":"decision"}', NULL,
                   '2026-09-19T00:00:02Z', '2026-09-19T00:00:03Z')"""
    )
    conn.commit()


def _assert_recovered_state(db_path) -> None:
    conn = sqlite3.connect(db_path)
    tables = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    assert "categorization_jobs_cq_new" not in tables
    assert "categorization_attempts_cq_new" not in tables
    job = conn.execute(
        "SELECT id, note_id, status, confidence FROM categorization_jobs"
    ).fetchone()
    assert job == (41, "note-1", "completed", 0.91)
    attempt = conn.execute(
        "SELECT id, job_id, status FROM categorization_attempts"
    ).fetchone()
    assert attempt == (73, 41, "completed")
    job_ddl = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' "
        "AND name='categorization_jobs'"
    ).fetchone()[0]
    assert "superseded" in job_ddl
    indexes = {
        r[0]
        for r in conn.execute(
            """SELECT name FROM sqlite_master
               WHERE type = 'index'
                 AND tbl_name IN ('categorization_jobs', 'categorization_attempts')"""
        ).fetchall()
    }
    assert {
        "idx_categorization_status",
        "idx_categorization_note",
        "idx_categorization_attempt_job",
    } <= indexes
    assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    conn.close()


def test_init_schema_recovers_orphaned_staging_when_live_table_missing(
    tmp_path, monkeypatch
):
    """Crash between DROP and RENAME: live tables gone, staging holds the data."""
    from brain import migrate

    db_path = tmp_path / "orphan-missing-live.db"
    conn = _seed_base_db(db_path)
    conn.execute("DROP TABLE categorization_attempts")
    conn.execute("DROP TABLE categorization_jobs")
    _stage_orphaned_rebuild(conn)
    conn.close()

    monkeypatch.setattr(migrate, "DB_PATH", db_path)
    migrate.init_schema()

    _assert_recovered_state(db_path)


def test_init_schema_recovers_orphaned_staging_when_live_tables_empty(
    tmp_path, monkeypatch
):
    """Crash right after RENAME→CREATE-IF-NOT-EXISTS re-created empty live
    tables on a prior boot: live tables exist but are empty, staging still
    holds the real rows."""
    from brain import migrate

    db_path = tmp_path / "orphan-empty-live.db"
    conn = _seed_base_db(db_path)
    _stage_orphaned_rebuild(conn)
    conn.close()

    monkeypatch.setattr(migrate, "DB_PATH", db_path)
    migrate.init_schema()

    _assert_recovered_state(db_path)


def test_init_schema_staging_recovery_is_idempotent(tmp_path, monkeypatch):
    """Running init_schema() repeatedly after a recovery changes nothing further."""
    from brain import migrate

    db_path = tmp_path / "orphan-idempotent.db"
    conn = _seed_base_db(db_path)
    conn.execute("DROP TABLE categorization_attempts")
    conn.execute("DROP TABLE categorization_jobs")
    _stage_orphaned_rebuild(conn)
    conn.close()

    monkeypatch.setattr(migrate, "DB_PATH", db_path)
    migrate.init_schema()

    conn = sqlite3.connect(db_path)
    before_master = sorted(
        conn.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name"
        ).fetchall()
    )
    before_counts = (
        conn.execute("SELECT COUNT(*) FROM categorization_jobs").fetchone()[0],
        conn.execute("SELECT COUNT(*) FROM categorization_attempts").fetchone()[0],
    )
    conn.close()

    migrate.init_schema()
    migrate.init_schema()

    conn = sqlite3.connect(db_path)
    after_master = sorted(
        conn.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name"
        ).fetchall()
    )
    after_counts = (
        conn.execute("SELECT COUNT(*) FROM categorization_jobs").fetchone()[0],
        conn.execute("SELECT COUNT(*) FROM categorization_attempts").fetchone()[0],
    )
    conn.close()

    assert after_master == before_master
    assert after_counts == before_counts == (1, 1)


def test_init_schema_adds_provider_pause_state_additively(tmp_path, monkeypatch):
    from brain import migrate

    db_path = tmp_path / "provider-pause.db"
    conn = sqlite3.connect(db_path)
    conn.executescript((Path(migrate.__file__).parent / "schema.sql").read_text())
    conn.execute("DROP TABLE IF EXISTS categorization_provider_state")
    conn.execute(
        "INSERT INTO notes "
        "(id, title, category, body, tags, strength, created_at, updated_at) "
        "VALUES ('note-1', 'Existing', 'unsorted', 'body', '[]', 4.0, ?, ?)",
        ("2026-09-19T00:00:00+00:00", "2026-09-19T00:00:00+00:00"),
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(migrate, "DB_PATH", db_path)
    migrate.init_schema()
    migrate.init_schema()

    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO categorization_provider_state "
        "(provider, not_before, updated_at) VALUES ('jev', ?, ?)",
        ("2099-01-01T00:00:00+00:00", "2026-09-19T00:00:00+00:00"),
    )
    conn.commit()
    conn.close()

    migrate.init_schema()
    conn = sqlite3.connect(db_path)
    assert conn.execute(
        "SELECT provider, not_before, updated_at "
        "FROM categorization_provider_state"
    ).fetchone() == (
        "jev",
        "2099-01-01T00:00:00+00:00",
        "2026-09-19T00:00:00+00:00",
    )
    assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 1
    assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    conn.close()


def _seed_legacy_db(db_path) -> None:
    """Legacy CHECK DDL (no 'superseded') with one note, one job, one attempt."""
    from brain import migrate

    schema = (Path(migrate.__file__).parent / "schema.sql").read_text()
    conn = sqlite3.connect(db_path)
    conn.executescript(schema)
    conn.executescript(
        "DROP TABLE categorization_attempts; DROP TABLE categorization_jobs;"
    )
    conn.executescript(_OLD_QUEUE_DDL)
    conn.execute(
        """INSERT INTO notes
            (id, title, category, body, tags, strength, created_at, updated_at)
           VALUES ('note-1', 'Legacy note', 'unsorted', 'body', '[]',
                   4.0, '2026-09-19T00:00:00Z', '2026-09-19T00:00:00Z')"""
    )
    conn.execute(
        """INSERT INTO categorization_jobs
            (id, note_id, content_hash, status, attempt_count, created_at,
             updated_at)
           VALUES (41, 'note-1', 'h1', 'failed', 1,
                   '2026-09-19T00:00:00Z', '2026-09-19T00:00:00Z')"""
    )
    conn.execute(
        """INSERT INTO categorization_attempts
            (id, job_id, attempt_no, status, started_at)
           VALUES (73, 41, 1, 'failed', '2026-09-19T00:00:00Z')"""
    )
    conn.commit()
    conn.close()


_CRASH_CHILD = r"""
import os, sqlite3, sys
from brain import migrate

class _Dying:
    # Proxy that hard-kills the process right after the first DROP lands,
    # i.e. between DROP and RENAME inside _rebuild_categorization_tables.
    def __init__(self, conn):
        self._c = conn
    def execute(self, sql, *a, **k):
        cur = self._c.execute(sql, *a, **k)
        if sql.strip().upper().startswith("DROP TABLE CATEGORIZATION_ATTEMPTS"):
            os._exit(9)
        return cur
    def __getattr__(self, name):
        return getattr(self._c, name)

migrate.DB_PATH = sys.argv[1]
_real_connect = sqlite3.connect
sqlite3.connect = lambda *a, **k: _Dying(_real_connect(*a, **k))
migrate.init_schema()
"""


def test_rebuild_survives_process_death_between_drop_and_rename(tmp_path):
    """Pins the atomicity assumption behind _rebuild_categorization_tables.

    Under Python >= 3.6 the sqlite3 module no longer commits an open
    transaction before DDL, so an explicit BEGIN IMMEDIATE keeps
    CREATE/INSERT/DROP/RENAME in one unit. A hard process death after the
    first DROP must therefore leave the legacy live tables (and their rows)
    intact and no staging tables behind; the next init_schema() then
    completes the upgrade normally.
    """
    import subprocess
    import sys

    from brain import migrate

    db_path = tmp_path / "crash-mid-rebuild.db"
    _seed_legacy_db(db_path)

    proc = subprocess.run(
        [sys.executable, "-c", _CRASH_CHILD, str(db_path)],
        cwd=str(Path(migrate.__file__).parent.parent),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 9, (proc.stdout, proc.stderr)

    conn = sqlite3.connect(db_path)
    tables = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name LIKE 'categorization_%'"
        )
    }
    assert tables == {
        "categorization_jobs",
        "categorization_attempts",
        "categorization_provider_state",
    }, tables
    assert conn.execute("SELECT COUNT(*) FROM categorization_jobs").fetchone()[0] == 1
    assert (
        conn.execute("SELECT COUNT(*) FROM categorization_attempts").fetchone()[0]
        == 1
    )
    # Still the legacy CHECK: the interrupted rebuild left nothing behind.
    ddl = conn.execute(
        "SELECT sql FROM sqlite_master WHERE name='categorization_jobs'"
    ).fetchone()[0]
    assert "superseded" not in ddl
    conn.close()

    # Recovery: a normal run completes the upgrade with rows preserved.
    migrate.DB_PATH = db_path
    migrate.init_schema()
    conn = sqlite3.connect(db_path)
    ddl = conn.execute(
        "SELECT sql FROM sqlite_master WHERE name='categorization_jobs'"
    ).fetchone()[0]
    assert "superseded" in ddl
    assert conn.execute("SELECT COUNT(*) FROM categorization_jobs").fetchone()[0] == 1
    assert (
        conn.execute("SELECT COUNT(*) FROM categorization_attempts").fetchone()[0]
        == 1
    )
    conn.execute("UPDATE categorization_jobs SET status='superseded' WHERE id=41")
    conn.commit()
    conn.close()


def test_hybrid_migration_populated_db_twice_preserves_baselines(tmp_path):
    from brain import migrate

    conn = sqlite3.connect(tmp_path / "hybrid.db")
    conn.executescript("CREATE TABLE notes (id TEXT PRIMARY KEY, category TEXT);")
    conn.executescript(_OLD_QUEUE_DDL)
    # Old jobs were enqueued unsorted, even when the note is now curated.
    conn.execute("INSERT INTO notes VALUES ('curated', 'lesson')")
    conn.execute("INSERT INTO categorization_jobs (note_id,content_hash,status,created_at,updated_at) VALUES ('curated','hash','pending','old','old')")
    conn.execute("INSERT INTO categorization_attempts (job_id,attempt_no,status,started_at) VALUES (1,1,'failed','old')")
    conn.commit()
    migrate._ensure_categorization_tables(conn)
    conn.commit()
    assert conn.execute("SELECT baseline_category FROM categorization_jobs").fetchone() == ("unsorted",)
    conn.execute("INSERT INTO categorization_jobs (note_id,content_hash,baseline_category,status,created_at,updated_at,last_attempt_no) VALUES ('curated','hybrid','lesson','kept_legacy','new','new',1)")
    conn.execute("INSERT INTO categorization_attempts (job_id,attempt_no,status,started_at) VALUES (2,1,'kept_legacy','new')")
    conn.commit()
    before = [conn.execute(f"SELECT * FROM {table}").fetchall() for table in ("notes", "categorization_jobs", "categorization_attempts")]
    migrate._ensure_categorization_tables(conn)
    conn.commit()
    assert [conn.execute(f"SELECT * FROM {table}").fetchall() for table in ("notes", "categorization_jobs", "categorization_attempts")] == before
    assert migrate._categorization_schema_gaps(conn) == []
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    conn.close()
