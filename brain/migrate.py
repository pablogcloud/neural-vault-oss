# brain/migrate.py
"""Migrate existing vault data into 3.0 schema."""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from brain.config import DB_PATH, NOTES_DIR, VAULT_DIR


def init_schema():
    """Create all tables from schema.sql."""
    Path(DB_PATH).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    # Load sqlite-vec extension
    conn.enable_load_extension(True)
    has_vec = False
    try:
        import sqlite_vec
        sqlite_vec.load(conn)
        has_vec = True
    except Exception as e:
        print("WARNING: sqlite-vec not available (%s) -- vector search disabled" % e)
    # Create core tables. Skip the portal index here. An older notes table
    # does not have portal_source_ref yet, and CREATE INDEX aborts the
    # whole script. ensure_portal_schema adds the column, then the index.
    schema = (Path(__file__).parent / "schema.sql").read_text()
    schema = "\n".join(
        line for line in schema.splitlines()
        if "idx_notes_portal_source" not in line
    )
    conn.executescript(schema)
    # sqlite-vec 0.1.1 requires a primary key for a text note ID. Create the
    # v2 index alongside legacy tables so existing data remains recoverable.
    if has_vec:
        try:
            conn.execute(
                """CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks_v2 USING vec0(
                    note_id TEXT primary key,
                    embedding FLOAT[384]
                )"""
            )
            print("vec_chunks_v2 table ready")
        except Exception as e:
            print("WARNING: vec_chunks_v2 creation failed (%s)" % e)

    # === phase1-batch-c patterns lifecycle columns ===
    # 2026-05-15: idempotently add origin + status columns to patterns table.
    # Existing rows keep DEFAULTs ('unknown', 'active') so worker callers and
    # historical patterns remain valid.
    try:
        _existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(patterns)").fetchall()}
        if "origin" not in _existing_cols:
            conn.execute("ALTER TABLE patterns ADD COLUMN origin TEXT DEFAULT 'unknown'")
            print("  added patterns.origin column")
        if "status" not in _existing_cols:
            conn.execute("ALTER TABLE patterns ADD COLUMN status TEXT DEFAULT 'active'")
            print("  added patterns.status column")
        conn.commit()
    except Exception as _e:
        print("WARNING: patterns lifecycle migration failed (%s)" % _e)
    # === end phase1-batch-c patterns lifecycle columns ===

    # === ingest_queue event timestamps (2026-08-06) ===
    # ingest_queue.created_at is the ENQUEUE time and therefore cannot date a
    # state transition. Replaying historical artifacts re-queues rows whose
    # created_at is months old, so a row claimed seconds ago by a HEALTHY
    # worker read as stuck for 1973h, and a failure occurring today on an old
    # row fell outside a "recent failures" window measured from created_at.
    # Nullable, no default: NULL means "this transition predates the column",
    # and the readers require NOT NULL rather than falling back to created_at
    # (that fallback is the bug). Reversible via ALTER TABLE ... DROP COLUMN.
    try:
        _iq_cols = {r[1] for r in conn.execute("PRAGMA table_info(ingest_queue)").fetchall()}
        for _col in ("processing_started_at", "failed_at"):
            if _col not in _iq_cols:
                conn.execute(f"ALTER TABLE ingest_queue ADD COLUMN {_col} TEXT")
                print(f"  added ingest_queue.{_col} column")
        # BACKFILL so no undated rows survive the migration. Without this,
        # every pre-existing 'failed' row is permanently undatable, and the
        # health check counts undated failures with no time window — so a
        # single months-old failure would latch a quiet, healthy vault into
        # reporting "stalled" forever, with no way to clear it short of
        # editing the database. That is the mirror image of the blind spot
        # the column was added to close.
        #
        # created_at is a best-effort stand-in here and ONLY here: for a row
        # that already reached a terminal state, enqueue time is a lower
        # bound on when it got there, and being old is exactly what makes it
        # fall outside every recent window. Going forward the worker stamps
        # the real transition times.
        _bf_failed = conn.execute(
            "UPDATE ingest_queue SET failed_at = created_at "
            "WHERE status = 'failed' AND failed_at IS NULL"
        ).rowcount
        _bf_proc = conn.execute(
            "UPDATE ingest_queue SET processing_started_at = created_at "
            "WHERE status = 'processing' AND processing_started_at IS NULL"
        ).rowcount
        if _bf_failed or _bf_proc:
            print(f"  backfilled {_bf_failed} failed_at, {_bf_proc} processing_started_at")
        conn.commit()
    except Exception as _e:
        print("WARNING: ingest_queue timestamp migration failed (%s)" % _e)
    # VERIFY, and fail loudly on a PARTIAL migration. The ALTERs are separate
    # statements: the first can succeed and the second hit SQLITE_BUSY against
    # the concurrently-writing host worker. Printing a warning and continuing
    # would leave the worker's failure-path UPDATE referencing a column that
    # does not exist — so the write marking a job 'failed' would itself throw,
    # stranding the row in 'processing' while /health still answered 200. A
    # half-migrated schema is not a warning; it is a broken database.
    _iq_cols = {r[1] for r in conn.execute("PRAGMA table_info(ingest_queue)").fetchall()}
    _missing = {"processing_started_at", "failed_at"} - _iq_cols
    if _missing:
        raise RuntimeError(
            f"ingest_queue migration INCOMPLETE — missing {sorted(_missing)}. "
            f"Refusing to start on a half-migrated schema: the worker's "
            f"status writes would fail and strand rows mid-flight. Re-run "
            f"init_schema() with the ingest worker stopped."
        )
    # === end ingest_queue event timestamps ===

    # === toolbox pack columns (additive, nullable) ===
    # Idempotent PRAGMA + ALTER ADD COLUMN, same pattern as patterns.origin.
    # Existing rows stay NULL. Never backfill notes. Scanner may set pack on
    # toolbox rows only.
    try:
        _ensure_toolbox_pack_columns(conn)
        conn.commit()
    except Exception as _e:
        print("WARNING: toolbox pack columns migration failed (%s)" % _e)
    _tb_cols = {r[1] for r in conn.execute("PRAGMA table_info(toolbox)").fetchall()}
    _tb_missing = {"pack", "repos", "when_task"} - _tb_cols
    if _tb_missing:
        raise RuntimeError(
            f"toolbox pack migration INCOMPLETE — missing {sorted(_tb_missing)}. "
            f"Refusing to start on a half-migrated schema."
        )
    # === end toolbox pack columns ===

    # === notes agent-metadata columns (2026-07-05) ===
    # Idempotently add provenance / source_url / valid_until to notes so
    # /ingest/classified can persist agent-contribution metadata that was
    # previously accepted and dropped. Nullable, no default: absence reads as
    # NULL and the read path falls back to the legacy tag/body workaround.
    # Reversible: `ALTER TABLE notes DROP COLUMN <name>` (SQLite 3.35+).
    try:
        _note_cols = {r[1] for r in conn.execute("PRAGMA table_info(notes)").fetchall()}
        for _col in ("provenance", "source_url", "valid_until", "retracted_at", "retract_reason"):
            if _col not in _note_cols:
                conn.execute(f"ALTER TABLE notes ADD COLUMN {_col} TEXT")
                print(f"  added notes.{_col} column")
                _note_cols.add(_col)
        conn.commit()
    except Exception as _e:
        print("WARNING: notes metadata migration failed (%s)" % _e)
    # === end notes agent-metadata columns ===

    # === VX valid_until column backfill (one-time, atomic) ===
    # Fold valid_until: tags into the column (earliest wins; malformed ->
    # expired sentinel; blank -> NULL) exactly once, under the
    # schema_migrations marker. Any failure rolls back, writes no marker,
    # and refuses startup — never swallow and continue.
    from brain.valid_until_backfill import run_valid_until_migration

    _vx_changed = run_valid_until_migration(conn)
    if _vx_changed:
        print(f"  VX backfill: valid_until updated on {_vx_changed} notes")
    # === end VX valid_until column backfill ===

    # === portal identity columns + revocation ledger ===
    # Dedicated columns, not tags. Backfill generation 1 from
    # source_ref:pm-knowledge:<uuid> tags. A half-migrated schema cannot
    # enforce veto, so a missing column or ledger refuses startup.
    try:
        from brain.portal_contract import ensure_portal_schema

        _portal_filled = ensure_portal_schema(conn)
        conn.commit()
        if _portal_filled:
            print(f"  backfilled portal identity on {_portal_filled} notes")
    except Exception as _e:
        print("WARNING: portal identity migration failed (%s)" % _e)
    _note_cols = {r[1] for r in conn.execute("PRAGMA table_info(notes)").fetchall()}
    _portal_missing = {"portal_source_ref", "portal_generation"} - _note_cols
    _ledger = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='portal_revocations'"
    ).fetchone()
    if _portal_missing or not _ledger:
        raise RuntimeError(
            "portal identity migration INCOMPLETE — "
            f"missing columns {sorted(_portal_missing)}, ledger={bool(_ledger)}. "
            "Refusing to start without the revocation ledger."
        )
    # === end portal identity columns + revocation ledger ===

    # === orphan_guard provenance (2026-07-25) ===
    # Insert-time orphan edges use provenance='orphan_guard'. Repo schema.sql
    # now allows it; production historically has NO provenance CHECK at all
    # (plain TEXT), so a blind table rebuild would be wasteful and riskier
    # than needed. Detect: if the table has a provenance CHECK that already
    # lists orphan_guard → no-op; if there is no provenance CHECK → no-op
    # (production-like, free TEXT already accepts the value); only rebuild
    # when a CHECK exists and omits orphan_guard. Never drops data.
    try:
        _migrate_orphan_guard_provenance(conn)
        conn.commit()
    except Exception as _e:
        print("WARNING: orphan_guard provenance migration failed (%s)" % _e)
    # === end orphan_guard provenance ===

    # === continuation_access_log (2026-08-28) ===
    # Metadata-only audit for bounded continuation status/query. Fresh
    # installs get the table from schema.sql; this block is idempotent for
    # older DBs that already ran init_schema before the table existed.
    try:
        _ensure_continuation_access_log(conn)
        conn.commit()
    except Exception as _e:
        print("WARNING: continuation_access_log migration failed (%s)" % _e)
    _cal = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='continuation_access_log'"
    ).fetchone()
    if not _cal:
        raise RuntimeError(
            "continuation_access_log migration INCOMPLETE — table missing. "
            "Refusing to start without the continuation access audit table."
        )
    # === end continuation_access_log ===

    # === company agent_profiles ===
    # Idempotent on personal and company databases. Does not seed keys.
    try:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS agent_profiles (
                id TEXT PRIMARY KEY,
                slug TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL,
                employee_email TEXT,
                surface TEXT NOT NULL,
                api_key_hash TEXT NOT NULL UNIQUE,
                key_prefix TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )"""
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_agent_profiles_hash ON agent_profiles(api_key_hash)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_agent_profiles_active ON agent_profiles(active)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_notes_provenance ON notes(provenance)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sessions_source_ended ON sessions(source, ended_at)"
        )
        conn.commit()
        print("  agent_profiles table ready")
    except Exception as _e:
        print("WARNING: agent_profiles migration failed (%s)" % _e)
    # === end company agent_profiles ===

    # === async categorization queue (2026-09-19) ===
    # Fresh databases receive these tables from schema.sql. Keep an explicit,
    # idempotent branch here as well so an existing live database is upgraded
    # and verified before a host-side worker is allowed to claim jobs.
    try:
        _ensure_categorization_tables(conn)
        conn.commit()
    except Exception as _e:
        print("WARNING: categorization queue migration failed (%s)" % _e)
    _categorization_gaps = _categorization_schema_gaps(conn)
    if _categorization_gaps:
        raise RuntimeError(
            "categorization queue migration INCOMPLETE — "
            + "; ".join(_categorization_gaps)
            + ". Refusing to start without a durable categorization queue."
        )
    # === end async categorization queue ===

    # === ideal agent memory tables & freshness columns ===
    # Additive, idempotent migration for live databases: freshness columns on
    # notes plus note_outcomes, recall_ledger, playbooks, and stuck_events.
    try:
        _ensure_ideal_memory_schema(conn)
        conn.commit()
    except Exception as _e:
        print("WARNING: ideal agent memory migration failed (%s)" % _e)
    _ideal_gaps = _ideal_memory_schema_gaps(conn)
    if _ideal_gaps:
        raise RuntimeError(
            "ideal agent memory migration INCOMPLETE — "
            + "; ".join(_ideal_gaps)
            + ". Refusing to start on a half-migrated schema."
        )
    # === end ideal agent memory tables & freshness columns ===

    conn.close()
    print("Schema initialized at %s" % DB_PATH)


def _ensure_toolbox_pack_columns(conn: sqlite3.Connection) -> None:
    """Idempotent nullable ALTER for toolbox.pack / repos / when_task."""
    existing = {r[1] for r in conn.execute("PRAGMA table_info(toolbox)").fetchall()}
    if not existing:
        return
    for col in ("pack", "repos", "when_task"):
        if col not in existing:
            conn.execute(f"ALTER TABLE toolbox ADD COLUMN {col} TEXT")
            print(f"  added toolbox.{col} column")


def _ensure_ideal_memory_schema(conn: sqlite3.Connection) -> None:
    """Idempotent additive migration for freshness, outcomes, ledger, playbooks, and stuck events."""
    note_cols = {r[1] for r in conn.execute("PRAGMA table_info(notes)").fetchall()}
    if note_cols:
        for col, ddl in (
            ("last_confirmed_at", "TEXT"),
            ("stale_after_days", "INTEGER"),
            ("watched_paths", "TEXT DEFAULT '[]'"),
            ("refresh_required", "INTEGER NOT NULL DEFAULT 0"),
            ("review_status", "TEXT NOT NULL DEFAULT 'approved'"),
            ("reviewed_at", "TEXT"),
            ("reviewed_by", "TEXT"),
        ):
            if col not in note_cols:
                conn.execute(f"ALTER TABLE notes ADD COLUMN {col} {ddl}")
                print(f"  added notes.{col} column")
                note_cols.add(col)
        conn.execute(
            """CREATE INDEX IF NOT EXISTS idx_notes_failed_path_updated
               ON notes(updated_at DESC)
               WHERE category = 'failed-path' OR tags LIKE '%failed-path%'"""
        )
        if "retracted_at" in note_cols:
            conn.execute(
                """CREATE INDEX IF NOT EXISTS idx_notes_active_cat_updated
                   ON notes(category, updated_at DESC)
                   WHERE retracted_at IS NULL"""
            )
        if {"review_status", "retracted_at"} <= note_cols:
            conn.execute(
                """CREATE INDEX IF NOT EXISTS idx_notes_review_pending
                   ON notes(created_at DESC)
                   WHERE review_status = 'pending' AND retracted_at IS NULL"""
            )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS pending_lesson_rules (
            note_id TEXT PRIMARY KEY REFERENCES notes(id),
            description TEXT NOT NULL,
            evidence TEXT NOT NULL DEFAULT '[]',
            confidence REAL NOT NULL DEFAULT 0.7,
            origin TEXT NOT NULL DEFAULT 'lesson_rule_user',
            created_at TEXT NOT NULL
        )"""
    )
    link_cols = {r[1] for r in conn.execute("PRAGMA table_info(links)").fetchall()}
    if {"relation", "source_id", "target_id"} <= link_cols:
        conn.execute(
            """CREATE INDEX IF NOT EXISTS idx_links_relation
               ON links(relation, source_id, target_id)"""
        )

    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS note_outcomes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_type TEXT NOT NULL DEFAULT 'note'
                CHECK (item_type IN ('note', 'lesson', 'playbook', 'toolbox')),
            item_id TEXT NOT NULL,
            session_id TEXT,
            recall_event_id INTEGER,
            agent_id TEXT NOT NULL DEFAULT 'unknown',
            helped INTEGER NOT NULL CHECK (helped IN (0, 1)),
            reason TEXT,
            tokens_saved_est INTEGER DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_outcomes_item
            ON note_outcomes(item_type, item_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_outcomes_session
            ON note_outcomes(session_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_outcomes_agent
            ON note_outcomes(item_type, item_id, agent_id);

        CREATE TABLE IF NOT EXISTS recall_ledger (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            caller_source TEXT NOT NULL DEFAULT 'unknown',
            trigger_kind TEXT NOT NULL DEFAULT 'search'
                CHECK (trigger_kind IN (
                    'search', 'search_v2', 'playbook_match', 'stuck_rescue',
                    'session_start', 'context_resolve'
                )),
            query TEXT NOT NULL,
            matched_ids TEXT NOT NULL DEFAULT '[]',
            result_count INTEGER NOT NULL DEFAULT 0,
            no_match INTEGER NOT NULL DEFAULT 0 CHECK (no_match IN (0, 1)),
            no_match_reason TEXT,
            top_raw_vec_sim REAL,
            top_raw_bm25 REAL,
            latency_ms REAL DEFAULT 0.0,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_recall_ledger_session
            ON recall_ledger(session_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_recall_ledger_created
            ON recall_ledger(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_recall_ledger_no_match
            ON recall_ledger(no_match, created_at DESC);

        CREATE TABLE IF NOT EXISTS playbooks (
            slug TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            domain TEXT NOT NULL DEFAULT 'general',
            trigger_keywords TEXT NOT NULL DEFAULT '[]',
            trigger_globs TEXT NOT NULL DEFAULT '[]',
            trigger_regex TEXT,
            steps_json TEXT NOT NULL DEFAULT '[]',
            checks_json TEXT NOT NULL DEFAULT '[]',
            reasoning TEXT NOT NULL DEFAULT '',
            watched_paths TEXT NOT NULL DEFAULT '[]',
            status TEXT NOT NULL DEFAULT 'draft'
                CHECK (status IN ('draft', 'approved', 'deprecated')),
            author TEXT NOT NULL DEFAULT 'unknown',
            approved_by TEXT,
            approved_at TEXT,
            stale_after_days INTEGER NOT NULL DEFAULT 90,
            last_confirmed_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_playbooks_status ON playbooks(status, domain);

        CREATE TABLE IF NOT EXISTS stuck_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            caller_source TEXT NOT NULL DEFAULT 'unknown',
            signature TEXT NOT NULL,
            reason TEXT NOT NULL,
            matched_playbook_slugs TEXT NOT NULL DEFAULT '[]',
            matched_note_ids TEXT NOT NULL DEFAULT '[]',
            rescued INTEGER NOT NULL DEFAULT 0 CHECK (rescued IN (0, 1)),
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_stuck_events_session
            ON stuck_events(session_id, created_at DESC);
        """
    )


def _ideal_memory_schema_gaps(conn: sqlite3.Connection) -> list[str]:
    """Return missing columns or tables required by the ideal agent memory layer."""
    gaps: list[str] = []
    note_cols = {r[1] for r in conn.execute("PRAGMA table_info(notes)").fetchall()}
    required_note_cols = {
        "last_confirmed_at",
        "stale_after_days",
        "watched_paths",
        "refresh_required",
    }
    missing_cols = sorted(required_note_cols - note_cols)
    if missing_cols:
        gaps.append(f"notes missing {missing_cols}")
    existing_tables = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    for tbl in ("note_outcomes", "recall_ledger", "playbooks", "stuck_events"):
        if tbl not in existing_tables:
            gaps.append(f"table {tbl} missing")
    return gaps


def _ensure_continuation_access_log(conn: sqlite3.Connection) -> None:
    """Idempotently create continuation_access_log + index."""
    conn.execute(
        """CREATE TABLE IF NOT EXISTS continuation_access_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            accessed_at TEXT NOT NULL,
            operation TEXT NOT NULL CHECK (operation IN ('status', 'query')),
            caller_source TEXT NOT NULL,
            requested_limit INTEGER,
            returned_count INTEGER,
            health TEXT NOT NULL
        )"""
    )
    conn.execute(
        """CREATE INDEX IF NOT EXISTS idx_continuation_access_at
           ON continuation_access_log(accessed_at DESC)"""
    )
    print("  continuation_access_log table ready")


def _ensure_categorization_tables(conn: sqlite3.Connection) -> None:
    """Idempotently create the versioned categorization queue and indexes."""
    _recover_categorization_staging(conn)
    _create_categorization_jobs_table(
        conn, "categorization_jobs", if_not_exists=True
    )
    _create_categorization_attempts_table(
        conn,
        "categorization_attempts",
        job_table="categorization_jobs",
        if_not_exists=True,
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS categorization_provider_state (
            provider TEXT PRIMARY KEY,
            not_before TEXT,
            updated_at TEXT NOT NULL
        )"""
    )
    job_columns = {
        row[1] for row in conn.execute("PRAGMA table_info(categorization_jobs)")
    }
    if job_columns and "baseline_category" not in job_columns:
        # Pre-hybrid jobs were enqueued unsorted. Adopting a current curated
        # category as their baseline would incorrectly re-enable them.
        conn.execute(
            "ALTER TABLE categorization_jobs "
            "ADD COLUMN baseline_category TEXT NOT NULL DEFAULT 'unsorted'"
        )
        print("  added categorization_jobs.baseline_category column")
    if job_columns and "next_eligible_at" not in job_columns:
        conn.execute(
            "ALTER TABLE categorization_jobs ADD COLUMN next_eligible_at TEXT"
        )
        print("  added categorization_jobs.next_eligible_at column")
    if job_columns and "last_attempt_no" not in job_columns:
        conn.execute(
            "ALTER TABLE categorization_jobs "
            "ADD COLUMN last_attempt_no INTEGER NOT NULL DEFAULT 0"
        )
        print("  added categorization_jobs.last_attempt_no column")
    conn.execute(
        """UPDATE categorization_jobs
              SET last_attempt_no = MAX(
                  last_attempt_no,
                  COALESCE((
                      SELECT MAX(ca.attempt_no)
                        FROM categorization_attempts ca
                       WHERE ca.job_id = categorization_jobs.id
                         AND ca.attempt_no > 0
                  ), 0)
              )"""
    )
    if any(
        _categorization_check_needs_rebuild(_table_ddl(conn, table))
        for table in ("categorization_jobs", "categorization_attempts")
    ):
        _rebuild_categorization_tables(conn)

    conn.execute(
        """CREATE INDEX IF NOT EXISTS idx_categorization_status
           ON categorization_jobs(status, created_at)"""
    )
    conn.execute(
        """CREATE INDEX IF NOT EXISTS idx_categorization_note
           ON categorization_jobs(note_id, updated_at DESC)"""
    )
    conn.execute(
        """CREATE INDEX IF NOT EXISTS idx_categorization_eligible
           ON categorization_jobs(status, next_eligible_at, created_at)"""
    )
    conn.execute(
        """CREATE INDEX IF NOT EXISTS idx_categorization_attempt_job
           ON categorization_attempts(job_id, attempt_no DESC)"""
    )
    print("  categorization queue tables ready")


def _recover_categorization_staging(conn: sqlite3.Connection) -> None:
    """Recover a `*_cq_new` staging table orphaned by an interrupted rebuild.

    Must run BEFORE any `CREATE TABLE IF NOT EXISTS` for the live tables --
    otherwise a missing live table gets silently (re)created empty and the
    rows sitting in staging are lost forever. Handles jobs before attempts so
    a renamed live jobs table exists before attempts is reattached to it.
    """
    for live, staging in (
        ("categorization_jobs", "categorization_jobs_cq_new"),
        ("categorization_attempts", "categorization_attempts_cq_new"),
    ):
        if _table_ddl(conn, staging) is None:
            continue
        staging_rows = conn.execute(f"SELECT COUNT(*) FROM {staging}").fetchone()[0]
        if staging_rows == 0:
            # Nothing to recover -- a rebuild that crashed before ever
            # copying rows. Drop it so the normal create/rebuild path below
            # doesn't trip over "table already exists".
            conn.execute(f"DROP TABLE {staging}")
            conn.commit()
            continue

        live_exists = _table_ddl(conn, live) is not None
        live_rows = (
            conn.execute(f"SELECT COUNT(*) FROM {live}").fetchone()[0]
            if live_exists else 0
        )
        if live_exists and live_rows > 0:
            raise RuntimeError(
                f"categorization migration recovery: found both {live} "
                f"({live_rows} row(s)) and orphaned staging table {staging} "
                f"({staging_rows} row(s)) holding data. Refusing to silently "
                "choose one -- reconcile the two tables by hand, drop "
                f"whichever is stale, then restart."
            )

        foreign_keys_enabled = bool(
            conn.execute("PRAGMA foreign_keys").fetchone()[0]
        )
        conn.execute("PRAGMA foreign_keys = OFF")
        try:
            conn.execute("BEGIN IMMEDIATE")
            if live_exists:
                conn.execute(f"DROP TABLE {live}")
            conn.execute(f"ALTER TABLE {staging} RENAME TO {live}")
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.execute(
                "PRAGMA foreign_keys = %s"
                % ("ON" if foreign_keys_enabled else "OFF")
            )
        print(
            f"  recovered {staging_rows} row(s) from orphaned {staging} "
            f"into {live}"
        )


def _create_categorization_jobs_table(
    conn: sqlite3.Connection, table: str, *, if_not_exists: bool = False
) -> None:
    """Create a categorization jobs table with the current status CHECK."""
    if table not in {"categorization_jobs", "categorization_jobs_cq_new"}:
        raise ValueError(f"unexpected categorization jobs table: {table}")
    qualifier = "IF NOT EXISTS " if if_not_exists else ""
    conn.execute(
        f"""CREATE TABLE {qualifier}{table} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            note_id TEXT NOT NULL REFERENCES notes(id),
            content_hash TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN (
                    'pending', 'processing', 'completed', 'failed', 'superseded', 'kept_legacy'
                )),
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
            next_eligible_at TEXT,
            last_attempt_no INTEGER NOT NULL DEFAULT 0,
            baseline_category TEXT NOT NULL DEFAULT 'unsorted',
            UNIQUE(note_id, content_hash)
        )"""
    )


def _create_categorization_attempts_table(
    conn: sqlite3.Connection,
    table: str,
    *,
    job_table: str,
    if_not_exists: bool = False,
) -> None:
    """Create a categorization attempts table with the current status CHECK."""
    if table not in {"categorization_attempts", "categorization_attempts_cq_new"}:
        raise ValueError(f"unexpected categorization attempts table: {table}")
    if job_table not in {"categorization_jobs", "categorization_jobs_cq_new"}:
        raise ValueError(f"unexpected categorization jobs reference: {job_table}")
    qualifier = "IF NOT EXISTS " if if_not_exists else ""
    conn.execute(
        f"""CREATE TABLE {qualifier}{table} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id INTEGER NOT NULL REFERENCES {job_table}(id),
            attempt_no INTEGER NOT NULL,
            status TEXT NOT NULL
                CHECK (status IN (
                    'processing', 'completed', 'failed', 'superseded', 'kept_legacy'
                )),
            provider TEXT,
            raw_response TEXT,
            error TEXT,
            started_at TEXT NOT NULL,
            finished_at TEXT,
            UNIQUE(job_id, attempt_no)
        )"""
    )


def _categorization_check_needs_rebuild(ddl: Optional[str]) -> bool:
    """Whether a table has a status CHECK missing a current terminal state."""
    if not ddl:
        return False
    lower = ddl.lower()
    for match in re.finditer(r"\bcheck\s*\(", lower):
        start = lower.find("(", match.start())
        depth = 0
        for position in range(start, len(lower)):
            char = lower[position]
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    clause = lower[start + 1:position]
                    if re.search(r"\bstatus\b", clause):
                        return any(
                            status not in clause
                            for status in ("superseded", "kept_legacy")
                        )
                    break
    return False


def _rebuild_categorization_tables(conn: sqlite3.Connection) -> None:
    """Rebuild both queue tables so their status CHECKs allow supersession."""
    index_sql = [
        row[0]
        for row in conn.execute(
            """SELECT sql FROM sqlite_master
               WHERE type = 'index'
                 AND tbl_name IN ('categorization_jobs', 'categorization_attempts')
                 AND sql IS NOT NULL
               ORDER BY name"""
        ).fetchall()
    ]
    foreign_keys_enabled = bool(conn.execute("PRAGMA foreign_keys").fetchone()[0])
    conn.commit()
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        # Python's sqlite3 module auto-commits DDL statements individually
        # once no explicit transaction is open (CREATE/DROP/RENAME each land
        # on disk as they execute). Without an explicit BEGIN, a process
        # death between DROP and RENAME can durably delete the live table
        # while leaving the rebuilt data stranded in the staging table. An
        # explicit BEGIN IMMEDIATE makes the whole DROP+RENAME sequence one
        # atomic unit: either all of it lands, or none of it does.
        conn.execute("BEGIN IMMEDIATE")
        # Attempts depend on jobs, so remove stale/new dependents first and
        # install the rebuilt parent before the rebuilt child.
        _drop_stale_staging(conn, "categorization_attempts_cq_new")
        _drop_stale_staging(conn, "categorization_jobs_cq_new")
        _create_categorization_jobs_table(conn, "categorization_jobs_cq_new")
        _create_categorization_attempts_table(
            conn,
            "categorization_attempts_cq_new",
            job_table="categorization_jobs_cq_new",
        )
        conn.execute(
            """INSERT INTO categorization_jobs_cq_new
                (id, note_id, content_hash, status, primary_tag, category,
                 secondary_tags, confidence, provider, raw_response, error,
                 attempt_count, created_at, updated_at, processing_started_at,
                 completed_at, next_eligible_at, last_attempt_no, baseline_category)
               SELECT id, note_id, content_hash, status, primary_tag, category,
                      secondary_tags, confidence, provider, raw_response, error,
                      attempt_count, created_at, updated_at,
                      processing_started_at, completed_at, next_eligible_at,
                      last_attempt_no, baseline_category
               FROM categorization_jobs"""
        )
        conn.execute(
            """INSERT INTO categorization_attempts_cq_new
                (id, job_id, attempt_no, status, provider, raw_response, error,
                 started_at, finished_at)
               SELECT id, job_id, attempt_no, status, provider, raw_response,
                      error, started_at, finished_at
               FROM categorization_attempts"""
        )
        conn.execute("DROP TABLE categorization_attempts")
        conn.execute("DROP TABLE categorization_jobs")
        conn.execute(
            "ALTER TABLE categorization_jobs_cq_new RENAME TO categorization_jobs"
        )
        conn.execute(
            "ALTER TABLE categorization_attempts_cq_new "
            "RENAME TO categorization_attempts"
        )
        for statement in index_sql:
            conn.execute(statement)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.execute(
            "PRAGMA foreign_keys = %s" % ("ON" if foreign_keys_enabled else "OFF")
        )


def _categorization_schema_gaps(conn: sqlite3.Connection) -> list[str]:
    """Return missing queue tables, columns, or indexes after migration."""
    required_columns = {
        "categorization_jobs": {
            "id", "note_id", "content_hash", "baseline_category", "status", "primary_tag",
            "category", "secondary_tags", "confidence", "provider",
            "raw_response", "error", "attempt_count", "created_at",
            "updated_at", "processing_started_at", "completed_at",
            "next_eligible_at", "last_attempt_no",
        },
        "categorization_attempts": {
            "id", "job_id", "attempt_no", "status", "provider",
            "raw_response", "error", "started_at", "finished_at",
        },
        "categorization_provider_state": {
            "provider", "not_before", "updated_at",
        },
    }
    gaps: list[str] = []
    for table, required in required_columns.items():
        actual = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if not actual:
            gaps.append(f"missing table {table}")
            continue
        missing = sorted(required - actual)
        if missing:
            gaps.append(f"{table} missing columns {missing}")
        if _categorization_check_needs_rebuild(_table_ddl(conn, table)):
            gaps.append(f"{table} status CHECK missing superseded or kept_legacy")

    required_indexes = {
        "idx_categorization_status",
        "idx_categorization_note",
        "idx_categorization_eligible",
        "idx_categorization_attempt_job",
    }
    actual_indexes = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index'"
        ).fetchall()
    }
    missing_indexes = sorted(required_indexes - actual_indexes)
    if missing_indexes:
        gaps.append(f"missing indexes {missing_indexes}")
    return gaps


def _table_ddl(conn: sqlite3.Connection, table: str) -> Optional[str]:
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    return row[0] if row else None


def _provenance_check_state(ddl: Optional[str]) -> str:
    """Return 'missing' | 'has_orphan_guard' | 'needs_rebuild' for a table DDL."""
    if not ddl:
        return "missing"
    # SQLite stores the CREATE TABLE text; look for a provenance CHECK clause.
    # Production: `provenance TEXT NOT NULL DEFAULT "unknown"` with no CHECK.
    lower = ddl.lower()
    # Find CHECK blocks that mention provenance-ish values, or a CHECK on the
    # provenance column definition. The schema form is:
    #   provenance TEXT ... CHECK (provenance IN (...))
    if "orphan_guard" in lower:
        return "has_orphan_guard"
    # A provenance CHECK is present when the column definition carries CHECK
    # and the allowed list (manual/embedding/…/unknown) appears nearby.
    if "check" in lower and "provenance" in lower and (
        "legacy_pre_p3" in lower or "'manual'" in lower or '"manual"' in lower
    ):
        return "needs_rebuild"
    return "missing"


def _migrate_orphan_guard_provenance(conn: sqlite3.Connection) -> None:
    """Idempotently allow provenance='orphan_guard' on links + links_archive."""
    for table, rebuild in (
        ("links", _rebuild_links_with_orphan_guard),
        ("links_archive", _rebuild_links_archive_with_orphan_guard),
    ):
        ddl = _table_ddl(conn, table)
        if ddl is None:
            # Table not created yet (fresh schema.sql already has orphan_guard).
            continue
        state = _provenance_check_state(ddl)
        if state == "has_orphan_guard":
            print(f"  {table}: provenance CHECK already allows orphan_guard")
            continue
        if state == "missing":
            # Production-like: free TEXT, no CHECK — writes already succeed.
            print(f"  {table}: no provenance CHECK (noop; free TEXT accepts orphan_guard)")
            continue
        print(f"  {table}: rebuilding to add orphan_guard to provenance CHECK")
        try:
            rebuild(conn)
        finally:
            # The rebuild turns foreign_keys OFF; restore it even if it raised,
            # so a failed migration can't leave FK enforcement disabled on a
            # connection the caller goes on to use.
            conn.execute("PRAGMA foreign_keys = ON")
        print(f"  {table}: provenance CHECK now includes orphan_guard")


def _drop_stale_staging(conn: sqlite3.Connection, staging: str) -> None:
    """Clear a leftover staging table from a previously-interrupted rebuild.

    `CREATE TABLE` auto-commits under sqlite3's legacy isolation handling, so a
    crash between the CREATE and the final commit leaves an empty `*_og_new`
    behind and every later attempt dies on "table already exists" -- which
    init_schema swallows as a warning, bricking the migration permanently.
    Dropping first makes the rebuild re-entrant.
    """
    conn.execute(f"DROP TABLE IF EXISTS {staging}")


def _rebuild_links_with_orphan_guard(conn: sqlite3.Connection) -> None:
    """Table-rebuild to extend the provenance CHECK. Preserves all rows."""
    conn.execute("PRAGMA foreign_keys = OFF")
    _drop_stale_staging(conn, "links_og_new")
    conn.execute(
        """CREATE TABLE links_og_new (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id TEXT NOT NULL,
            target_id TEXT NOT NULL,
            relation TEXT NOT NULL DEFAULT 'related_to'
                CHECK (relation IN (
                    'related_to', 'cites', 'derives_from', 'contradicts',
                    'supports', 'refines', 'precedes', 'similar_to',
                    'co_occurs', 'personality_link'
                )),
            base_strength REAL NOT NULL DEFAULT 0.5,
            reinforcement REAL NOT NULL DEFAULT 0.0,
            effective_strength REAL NOT NULL DEFAULT 0.5,
            decay_factor REAL NOT NULL DEFAULT 1.0,
            traversal_count INTEGER NOT NULL DEFAULT 0,
            last_traversed TEXT,
            created_at TEXT NOT NULL,
            provenance TEXT NOT NULL DEFAULT 'unknown'
                CHECK (provenance IN (
                    'manual', 'embedding', 'hebbian', 'lint',
                    'co_occurrence', 'personality', 'domain_cohesion',
                    'wikilink', 'legacy_pre_p3', 'unknown', 'orphan_guard'
                )),
            evidence_json TEXT NOT NULL DEFAULT '{}',
            created_by_run_id TEXT,
            UNIQUE(source_id, target_id, relation)
        )"""
    )
    conn.execute(
        """INSERT INTO links_og_new
            (id, source_id, target_id, relation, base_strength, reinforcement,
             effective_strength, decay_factor, traversal_count, last_traversed,
             created_at, provenance, evidence_json, created_by_run_id)
           SELECT id, source_id, target_id, relation, base_strength, reinforcement,
                  effective_strength, decay_factor, traversal_count, last_traversed,
                  created_at, provenance, evidence_json, created_by_run_id
           FROM links"""
    )
    conn.execute("DROP TABLE links")
    conn.execute("ALTER TABLE links_og_new RENAME TO links")
    for stmt in (
        "CREATE INDEX IF NOT EXISTS idx_links_source ON links(source_id)",
        "CREATE INDEX IF NOT EXISTS idx_links_target ON links(target_id)",
        "CREATE INDEX IF NOT EXISTS idx_links_effective ON links(effective_strength DESC)",
        "CREATE INDEX IF NOT EXISTS idx_links_source_strength ON links(source_id, effective_strength DESC)",
        "CREATE INDEX IF NOT EXISTS idx_links_target_strength ON links(target_id, effective_strength DESC)",
        "CREATE INDEX IF NOT EXISTS idx_links_prune ON links(effective_strength, traversal_count, created_at)",
        "CREATE INDEX IF NOT EXISTS idx_links_run_id ON links(created_by_run_id) WHERE created_by_run_id IS NOT NULL",
    ):
        conn.execute(stmt)
    conn.execute("PRAGMA foreign_keys = ON")


def _rebuild_links_archive_with_orphan_guard(conn: sqlite3.Connection) -> None:
    """Table-rebuild for links_archive provenance CHECK. Preserves all rows."""
    conn.execute("PRAGMA foreign_keys = OFF")
    _drop_stale_staging(conn, "links_archive_og_new")
    conn.execute(
        """CREATE TABLE links_archive_og_new (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id TEXT NOT NULL,
            target_id TEXT NOT NULL,
            relation TEXT NOT NULL DEFAULT 'related_to'
                CHECK (relation IN (
                    'related_to', 'cites', 'derives_from', 'contradicts',
                    'supports', 'refines', 'precedes', 'similar_to',
                    'co_occurs', 'personality_link'
                )),
            base_strength REAL NOT NULL DEFAULT 0.5,
            reinforcement REAL NOT NULL DEFAULT 0.0,
            effective_strength REAL NOT NULL DEFAULT 0.5,
            decay_factor REAL NOT NULL DEFAULT 1.0,
            traversal_count INTEGER NOT NULL DEFAULT 0,
            last_traversed TEXT,
            created_at TEXT NOT NULL,
            provenance TEXT NOT NULL DEFAULT 'unknown'
                CHECK (provenance IN (
                    'manual', 'embedding', 'hebbian', 'lint',
                    'co_occurrence', 'personality', 'domain_cohesion',
                    'wikilink', 'legacy_pre_p3', 'unknown', 'orphan_guard'
                )),
            evidence_json TEXT NOT NULL DEFAULT '{}',
            created_by_run_id TEXT,
            archived_at TEXT NOT NULL,
            archive_reason TEXT NOT NULL,
            UNIQUE(source_id, target_id, relation)
        )"""
    )
    conn.execute(
        """INSERT INTO links_archive_og_new
            (id, source_id, target_id, relation, base_strength, reinforcement,
             effective_strength, decay_factor, traversal_count, last_traversed,
             created_at, provenance, evidence_json, created_by_run_id,
             archived_at, archive_reason)
           SELECT id, source_id, target_id, relation, base_strength, reinforcement,
                  effective_strength, decay_factor, traversal_count, last_traversed,
                  created_at, provenance, evidence_json, created_by_run_id,
                  archived_at, archive_reason
           FROM links_archive"""
    )
    conn.execute("DROP TABLE links_archive")
    conn.execute("ALTER TABLE links_archive_og_new RENAME TO links_archive")
    for stmt in (
        "CREATE INDEX IF NOT EXISTS idx_archive_source ON links_archive(source_id)",
        "CREATE INDEX IF NOT EXISTS idx_archive_target ON links_archive(target_id)",
        "CREATE INDEX IF NOT EXISTS idx_archive_reason ON links_archive(archive_reason)",
    ):
        conn.execute(stmt)
    conn.execute("PRAGMA foreign_keys = ON")


def parse_frontmatter(content: str) -> tuple:
    """Parse YAML frontmatter from note content. Returns (meta_dict, body_str)."""
    if not content.startswith("---"):
        return {}, content
    end = content.find("---", 3)
    if end == -1:
        return {}, content
    fm_text = content[3:end].strip()
    body = content[end + 3:].strip()
    meta = {}
    for line in fm_text.split("\n"):
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, body


def migrate_notes():
    """Import all existing markdown notes into the notes table."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    now = datetime.now(timezone.utc).isoformat()
    count = 0

    for md_file in NOTES_DIR.rglob("*.md"):
        content = md_file.read_text(errors="ignore")
        meta, body = parse_frontmatter(content)
        note_id = md_file.stem
        title = meta.get("title", note_id.replace("_", " ").title())
        category = meta.get("category", md_file.parent.name or "general")
        tags = meta.get("tags", "[]")
        if not tags.startswith("["):
            tags = json.dumps([t.strip() for t in tags.split(",")])
        strength = float(meta.get("strength", "4.0"))

        try:
            # Legacy markdown import: malformed legacy expiry maps to
            # the expired sentinel (VX2.2 list), never fail-open.
            from brain.note_visibility import EXPIRED_SENTINEL
            from brain.valid_until_backfill import column_value_for_tags

            try:
                _legacy_vu = column_value_for_tags(tags)
            except ValueError:
                _legacy_vu = EXPIRED_SENTINEL
            conn.execute(
                """INSERT OR IGNORE INTO notes (id, title, category, body, tags, strength, created_at, updated_at, valid_until)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (note_id, title, category, body, tags, strength, now, now,
                 _legacy_vu)
            )
            # Full-text search
            conn.execute(
                "INSERT OR IGNORE INTO chunks (note_id, content) VALUES (?, ?)",
                (note_id, "%s\n%s" % (title, body))
            )
            count += 1
        except Exception as e:
            print("  Skip %s: %s" % (note_id, e))

    conn.commit()
    conn.close()
    print("Migrated %d notes" % count)


def migrate_links():
    """Convert existing wikilinks to synaptic links."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    now = datetime.now(timezone.utc).isoformat()
    count = 0

    # Get all notes
    notes = {r[0]: r[1] for r in conn.execute("SELECT id, body FROM notes").fetchall()}

    for note_id, body in notes.items():
        # Extract [[wikilinks]]
        targets = re.findall(r'\[\[([^\]]+)\]\]', body)
        for target_id in targets:
            if target_id in notes:
                try:
                    # P3: legacy 'references' label maps to canonical 'cites';
                    # provenance flags this row as a wikilink import for tier_worker.
                    conn.execute(
                        """INSERT OR IGNORE INTO links
                           (source_id, target_id, relation, base_strength, reinforcement,
                            effective_strength, decay_factor, traversal_count, created_at,
                            provenance, evidence_json)
                           VALUES (?, ?, 'cites', 0.5, 0.0, 0.5, 1.0, 0, ?,
                                   'wikilink', '{}')""",
                        (note_id, target_id, now)
                    )
                    count += 1
                except Exception:
                    pass

    conn.commit()
    conn.close()
    print("Migrated %d links" % count)


def migrate_paths():
    """Import existing paths from JSON state."""
    paths_file = VAULT_DIR / ".state" / "paths.json"
    if not paths_file.exists():
        print("No paths to migrate")
        return

    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    now = datetime.now(timezone.utc).isoformat()
    data = json.loads(paths_file.read_text())
    count = 0

    for name, info in data.items():
        note_ids = json.dumps(info.get("note_ids", []))
        query = info.get("search_query", "")
        recall_count = info.get("recall_count", 0)
        conn.execute(
            """INSERT OR IGNORE INTO paths (name, note_ids, search_query, recall_count, created_at, last_recalled)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (name, note_ids, query, recall_count, now, now)
        )
        count += 1

    conn.commit()
    conn.close()
    print("Migrated %d paths" % count)


if __name__ == "__main__":
    print("=== Neural Vault 3.0 Migration ===")
    init_schema()
    migrate_notes()
    migrate_links()
    migrate_paths()
    print("=== Migration complete ===")
