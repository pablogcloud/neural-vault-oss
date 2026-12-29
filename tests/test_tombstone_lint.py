# tests/test_tombstone_lint.py
"""Report-only tombstone counts for vec_chunks_v2 and chunks."""
from __future__ import annotations

from brain.api import lint as lint_mod
from brain.api.lint import (
    _count_tombstoned_chunks,
    _count_tombstoned_vectors,
    _vault_health_uncached,
)
from brain.models import VaultHealth


def _fake_read(sql, params=()):
    s = " ".join(sql.split()).lower()
    if "as eligible_embedding_count" in s:
        # The health snapshot returns four named counts in a single row.
        return [{"total_notes": 100, "eligible_notes": 90,
                 "embedding_count": 90, "eligible_embedding_count": 83}]
    if "except" in s and "from notes" in s and "from links" in s:
        return [{"c": 2}]  # orphans
    if "from vec_chunks_v2" in s and ("left join" in s or "not exists" in s):
        return [{"c": 7}]  # tombstoned vectors
    if "from vec_chunks_v2" in s and "count" in s:
        return [{"c": 90}]
    if "from chunks" in s and ("left join" in s or "not exists" in s):
        return [{"c": 3}]  # tombstoned chunks
    if "from notes" in s and "count" in s and "not exists" not in s and "julianday" not in s:
        return [{"c": 100}]
    if "from links" in s and "count" in s and "archive" not in s and "not exists" not in s:
        return [{"c": 50}]
    if "from links_archive" in s:
        return [{"c": 0}]
    if "from worker_state" in s:
        return []
    if "from patterns" in s:
        return [{"c": 0}]
    if "not exists" in s and "from notes n" in s:
        return [{"c": 2}]  # orphans
    # Ingest-liveness probes (2026-08-06).
    if "max(created_at)" in s and "from notes" in s:
        return [{"m": "2026-08-06T05:07:48+00:00"}]
    if "from ingest_queue" in s and "max(processed_at)" in s:
        return [{"h": 0.05}]  # worker completed something minutes ago
    if "from ingest_queue" in s and "julianday" in s:
        return [{"h": 0.0}]  # nothing pending → not stalled
    if "julianday" in s:
        return [{"c": 0}]
    return [{"c": 0}]


def test_count_tombstoned_vectors(monkeypatch):
    monkeypatch.setattr(lint_mod, "read_query", _fake_read)
    assert _count_tombstoned_vectors() == 7


def test_count_tombstoned_chunks(monkeypatch):
    monkeypatch.setattr(lint_mod, "read_query", _fake_read)
    assert _count_tombstoned_chunks() == 3


def test_tombstone_soft_fail_when_vec_unavailable(monkeypatch):
    def boom(sql, params=()):
        s = " ".join(sql.split()).lower()
        if "vec_chunks_v2" in s:
            raise RuntimeError("no sqlite-vec")
        return _fake_read(sql, params)

    monkeypatch.setattr(lint_mod, "read_query", boom)
    assert _count_tombstoned_vectors() == 0


def test_health_payload_includes_tombstone_counts(monkeypatch):
    monkeypatch.setattr(lint_mod, "read_query", _fake_read)
    # Avoid importing search vec_health side-effects
    monkeypatch.setattr(
        "brain.api.search.vec_health",
        lambda: {"ok": True, "degraded_events": 0, "last_error": None},
        raising=False,
    )

    # Patch the import path used inside _vault_health_uncached
    import brain.api.search as search_mod

    monkeypatch.setattr(
        search_mod,
        "vec_health",
        lambda: {"ok": True, "degraded_events": 0, "last_error": None},
    )

    result = _vault_health_uncached()
    assert isinstance(result, VaultHealth)
    assert result.total_notes == 100 and result.eligible_notes == 90
    assert result.eligible_embedding_count == 83 and result.missing_embedding_count == 7
    assert result.tombstoned_vector_count == 7
    assert result.tombstoned_chunk_count == 3
    assert any("tombstoned vectors" in i for i in result.issues)
    assert any("tombstoned FTS chunks" in i for i in result.issues)
    # Nothing pending → ingest is not stalled and score is not docked.
    assert result.ingest_stalled is False
    assert result.last_note_at == "2026-08-06T05:07:48+00:00"


def _patch_vec_health(monkeypatch):
    import brain.api.search as search_mod

    monkeypatch.setattr(
        search_mod,
        "vec_health",
        lambda: {"ok": True, "degraded_events": 0, "last_error": None},
    )


def test_oldest_pending_counts_stuck_processing_rows(monkeypatch):
    """A worker flips a row to 'processing' BEFORE classifying it. If it dies
    mid-job that row is stranded forever and never returns to 'pending' — so a
    pending-only probe reports 0.0h and a dead pipeline scores 100."""
    captured = {}

    def spy(sql, params=()):
        captured["sql"] = " ".join(sql.split()).lower()
        return [{"h": 30.0}]

    monkeypatch.setattr(lint_mod, "read_query", spy)
    assert lint_mod._oldest_pending_hours() == 30.0
    assert "'processing'" in captured["sql"], (
        "stuck 'processing' rows must count toward the stall age"
    )


def _stall_env(monkeypatch, *, since_success, oldest_pending, oldest_processing=0.0,
               failed=0, succeeded=100, undated_processing=0, undated_failed=0):
    monkeypatch.setattr(lint_mod, "_hours_since_last_success", lambda: since_success)
    monkeypatch.setattr(lint_mod, "_oldest_pending_hours", lambda: oldest_pending)
    monkeypatch.setattr(lint_mod, "_oldest_processing_hours", lambda: oldest_processing)
    monkeypatch.setattr(lint_mod, "_recent_failed_count", lambda h: failed)
    monkeypatch.setattr(lint_mod, "_recent_success_count", lambda h: succeeded)
    monkeypatch.setattr(
        lint_mod, "_undated_processing_count", lambda: undated_processing
    )
    monkeypatch.setattr(lint_mod, "_undated_failed_count", lambda: undated_failed)


def test_undated_failures_from_a_rolling_deploy_still_count(monkeypatch):
    """Round-7: during a rolling deploy the container migrates first while the
    host worker still writes failures with no failed_at. A timestamped-only
    window would report those fresh failures as nonexistent."""
    _stall_env(monkeypatch, since_success=48.0, oldest_pending=0.0,
               failed=0, undated_failed=37)
    assert lint_mod._ingest_stalled() is True


def test_undatable_in_flight_row_is_stalled_when_nothing_succeeds(monkeypatch):
    """A 'processing' row with no claim timestamp cannot be aged. Ignoring it
    would let unknown read as healthy — the pattern behind the whole outage."""
    _stall_env(monkeypatch, since_success=48.0, oldest_pending=0.0,
               undated_processing=1)
    assert lint_mod._ingest_stalled() is True


def test_undatable_in_flight_row_is_fine_while_pipeline_flows(monkeypatch):
    _stall_env(monkeypatch, since_success=0.01, oldest_pending=0.0,
               undated_processing=1)
    assert lint_mod._ingest_stalled() is False


def test_large_backlog_actively_draining_is_not_stalled(monkeypatch):
    """Replaying historical artifacts re-queues rows whose created_at is the
    ORIGINAL enqueue time — months old. Judging on backlog age alone reported
    1973h of 'stall' on a pipeline that had succeeded 30 seconds earlier."""
    _stall_env(monkeypatch, since_success=0.008, oldest_pending=1973.0)
    assert lint_mod._ingest_stalled() is False


def test_backlog_with_nothing_succeeding_is_stalled(monkeypatch):
    """Queued work without any successful writes indicates a stall."""
    _stall_env(monkeypatch, since_success=264.0, oldest_pending=19.5)
    assert lint_mod._ingest_stalled() is True


def test_empty_queue_is_never_stalled(monkeypatch):
    """A quiet vault with no work is healthy, not stalled."""
    _stall_env(monkeypatch, since_success=99.0, oldest_pending=0.0)
    assert lint_mod._ingest_stalled() is False


def test_queued_work_and_never_succeeded_is_stalled(monkeypatch):
    _stall_env(monkeypatch, since_success=None, oldest_pending=19.5)
    assert lint_mod._ingest_stalled() is True


def test_stuck_processing_row_is_stalled_even_while_others_flow(monkeypatch):
    """Round-2 finding #4: the worker flips a row to 'processing' before
    classifying, so a crash strands it forever. If OTHER jobs keep completing,
    an idle-based test never fires and the stranded row is invisible."""
    _stall_env(
        monkeypatch, since_success=0.01, oldest_pending=0.0, oldest_processing=8.0
    )
    assert lint_mod._ingest_stalled() is True


def test_fast_failing_worker_is_stalled(monkeypatch):
    """Round-2 finding #5: a worker rejecting every artifact leaves NO pending
    backlog (failed rows exit pending/processing), so a queued-work-only test
    sees 0.0h and reports perfect health while producing zero notes."""
    _stall_env(monkeypatch, since_success=48.0, oldest_pending=0.0, failed=37)
    assert lint_mod._ingest_stalled() is True


def test_failures_but_still_succeeding_is_not_stalled(monkeypatch):
    """Some artifacts legitimately fail. That is not a stall while plenty of
    others are still being ingested successfully."""
    _stall_env(monkeypatch, since_success=0.02, oldest_pending=0.0,
               failed=37, succeeded=400)
    assert lint_mod._ingest_stalled() is False


def test_failures_dominating_is_stalled_even_though_something_succeeded(monkeypatch):
    """Round-3 finding #3: a worker that succeeds on trivial artifacts while
    rejecting every substantial one reported perfect health, because one
    recent success short-circuited the check. The vault would ingest only
    cheap material and silently drop everything valuable."""
    _stall_env(monkeypatch, since_success=0.5, oldest_pending=0.0,
               failed=47, succeeded=3)
    assert lint_mod._ingest_stalled() is True


def test_health_flags_stalled_ingest(monkeypatch):
    """A stalled ingest queue reduces health even when the other workers run."""

    def read_with_backlog(sql, params=()):
        s = " ".join(sql.split()).lower()
        if "from ingest_queue" in s and "max(processed_at)" in s:
            return [{"h": 30.0}]  # ...and nothing has drained for 30h
        if "from ingest_queue" in s and "julianday" in s:
            return [{"h": 19.5}]  # oldest queued row is 19.5h old...
        return _fake_read(sql, params)

    monkeypatch.setattr(lint_mod, "read_query", read_with_backlog)
    _patch_vec_health(monkeypatch)

    result = _vault_health_uncached()
    assert result.ingest_stalled is True
    assert result.oldest_pending_hours == 19.5
    assert any("INGEST STALLED" in i for i in result.issues)
    # The whole point: this can no longer present as a healthy vault.
    assert result.score < 100.0


def test_run_lint_reports_tombstones_without_deleting(monkeypatch):
    import asyncio

    monkeypatch.setattr(lint_mod, "read_query", _fake_read)
    monkeypatch.setattr(lint_mod, "_find_orphans", lambda: ["a", "b"])
    monkeypatch.setattr(lint_mod, "_find_stale", lambda: [])
    monkeypatch.setattr(lint_mod, "_count_tombstoned_vectors", lambda: 7)
    monkeypatch.setattr(lint_mod, "_count_tombstoned_chunks", lambda: 3)

    writes = []
    # lint no longer imports a write primitive; raising=False preserves this
    # regression sentinel without reintroducing the production symbol.
    monkeypatch.setattr(
        lint_mod, "write_query", lambda *a, **k: writes.append(a), raising=False
    )

    # stamp watermark is imported inside run_lint
    import brain.workers._state_helper as sh

    monkeypatch.setattr(sh, "save_watermark", lambda *a, **k: None)

    from brain.api.lint import LintRequest, run_lint

    result = asyncio.run(run_lint(LintRequest(scope="quick")))
    assert result["tombstoned_vectors"] == 7
    assert result["tombstoned_chunks"] == 3
    # Report-only: no DELETE against vec/chunks for tombstones
    assert not any("DELETE" in str(w).upper() and "vec" in str(w).lower() for w in writes)


def test_orphan_and_tombstone_sql_parity_on_real_sqlite(monkeypatch):
    """Optimized EXCEPT / LEFT JOIN queries preserve exact semantics,
    including multi-row tombstones, NULL note_ids, and directional links."""
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE notes (id TEXT PRIMARY KEY);
        CREATE TABLE links (source_id TEXT NOT NULL, target_id TEXT NOT NULL);
        CREATE TABLE vec_chunks_v2 (note_id TEXT);
        CREATE TABLE chunks (note_id TEXT);

        INSERT INTO notes VALUES ('n1'), ('n2'), ('n3'), ('n4');
        INSERT INTO links VALUES ('n1', 'n2');

        INSERT INTO vec_chunks_v2 VALUES
            ('n1'),
            ('deleted-a'),
            ('deleted-a'),
            (NULL);
        INSERT INTO chunks VALUES
            ('n1'),
            ('n2'),
            ('deleted-b'),
            ('deleted-b'),
            ('deleted-c'),
            (NULL);
        """
    )

    def real_read(sql, params=()):
        return [dict(r) for r in conn.execute(sql, params).fetchall()]

    monkeypatch.setattr(lint_mod, "read_query", real_read)

    assert lint_mod._count_orphans() == 2
    assert set(lint_mod._find_orphans()) == {"n3", "n4"}
    assert _count_tombstoned_vectors() == 3
    assert _count_tombstoned_chunks() == 4
    conn.close()
