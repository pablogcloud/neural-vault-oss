# brain/api/lint.py
"""Self-healing lint system -- find and fix vault issues."""
from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Query
from pydantic import BaseModel

from brain.access import current_employee_identity, marks_note_access, note_visible
from brain.database import read_query
from brain.models import VaultHealth
from brain.note_visibility import EXPIRED_SENTINEL, resolved_valid_until
from brain.utils.provenance import canonicalize_provenance
from brain.utils.vector_eligibility import (
    eligibility_where_clause,
    run_with_eligibility_columns,
    valid_embedding_sql,
)


class LintRequest(BaseModel):
    scope: str = "quick"

router = APIRouter(prefix="/lint", tags=["lint"])


# P12 scaling: /lint/health gets hit by uptime probes every 30s and the
# admin viewer on every refresh. The query set (notes count, links count,
# orphan scan, embedding count) takes ~200ms on a populated vault — at
# 100K notes the orphan scan alone dominates. Cache for 15s so probes
# don't pin a CPU.
_HEALTH_CACHE: dict[str, object] = {"value": None, "expires_at": 0.0}
_HEALTH_TTL_SECONDS = 15

# Keep this threshold shorter than the queue cleanup interval.
INGEST_STALL_HOURS = float(os.environ.get("INGEST_STALL_HOURS", "6"))


def _oldest_pending_hours() -> float:
    """Age in hours of the oldest UNFINISHED ingest_queue row (0.0 if none).

    'processing' counts, not just 'pending': the worker flips a row to
    'processing' BEFORE classifying it, so a worker that dies mid-job strands
    that row forever. Checking only 'pending' would report 0.0 — a dead
    pipeline scoring a clean bill of health, which is the failure this whole
    guard exists to catch.
    """
    rows = read_query(
        "SELECT (julianday('now') - julianday(MIN(created_at))) * 24.0 AS h "
        "FROM ingest_queue WHERE status IN ('pending', 'processing')"
    )
    if not rows or rows[0]["h"] is None:
        return 0.0
    return max(0.0, float(rows[0]["h"]))


def _hours_since_last_success() -> float | None:
    """Hours since an artifact was last genuinely turned into notes.

    Keys off session_artifacts.ingested=1, NOT ingest_queue.processed_at.
    Only the real worker sets ingested=1; the flush-batch drain marks rows
    'completed' without writing a note, and the failure path sets 'failed'
    without a processed_at. `ingested` is the one signal that means work
    produced knowledge. Return None if there has been no successful ingest.
    """
    rows = read_query(
        "SELECT (julianday('now') - julianday(MAX(q.processed_at))) * 24.0 AS h "
        "FROM ingest_queue q JOIN session_artifacts a ON a.id = q.artifact_id "
        "WHERE a.ingested = 1 AND q.processed_at IS NOT NULL"
    )
    if not rows or rows[0]["h"] is None:
        return None
    return max(0.0, float(rows[0]["h"]))


def _oldest_processing_hours() -> float:
    """Hours since the worker CLAIMED the oldest in-flight row (0.0 if none).

    Measured from processing_started_at, never created_at. created_at is the
    ENQUEUE time, so a replayed artifact carries a months-old value: a row
    claimed seconds ago by a perfectly healthy worker reported as stuck for
    1973h, which would have flagged the vault as stalled during its own
    recovery replay.

    Rows with a NULL processing_started_at are transitions that predate the
    column and cannot be dated; they are excluded rather than aged from
    created_at, because that fallback IS the bug. The queue was fully drained
    when the column was added, so no such rows exist in practice — and any
    that appear later are counted by _undated_processing_count().
    """
    rows = read_query(
        "SELECT (julianday('now') - julianday(MIN(processing_started_at))) * 24.0 AS h "
        "FROM ingest_queue "
        "WHERE status = 'processing' AND processing_started_at IS NOT NULL"
    )
    if not rows or rows[0]["h"] is None:
        return 0.0
    return max(0.0, float(rows[0]["h"]))


def _undated_failed_count() -> int:
    """'failed' rows with no failure timestamp.

    During a rolling deploy the brain container migrates first while the host
    worker still runs pre-column code, so its failure writes set no failed_at.
    A `failed_at IS NOT NULL` window would report those fresh failures as
    nonexistent and the pipeline as healthy — a blind spot created by the
    very column added to remove one. Counted as evidence instead.
    """
    rows = read_query(
        "SELECT COUNT(*) AS c FROM ingest_queue "
        "WHERE status = 'failed' AND failed_at IS NULL"
    )
    return int(rows[0]["c"]) if rows else 0


def _undated_processing_count() -> int:
    """'processing' rows with no claim timestamp — undatable, so surfaced
    rather than silently ignored (unknown must never read as healthy)."""
    rows = read_query(
        "SELECT COUNT(*) AS c FROM ingest_queue "
        "WHERE status = 'processing' AND processing_started_at IS NULL"
    )
    return int(rows[0]["c"]) if rows else 0


def _recent_failed_count(hours: float) -> int:
    """Rows that transitioned to 'failed' within the window.

    Measured from failed_at, never created_at. Keyed on created_at, a failure
    that happened TODAY on an artifact enqueued in May fell outside every
    recent-failures window — so a worker rejecting replayed material looked
    perfectly healthy. That is the same enqueue-vs-event confusion as
    _oldest_processing_hours, in the opposite direction.
    """
    rows = read_query(
        "SELECT COUNT(*) AS c FROM ingest_queue WHERE status = 'failed' "
        "AND failed_at IS NOT NULL AND datetime(failed_at) >= datetime('now', ?)",
        (f"-{hours} hours",),
    )
    return int(rows[0]["c"]) if rows else 0


def _recent_success_count(hours: float) -> int:
    """Artifacts genuinely turned into notes recently (ingested=1)."""
    rows = read_query(
        "SELECT COUNT(*) AS c FROM ingest_queue q "
        "JOIN session_artifacts a ON a.id = q.artifact_id "
        "WHERE a.ingested = 1 AND datetime(q.processed_at) >= datetime('now', ?)",
        (f"-{hours} hours",),
    )
    return int(rows[0]["c"]) if rows else 0


# A worker can succeed on trivial artifacts while rejecting every substantial
# one — the vault then ingests only the cheap material and silently drops
# everything valuable. "Succeeded at least once" is therefore not proof of
# health. Flag when failures dominate by this ratio over a meaningful sample.
INGEST_FAILURE_RATIO = float(os.environ.get("INGEST_FAILURE_RATIO", "5"))
INGEST_FAILURE_MIN_SAMPLE = int(os.environ.get("INGEST_FAILURE_MIN_SAMPLE", "10"))


def _ingest_stalled() -> bool:
    """True when the pipeline has stopped turning artifacts into notes.

    Three independent failure shapes, any of which is a stall:

    1. Work queued past the threshold and NOTHING has succeeded since.
       A worker may still hold a handle to a renamed database file.
    2. A row stuck in 'processing' past the threshold. Independent of other
       throughput on purpose: the worker flips a row to 'processing' before
       classifying, so a crash strands it forever — and if other jobs keep
       flowing, an idle-based test never fires.
    3. Recent failures with no success in the window. A worker rejecting
       every artifact quickly leaves NO pending backlog, so a
       queued-work-only test sees 0.0h and reports perfect health while
       producing zero notes.

    Deliberately NOT a stall: a large backlog that is actively draining
    (replays re-queue rows whose created_at is months old — judging on
    backlog age alone reported 1973h of "stall" on a pipeline that had
    succeeded seconds earlier), and a quiet vault with an empty queue.
    """
    since_success = _hours_since_last_success()
    succeeded_recently = (
        since_success is not None and since_success <= INGEST_STALL_HOURS
    )

    # 2. Stuck mid-job — checked first because it is true regardless of
    #    whatever else is flowing.
    if _oldest_processing_hours() > INGEST_STALL_HOURS:
        return True

    # 2b. An in-flight row we cannot date is only benign if the pipeline is
    #     otherwise demonstrably alive. Undatable + nothing succeeding is the
    #     shape of a worker that died before the timestamp column existed.
    if _undated_processing_count() > 0 and not succeeded_recently:
        return True

    # 4. Failures DOMINATE, even though something succeeded. Checked before
    #    the succeeded_recently early-return on purpose: a worker that
    #    succeeds on trivial artifacts while rejecting every substantial one
    #    would otherwise report perfect health while silently discarding all
    #    the valuable material.
    # Undated failures count toward the failure signal: a rolling deploy can
    # leave an old worker writing failures with no timestamp, and treating
    # "cannot date it" as "did not happen" is the pattern this whole guard
    # exists to break.
    failed = _recent_failed_count(INGEST_STALL_HOURS) + _undated_failed_count()
    if failed >= INGEST_FAILURE_MIN_SAMPLE:
        succeeded = _recent_success_count(INGEST_STALL_HOURS)
        if failed > succeeded * INGEST_FAILURE_RATIO:
            return True

    if succeeded_recently:
        return False

    # 1. Work waiting, nothing succeeding.
    if _oldest_pending_hours() > INGEST_STALL_HOURS:
        return True

    # 3. Failing fast, nothing succeeding.
    return failed > 0


@router.get("/health", response_model=VaultHealth)
async def vault_health():
    """Current vault health score and issues."""
    import time
    if _HEALTH_CACHE["value"] is not None and time.time() < float(_HEALTH_CACHE["expires_at"]):
        return _HEALTH_CACHE["value"]
    result = await asyncio.to_thread(_vault_health_uncached)
    _HEALTH_CACHE["value"] = result
    _HEALTH_CACHE["expires_at"] = time.time() + _HEALTH_TTL_SECONDS
    return result


def _vault_health_uncached() -> VaultHealth:
    """Compute health snapshot. Wrapped by /health cache — call directly
    only from admin tooling or tests."""
    total_notes = read_query("SELECT COUNT(*) as c FROM notes")[0]["c"]
    total_links = read_query("SELECT COUNT(*) as c FROM links")[0]["c"]
    cold_links = read_query("SELECT COUNT(*) as c FROM links_archive")[0]["c"]

    # last_lint: most-recent lint watermark across scopes (written by both the
    # background lint_worker and the /lint/run endpoint). Previously a declared
    # but never-populated field.
    lint_rows = read_query(
        "SELECT last_success_at FROM worker_state "
        "WHERE worker_name LIKE 'lint:%' ORDER BY last_success_at DESC LIMIT 1"
    )
    last_lint = lint_rows[0]["last_success_at"] if lint_rows else None
    orphans = _count_orphans()
    stale = _count_stale()
    contradictions = read_query(
        "SELECT COUNT(*) as c FROM patterns WHERE type = 'contradiction' AND confidence > 0.5"
    )[0]["c"]

    # Embedding coverage (P11): measure distinct eligible primary notes
    # (non-cluster, non-retracted, non-rejected) present in vec_chunks_v2 so
    # ineligible notes and stale/tombstoned/duplicate vector rows do not skew
    # coverage or hide missing vectors. Keep raw total_notes and embedding_count
    # intact. If vec_chunks_v2 is unavailable, surface 0 coverage and mark
    # vector search unavailable so health is never falsely green.
    vec_table_available = True
    vec_table_error: str | None = None
    try:
        counts = _embedding_counts()
        total_notes = int(counts["total_notes"])
        eligible_notes = int(counts["eligible_notes"])
        embedding_count = int(counts["embedding_count"])
        eligible_embedding_count = int(counts["eligible_embedding_count"])
    except Exception as exc:
        vec_table_available = False
        note_counts = _note_count_snapshot()
        total_notes = int(note_counts["total_notes"])
        eligible_notes = int(note_counts["eligible_notes"])
        vec_table_error = type(exc).__name__
        embedding_count = 0
        eligible_embedding_count = 0

    if not vec_table_available:
        eligible_embedding_count = 0
        missing_embedding_count = eligible_notes
        embedding_coverage = 0.0
    elif eligible_notes == 0:
        eligible_embedding_count = 0
        missing_embedding_count = 0
        embedding_coverage = 1.0
    else:
        eligible_embedding_count = min(eligible_notes, max(0, eligible_embedding_count))
        missing_embedding_count = max(0, eligible_notes - eligible_embedding_count)
        embedding_coverage = min(1.0, eligible_embedding_count / eligible_notes)

    # Tombstoned index rows (report-only): vectors / FTS rows whose note is gone.
    # Historically invisible; they stole fixed-k KNN slots and wasted scans.
    tombstoned_vectors = _count_tombstoned_vectors()
    tombstoned_chunks = _count_tombstoned_chunks()

    # Vector-search health — surfaces the sqlite-vec 0.1.1 KNN degradation that
    # the search path used to swallow silently (see brain/api/search._vec_knn).
    try:
        from brain.api.search import vec_health
        _vec = vec_health()
        vec_search_ok = bool(_vec.get("ok", True))
        vec_degraded_events = int(_vec.get("degraded_events", 0))
        vec_last_error = _vec.get("last_error")
    except Exception as exc:
        vec_search_ok = False
        vec_degraded_events = 0
        vec_last_error = type(exc).__name__

    if not vec_table_available:
        vec_search_ok = False
        if not vec_last_error:
            vec_last_error = vec_table_error

    issues: list[str] = []
    if total_notes > 0 and orphans > total_notes * 0.2:
        issues.append(f"{orphans} orphan notes ({orphans * 100 // total_notes}% of vault)")
    if stale > 50:
        issues.append(f"{stale} stale notes (not updated in 60+ days)")
    if contradictions > 0:
        issues.append(f"{contradictions} potential contradictions detected")
    if not vec_table_available:
        if eligible_notes > 0:
            issues.append(
                f"embedding coverage 0% "
                f"({missing_embedding_count} eligible notes missing vectors; "
                f"vector index unavailable)"
            )
        else:
            issues.append("vector index unavailable (vec_chunks_v2 unreadable)")
    elif eligible_notes > 0 and embedding_coverage < 0.95:
        issues.append(
            f"embedding coverage {embedding_coverage:.0%} "
            f"({missing_embedding_count} eligible notes missing vectors)"
        )
    if not vec_search_ok:
        issues.append(f"vector search DOWN (last error: {vec_last_error})")
    elif vec_degraded_events > 0:
        issues.append(
            f"vector search degraded {vec_degraded_events}x "
            f"(sqlite-vec 0.1.1 KNN retried at smaller k)"
        )
    if tombstoned_vectors > 0:
        issues.append(
            f"{tombstoned_vectors} tombstoned vectors "
            f"(vec_chunks_v2 rows with no matching note)"
        )
    if tombstoned_chunks > 0:
        issues.append(
            f"{tombstoned_chunks} tombstoned FTS chunks "
            f"(chunks rows with no matching note)"
        )

    # Ingest liveness. A vault that isn't recording has failed at its purpose,
    # but "no notes today" is not itself a fault — quiet days are legitimate,
    # and neither is a large backlog that is actively draining. The stall
    # verdict requires BOTH work waiting and nothing moving (see
    # _ingest_stalled), never note volume.
    last_note_at = read_query("SELECT MAX(created_at) AS m FROM notes")[0]["m"]
    oldest_pending_hours = _oldest_pending_hours()
    since_success = _hours_since_last_success()
    ingest_stalled = _ingest_stalled()
    if ingest_stalled:
        issues.append(
            f"INGEST STALLED: oldest queued row is "
            f"{oldest_pending_hours:.1f}h old, oldest stuck-processing row is "
            f"{_oldest_processing_hours():.1f}h, "
            f"{_recent_failed_count(INGEST_STALL_HOURS)} recent failures "
            f"(+{_undated_failed_count()} undated, "
            f"{_undated_processing_count()} undated in-flight), and "
            f"nothing has been successfully ingested for "
            f"{'ever' if since_success is None else f'{since_success:.1f}h'} "
            f"(threshold {INGEST_STALL_HOURS}h); "
            f"last note written {last_note_at or 'never'} — "
            f"check `systemctl status neural-vault-ingest` and confirm it holds "
            f"an fd to the LIVE brain.db (ls -l /proc/$(systemctl show -p MainPID "
            f"--value neural-vault-ingest)/fd | grep brain.db)"
        )

    # Score: start at 100, deduct for issues
    score = 100.0
    # A stalled ingest is the most serious condition health can report: it is
    # silent, it compounds daily, and the nightly drain destroys the backlog.
    if ingest_stalled:
        score -= 40
    score -= min(30, orphans * 0.5)
    score -= min(20, stale * 0.2)
    score -= contradictions * 5
    # Embedding gap deducts up to 10 (linear with the missing fraction).
    # Unavailable vector storage or failed vector search also deducts 10 so
    # broken vector indexing never scores 100.
    vector_penalty = min(10.0, (1.0 - embedding_coverage) * 10.0)
    if not vec_search_ok:
        vector_penalty = max(vector_penalty, 10.0)
    score -= vector_penalty
    score = max(0, score)

    return VaultHealth(
        score=round(score, 1),
        total_notes=total_notes,
        eligible_notes=eligible_notes,
        total_links=total_links,
        cold_links=cold_links,
        embedding_count=embedding_count,
        eligible_embedding_count=eligible_embedding_count,
        missing_embedding_count=missing_embedding_count,
        embedding_coverage=round(embedding_coverage, 4),
        orphan_count=orphans,
        stale_count=stale,
        contradiction_count=contradictions,
        last_lint=last_lint,
        vec_search_ok=vec_search_ok,
        vec_degraded_events=vec_degraded_events,
        tombstoned_vector_count=tombstoned_vectors,
        tombstoned_chunk_count=tombstoned_chunks,
        last_note_at=last_note_at,
        oldest_pending_hours=round(oldest_pending_hours, 2),
        ingest_stalled=ingest_stalled,
        issues=issues,
    )


@router.post("/run")
async def run_lint(req: LintRequest = LintRequest()):
    """Run lint check. Scope: quick, full, deep."""
    from brain.auth_company import enforce_company_admin_here

    enforce_company_admin_here()
    scope = req.scope
    results: dict[str, object] = {"scope": scope, "fixed": 0, "flagged": 0}

    # Quick: orphans + stale
    orphan_ids = _find_orphans()
    results["orphans"] = len(orphan_ids)

    stale_ids = _find_stale()
    results["stale"] = len(stale_ids)

    # Tombstoned index rows — REPORT ONLY (never delete from here).
    results["tombstoned_vectors"] = _count_tombstoned_vectors()
    results["tombstoned_chunks"] = _count_tombstoned_chunks()

    if scope in ("full", "deep"):
        # Duplicate candidates are diagnostic-only. Exact-title equality does
        # not prove payload, tags, provenance, or timestamps are equivalent.
        # The former auto-merge path deleted distinct variants (and rewrote
        # their graph edges) during an unattended full-lint run. Explicit
        # curation lives in scripts/vault_dedup.py and never deletes notes.
        dupes = _find_duplicates()
        results["duplicates"] = len(dupes)
        results["duplicate_action"] = "report_only"

    # Provenance-integrity checks (2026-07-18) — REPORT ONLY, all scopes.
    # Four cheap 7-day-window counts; violations are fixed at the source
    # (caller declarations / write-time canonicalization), never auto-mutated.
    results["provenance_integrity"] = _provenance_integrity_checks()

    if scope == "deep":
        # Missing cross-references — REPORT ONLY.
        # Cluster notes contain broad vocabulary. FTS5 OR queries alone can
        # match almost every note. Leave link creation to the link worker,
        # which checks similarity and shared nouns.
        missing = _find_missing_links()
        results["missing_links"] = len(missing)

    # Stamp a durable watermark so /lint/run (weekly cron / manual) records its
    # runs the same way the background lint_worker does — and vault_health can
    # report last_lint (supersedes the vault/.state/last_lint_cron.json stopgap).
    from brain.workers._state_helper import save_watermark
    save_watermark(f"lint:{scope}", payload=dict(results))

    return results


def _snapshot_parse_list(raw) -> list[str]:
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, str)]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return []
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, str)]
    return []


def _snapshot_scope_variants(scope: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    s = (scope or "").strip().lower()
    if not s:
        return (), ()
    slug_dash = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    slug_under = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    exact_tags = tuple(dict.fromkeys(v for v in (s, slug_dash, slug_under) if v))
    raw_vars = [
        s,
        s.replace("-", "_"),
        s.replace("_", "-"),
        s.replace("-", " "),
        s.replace("_", " "),
    ]
    if slug_dash:
        raw_vars.append(slug_dash)
    if slug_under:
        raw_vars.append(slug_under)
    text_vars = tuple(dict.fromkeys(v for v in raw_vars if len(v) >= 2))
    return exact_tags, text_vars


def _snapshot_matches_scope(
    note: dict, scope_spec: tuple[tuple[str, ...], tuple[str, ...]]
) -> bool:
    exact_tags, text_vars = scope_spec
    if not exact_tags and not text_vars:
        return True
    tags = [t.lower() for t in _snapshot_parse_list(note.get("tags"))]
    for slug in exact_tags:
        if f"scope:{slug}" in tags or f"subject:{slug}" in tags:
            return True
    for variant in text_vars:
        if any(variant in t for t in tags):
            return True
    watched = " ".join(_snapshot_parse_list(note.get("watched_paths")))
    haystack = f"{note.get('title') or ''} {note.get('body') or ''} {watched}".lower()
    return any(variant in haystack for variant in text_vars)


@router.get("/snapshot")
@marks_note_access
async def lint_snapshot(
    scope: Optional[str] = Query(default=None),
    categories: Optional[str] = Query(default=None),
    max_notes: int = Query(default=150, ge=1, le=500),
    max_body_chars: int = Query(default=1200, ge=100, le=8000),
) -> dict[str, object]:
    """Read-only compact text snapshot of visible active notes for lint passes."""
    from brain.utils.review_visibility import is_pending_or_rejected

    scope_clean = (scope or "").strip()
    reader = current_employee_identity()
    if reader is not None and reader.denied:
        return {
            "scope": scope_clean,
            "count": 0,
            "truncated": False,
            "snapshot": "",
        }

    cat_filter = {
        c.strip().lower()
        for c in (categories or "").split(",")
        if c.strip()
    }
    scope_spec = _snapshot_scope_variants(scope_clean)

    rows = None
    for sql in (
        "SELECT * FROM notes WHERE retracted_at IS NULL "
        "AND COALESCE(review_status, 'approved') = 'approved' "
        "ORDER BY updated_at DESC, id ASC",
        "SELECT * FROM notes WHERE retracted_at IS NULL "
        "ORDER BY updated_at DESC, id ASC",
        "SELECT * FROM notes ORDER BY updated_at DESC, id ASC",
    ):
        try:
            rows = read_query(sql)
            break
        except sqlite3.OperationalError:
            continue
    if not rows:
        return {
            "scope": scope_clean,
            "count": 0,
            "truncated": False,
            "snapshot": "",
        }

    today = datetime.now(timezone.utc).date().isoformat()
    matched: list[dict] = []
    for raw in rows:
        note = dict(raw) if not isinstance(raw, dict) else raw
        if note.get("retracted_at") is not None:
            continue
        if is_pending_or_rejected(note):
            continue
        until = resolved_valid_until(note.get("valid_until"), note.get("tags"))
        if until == EXPIRED_SENTINEL or bool(until and until < today):
            continue
        if reader is not None and not note_visible(reader, note):
            continue
        if cat_filter and (note.get("category") or "").lower() not in cat_filter:
            continue
        if scope_clean and not _snapshot_matches_scope(note, scope_spec):
            continue
        matched.append(note)

    matched.sort(key=lambda n: str(n.get("id") or ""))
    matched.sort(key=lambda n: str(n.get("updated_at") or ""), reverse=True)

    truncated = len(matched) > max_notes
    selected = matched[:max_notes]
    blocks: list[str] = []
    for note in selected:
        nid = note.get("id") or ""
        category = note.get("category") or ""
        updated_at = note.get("updated_at") or ""
        watched_csv = ",".join(_snapshot_parse_list(note.get("watched_paths")))
        title = note.get("title") or ""
        body = (note.get("body") or "")[:max_body_chars]
        blocks.append(
            f"=== {nid} | {category} | {updated_at} | {watched_csv} ===\n"
            f"# {title}\n"
            f"{body}\n\n"
        )

    return {
        "scope": scope_clean,
        "count": len(selected),
        "truncated": truncated,
        "snapshot": "".join(blocks),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# Title prefixes are unverified. Use notes.provenance to identify the writer.
_DEPRECATED_TITLE_PREFIXES = ("codex:", "grok:", "gemini:", "claude:")
# Keep in sync with brain.api.sessions._ANONYMOUS_SOURCES (do not import
# sessions here — that pulls the DB layer into lint unit tests).
_ANONYMOUS_SOURCES = {"", "cli", "mcp"}


def _scalar_c(rows) -> int:
    if not rows or not isinstance(rows[0], dict):
        return 0
    return int(rows[0].get("c") or 0)


def _provenance_integrity_checks(window_days: int = 7) -> dict[str, object]:
    """Four report-only counts over the trailing window.

    1. anonymous_sessions — sessions registered with an anonymous source
       (cli / mcp / empty): unattributable writes.
    2. deprecated_title_prefixes — notes whose title still carries a leading
       agent-name prefix (deprecated identity channel, see above).
    3. noncanonical_provenance — notes whose provenance column is not in
       canonical form (canonicalize_provenance(value) != value); these
       predate write-time canonicalization or bypassed the write paths.
    4. unattributed_notes — notes with no usable provenance (NULL, blank, or
       the explicit 'unknown' sentinel the write paths stamp on anonymous
       writes): the identity contract says these should not exist.
    """
    window = f"-{int(window_days)} days"
    empty = {
        "window_days": window_days,
        "anonymous_sessions": 0,
        "deprecated_title_prefixes": 0,
        "noncanonical_provenance": 0,
        "unattributed_notes": 0,
    }

    # Shared with session_start's warning so the two checks can never drift:
    # sessions.py normalizes with .strip().lower() before comparing, so the
    # SQL must LOWER(TRIM(...)) too — a session registered as 'CLI' or ' cli '
    # is warned at start and must also be counted here.
    try:
        return _provenance_integrity_checks_query(window, window_days)
    except sqlite3.OperationalError:
        return empty


def _provenance_integrity_checks_query(window: str, window_days: int) -> dict[str, object]:
    named_anon = sorted(s for s in _ANONYMOUS_SOURCES if s)
    anon_placeholders = ",".join("?" for _ in named_anon)
    anonymous_sessions = _scalar_c(read_query(
        f"""SELECT COUNT(*) AS c FROM sessions
           WHERE datetime(started_at) >= datetime('now', ?)
             AND (source IS NULL OR TRIM(source) = ''
                  OR LOWER(TRIM(source)) IN ({anon_placeholders}))""",
        (window, *named_anon),
    ))

    prefix_clause = " OR ".join("title LIKE ?" for _ in _DEPRECATED_TITLE_PREFIXES)
    deprecated_title_prefixes = _scalar_c(read_query(
        f"""SELECT COUNT(*) AS c FROM notes
            WHERE datetime(created_at) >= datetime('now', ?)
              AND ({prefix_clause})""",
        (window, *[p + "%" for p in _DEPRECATED_TITLE_PREFIXES]),
    ))

    prov_rows = read_query(
        """SELECT provenance, COUNT(*) AS c FROM notes
           WHERE datetime(created_at) >= datetime('now', ?)
             AND provenance IS NOT NULL
             AND TRIM(provenance) != ''
           GROUP BY provenance""",
        (window,),
    ) or []
    noncanonical = 0
    for r in prov_rows:
        if not isinstance(r, dict) or "provenance" not in r:
            continue
        val = r.get("provenance")
        if canonicalize_provenance(val, warn=False) != val:
            noncanonical += int(r.get("c") or 0)

    # NULL / blank / 'unknown' provenance = an unattributed note. NULL used
    # to be silently excluded here, which meant fully anonymous writes
    # produced ZERO violations — the exact audit gap this count closes.
    unattributed_notes = _scalar_c(read_query(
        """SELECT COUNT(*) AS c FROM notes
           WHERE datetime(created_at) >= datetime('now', ?)
             AND (provenance IS NULL OR TRIM(provenance) = ''
                  OR provenance = 'unknown')""",
        (window,),
    ))

    return {
        "window_days": window_days,
        "anonymous_sessions": anonymous_sessions,
        "deprecated_title_prefixes": deprecated_title_prefixes,
        "noncanonical_provenance": noncanonical,
        "unattributed_notes": unattributed_notes,
    }


def _note_count_snapshot() -> dict:
    """Read total and eligible note counts in one SQL snapshot.

    Used only when the vector table itself is unreadable, so the fallback
    does not mix an older total count with a newer eligibility count.
    """
    def _query(cols: tuple[str, ...]):
        where = eligibility_where_clause("n", columns=cols)
        return read_query(
            f"""SELECT
              (SELECT COUNT(*) FROM notes) AS total_notes,
              (SELECT COUNT(*) FROM notes n WHERE {where}) AS eligible_notes"""
        )[0]

    return run_with_eligibility_columns(_query)


def _count_eligible_notes() -> int:
    """Primary notes eligible for vector indexing (non-cluster, non-retracted, non-rejected)."""
    def _query(cols: tuple[str, ...]):
        where = eligibility_where_clause("n", columns=cols)
        return read_query(f"SELECT COUNT(*) AS c FROM notes n WHERE {where}")

    return _scalar_c(run_with_eligibility_columns(_query))


def _embedding_counts() -> dict:
    """Read all counts in one snapshot, including any concurrent inserts."""
    def _query(cols: tuple[str, ...]):
        where = eligibility_where_clause("n", columns=cols)
        valid_embedding = valid_embedding_sql("v.embedding")
        return read_query(
            f"""SELECT
              (SELECT COUNT(*) FROM notes) AS total_notes,
              (SELECT COUNT(*) FROM notes n WHERE {where}) AS eligible_notes,
              (SELECT COUNT(*) FROM vec_chunks_v2) AS embedding_count,
              (SELECT COUNT(DISTINCT v.note_id) FROM vec_chunks_v2 v
                  CROSS JOIN notes n ON n.id = v.note_id
                  WHERE ({valid_embedding}) AND {where}) AS eligible_embedding_count"""
        )[0]

    return run_with_eligibility_columns(_query)


def _count_orphans() -> int:
    return read_query(
        """SELECT COUNT(*) as c FROM (
               SELECT id FROM notes
               EXCEPT
               SELECT source_id FROM links
               EXCEPT
               SELECT target_id FROM links
           )"""
    )[0]["c"]


def _count_tombstoned_vectors() -> int:
    """vec_chunks_v2 rows whose note was deleted. Report-only; no cleanup."""
    try:
        return read_query(
            """SELECT COUNT(*) as c FROM vec_chunks_v2 v
               LEFT JOIN notes n ON n.id = v.note_id
               WHERE n.id IS NULL"""
        )[0]["c"]
    except Exception:
        # sqlite-vec unavailable in this process — same soft-fail as embedding_count.
        return 0


def _count_tombstoned_chunks() -> int:
    """FTS chunks rows whose note was deleted. Report-only; no cleanup."""
    return read_query(
        """SELECT COUNT(*) as c FROM chunks c
           LEFT JOIN notes n ON n.id = c.note_id
           WHERE n.id IS NULL"""
    )[0]["c"]


def _find_orphans() -> list[str]:
    rows = read_query(
        """SELECT id FROM notes
           EXCEPT
           SELECT source_id FROM links
           EXCEPT
           SELECT target_id FROM links"""
    )
    return [r["id"] for r in rows]


def _count_stale() -> int:
    return read_query(
        """SELECT COUNT(*) as c FROM notes
           WHERE julianday('now') - julianday(updated_at) > 60"""
    )[0]["c"]


def _find_stale() -> list[str]:
    rows = read_query(
        """SELECT id FROM notes
           WHERE julianday('now') - julianday(updated_at) > 60"""
    )
    return [r["id"] for r in rows]


def _find_duplicates() -> list[dict[str, str]]:
    """Find duplicate notes by EXACT title (case-insensitive, stripped).

    Truncated title keys can merge distinct notes that share a long prefix.
    A common example is an edit to two different files in a long directory path.

    Two guards make recurrence safer:
      1. Full-title equality (no truncation) — drops the
         path-prefix-collision class of false positives. Genuine claude-mem
         dupes have IDENTICAL titles by construction, so this still catches
         them.
      2. Skip blank/missing titles — otherwise every empty-titled note would
         hash to the same key and get merged into one.

    This helper only reports candidates. Destructive merging is deliberately
    absent from lint because title equality is not content equivalence.
    """
    rows = read_query("SELECT id, title FROM notes ORDER BY id")
    dupes: list[dict[str, str]] = []
    seen: dict[str, str] = {}
    for r in rows:
        title = (r["title"] or "").lower().strip()
        if not title:
            continue  # Don't merge all blank-titled notes into one.
        if title in seen:
            dupes.append({"keep": seen[title], "remove": r["id"]})
        else:
            seen[title] = r["id"]
    return dupes


def _find_missing_links() -> list[dict[str, str]]:
    """Find notes that share many keywords but have no link."""
    # Use FTS5 to find notes with overlapping content
    rows = read_query("SELECT id FROM notes LIMIT 200")  # Sample for performance
    missing: list[dict[str, str]] = []
    for r in rows:
        # P5: chunks is now fielded (title, body, tags). Pull body for the
        # FTS-query seed; if empty, fall back to title.
        snippets = read_query(
            "SELECT title, body FROM chunks WHERE note_id = ? LIMIT 1",
            (r["id"],),
        )
        if not snippets:
            continue
        seed = (snippets[0]["body"] or snippets[0]["title"] or "")
        if not seed:
            continue

        # Extract first few meaningful words for FTS matching.
        # Wrap each token in double quotes so FTS5 treats them as phrase
        # tokens — otherwise tokens with colons (e.g. "Time:") get parsed
        # as column qualifiers and SQLite raises "no such column: Time".
        words = seed.split()[:10]
        fts_query = " OR ".join(
            '"' + w.replace('"', '""') + '"'
            for w in words
            if len(w) > 3
        )
        if not fts_query:
            continue

        # Find notes that match via FTS but have no existing link
        matches = read_query(
            """SELECT c.note_id FROM chunks c
               WHERE chunks MATCH ?
                 AND c.note_id != ?
                 AND NOT EXISTS (
                     SELECT 1 FROM links
                     WHERE source_id = ? AND target_id = c.note_id
                 )
                 AND NOT EXISTS (
                     SELECT 1 FROM links
                     WHERE source_id = c.note_id AND target_id = ?
                 )
               LIMIT 3""",
            (fts_query, r["id"], r["id"], r["id"]),
        )
        for m in matches:
            missing.append({"source": r["id"], "target": m["note_id"]})
    return missing[:100]  # Cap at 100 per run
