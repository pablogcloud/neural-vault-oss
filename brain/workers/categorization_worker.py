"""Asynchronous, versioned Jev categorization worker.

Ingest commits notes first. This worker enriches an existing note only after
claiming its exact content version, so provider latency and failure never block
capture or reads.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Optional

from brain.config import INGEST_POLL_INTERVAL
from brain.database import DatabaseSwappedError, transaction
from brain.utils.jev import (
    JevDecision,
    JevError,
    categorize,
    categorization_backend,
    category_choices,
    redact_jev_secrets,
    sanitize_retry_after_seconds,
)

logger = logging.getLogger("categorization")

_STALE_AFTER_SECONDS = int(os.environ.get("JEV_STALE_AFTER_SECONDS", "900"))
_MAX_ATTEMPTS = max(1, int(os.environ.get("JEV_MAX_ATTEMPTS", "5")))
_BACKOFF_BASE_SECONDS = float(os.environ.get("JEV_BACKOFF_BASE_SECONDS", "30"))
_BACKOFF_MAX_SECONDS = float(os.environ.get("JEV_BACKOFF_MAX_SECONDS", "3600"))
_BACKOFF_JITTER_RATIO = float(os.environ.get("JEV_BACKOFF_JITTER_RATIO", "0.2"))
_ATTEMPT_RETENTION_PER_JOB = int(
    os.environ.get("JEV_ATTEMPT_RETENTION_PER_JOB", "20")
)
_PROVIDER = "jev"


def _current_provider() -> str:
    """Provider attribution for state/attempts, from the configured backend.

    ``CATEGORIZATION_BACKEND=jev`` (the default) yields ``"jev"``, so all
    persisted rows and pause-isolation keys are unchanged for Jev users.
    """
    return categorization_backend()
# Existing persisted reasons distinguish revivable content changes from curation.
# Unknown supersessions fail closed; only the authenticated retry may override.
_CONTENT_CHANGED_REASON = "note content hash changed; superseded by current content version"
_RETRY_CONTENT_CHANGED_REASON = "job content hash no longer matches the note's current content hash"
_CONTENT_SUPERSESSION_REASONS = (_CONTENT_CHANGED_REASON, _RETRY_CONTENT_CHANGED_REASON)

# The single definition of "a note's latest categorization job": newest
# updated_at first, id as tiebreaker for same-instant writes. brain/api/notes.py
# (single-note read) and brain/api/search.py (bulk read) must both order by
# this exact clause -- a hash-churn retry can revive an OLDER job row back to
# pending while a newer, now-superseded job row still has a larger id, so
# MAX(id) and this ordering disagree on which job is "latest".
LATEST_JOB_ORDER_BY_SQL = "updated_at DESC, id DESC"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _retry_jitter(delay: float) -> float:
    return random.uniform(0.0, delay * _BACKOFF_JITTER_RATIO)


def _safe_error(value: Any) -> str:
    return redact_jev_secrets(value)[:1000]


def _retry_delay_seconds(
    attempt_no: int, retry_after_seconds: Optional[float] = None
) -> float:
    exponential = min(
        _BACKOFF_MAX_SECONDS,
        _BACKOFF_BASE_SECONDS * (2 ** max(0, attempt_no - 1)),
    )
    delay = exponential + _retry_jitter(exponential)
    safe_retry_after = sanitize_retry_after_seconds(retry_after_seconds)
    if safe_retry_after is not None:
        delay = max(delay, safe_retry_after)
    return delay


def note_content_hash(title: str, body: str) -> str:
    """Return the stable version key for a note's title and body."""
    return hashlib.sha256(f"{title}\x00{body}".encode("utf-8")).hexdigest()


def ensure_pending_job(
    conn: Any,
    note_id: str,
    content_hash: str,
    *,
    reason: str,
    allow_capped_failed: bool = False,
    allow_curated_superseded: bool = False,
    baseline_category: Optional[str] = None,
) -> Dict[str, Any]:
    """Ensure queue work without adopting a category changed by curation."""
    if baseline_category is None:
        previous = conn.execute(
            f"SELECT baseline_category FROM categorization_jobs WHERE note_id = ? "
            f"ORDER BY {LATEST_JOB_ORDER_BY_SQL} LIMIT 1",
            (note_id,),
        ).fetchone()
        # No history: only fresh ingest may authorize a labelled baseline.
        baseline_category = previous["baseline_category"] if previous else "unsorted"
    now = datetime.now(timezone.utc).isoformat()
    cursor = conn.execute(
        """INSERT OR IGNORE INTO categorization_jobs
             (note_id, content_hash, baseline_category, status, created_at, updated_at)
           SELECT id, ?, category, 'pending', ?, ? FROM notes
            WHERE id = ? AND category = ?
              -- A curation supersession (any reason that is not a content
              -- change) means a human or script owns this note's kind, even
              -- when it kept the baseline kind; new content versions must not
              -- reopen it to Jev. Admin retry is the explicit override.
              AND (? OR NOT EXISTS (
                  SELECT 1 FROM categorization_jobs cj
                   WHERE cj.note_id = notes.id
                     AND cj.status = 'superseded'
                     AND COALESCE(cj.error, '') NOT IN (?, ?)
              ))""",
        (
            content_hash, now, now, note_id, baseline_category,
            1 if allow_curated_superseded else 0,
            *_CONTENT_SUPERSESSION_REASONS,
        ),
    )
    if cursor.rowcount == 1:
        return {
            "id": int(cursor.lastrowid),
            "status": "pending",
            "action": "inserted",
        }

    row = conn.execute(
        """SELECT id, status, attempt_count, baseline_category, error
             FROM categorization_jobs
            WHERE note_id = ? AND content_hash = ?""",
        (note_id, content_hash),
    ).fetchone()
    if row is None:
        return {"id": None, "status": None, "action": "unchanged"}

    if row["status"] not in {"failed", "superseded"}:
        return {
            "id": int(row["id"]),
            "status": row["status"],
            "action": "unchanged",
        }
    if (
        row["status"] == "failed"
        and int(row["attempt_count"] or 0) >= _MAX_ATTEMPTS
        and not allow_capped_failed
    ):
        return {
            "id": int(row["id"]),
            "status": row["status"],
            "action": "unchanged",
        }

    if (
        row["status"] == "superseded"
        and row["error"] not in _CONTENT_SUPERSESSION_REASONS
        and not allow_curated_superseded
    ):
        return {"id": int(row["id"]), "status": row["status"], "action": "unchanged"}

    note = conn.execute(
        "SELECT category FROM notes WHERE id = ?", (note_id,)
    ).fetchone()
    if note is None or note["category"] != row["baseline_category"]:
        return {
            "id": int(row["id"]),
            "status": row["status"],
            "action": "unchanged",
        }

    changed = conn.execute(
        """UPDATE categorization_jobs
              SET status = 'pending', primary_tag = NULL, category = NULL,
                  secondary_tags = '[]', confidence = NULL, provider = NULL,
                  raw_response = NULL, error = NULL,
                  processing_started_at = NULL, completed_at = NULL,
                  next_eligible_at = NULL, updated_at = ?
            WHERE id = ? AND status = ?""",
        (now, row["id"], row["status"]),
    ).rowcount
    if changed != 1:
        current = conn.execute(
            "SELECT status FROM categorization_jobs WHERE id = ?", (row["id"],)
        ).fetchone()
        return {
            "id": int(row["id"]),
            "status": current["status"],
            "action": "unchanged",
        }

    conn.execute(
        """INSERT OR IGNORE INTO categorization_attempts
             (job_id, attempt_no, status, provider, raw_response,
              started_at, finished_at)
           VALUES (?, 0, 'completed', 'admin', ?, ?, ?)""",
        (
            row["id"],
            _raw_json({"revive_reason": reason}),
            now,
            now,
        ),
    )
    _prune_attempt_history(conn, int(row["id"]))
    return {"id": int(row["id"]), "status": "pending", "action": "revived"}


def enqueue_categorization(
    conn: Any, *, note_id: str, title: str, body: str, now: str,
    baseline_category: Optional[str] = None,
) -> Optional[int]:
    """Create one idempotent job for the exact note version."""
    content_hash = note_content_hash(title, body)
    result = ensure_pending_job(
        conn,
        note_id,
        content_hash,
        reason="enqueue requested for current note content",
        baseline_category=baseline_category,
    )
    if result["action"] == "inserted":
        conn.execute(
            """UPDATE categorization_jobs
                  SET created_at = ?, updated_at = ?
                WHERE id = ?""",
            (now, now, result["id"]),
        )
    if result["action"] in {"inserted", "revived"}:
        return int(result["id"])
    return None


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in {"1", "true", "yes", "on"}


def _remote_enabled() -> bool:
    """Fail-closed opt-in.

    The legacy ``jev`` backend always requires explicit ``JEV_REMOTE_ENABLED=1``
    so enabling generic ``CATEGORIZATION_ENABLED=1`` never silently sends notes
    to Jev/OpenRouter while ``JEV_REMOTE_ENABLED`` is off. Non-``jev`` backends
    accept either ``CATEGORIZATION_ENABLED=1`` or ``JEV_REMOTE_ENABLED=1``.
    """
    if categorization_backend() == "jev":
        return _env_flag("JEV_REMOTE_ENABLED")
    return _env_flag("CATEGORIZATION_ENABLED") or _env_flag("JEV_REMOTE_ENABLED")


def categorization_enabled() -> bool:
    """Single backend-aware readiness predicate shared with ingest.

    True when remote categorization is opted in AND the selected backend
    can run: the legacy ``jev`` backend additionally needs a non-blank
    ``JEV_API_KEY``; any other backend (local openai-compat, a CLI
    agent, ...) does not. ``ingest_worker`` enqueues through this exact
    predicate so a note is never enqueued for a backend that will not run.
    """
    if not _remote_enabled():
        return False
    if categorization_backend() == "jev":
        return bool(os.environ.get("JEV_API_KEY", "").strip())
    return True


def _categorization_ready() -> bool:
    """Poll only when opted in and the selected backend can run."""
    return categorization_enabled()


def _claim_next_job() -> Optional[Dict[str, Any]]:
    """Atomically reclaim stale work and claim one pending job."""
    now_dt = _utcnow()
    now = now_dt.isoformat()
    stale_before = (now_dt - timedelta(seconds=_STALE_AFTER_SECONDS)).isoformat()
    stale_error = "reclaimed stale processing job"

    with transaction() as conn:
        # Close the previous append-only attempt before making its job
        # claimable again. Otherwise every stale reclaim leaves an attempt
        # permanently reporting "processing" even after a later retry ends.
        conn.execute(
            """UPDATE categorization_attempts
                  SET status = 'failed', error = ?, finished_at = ?
                WHERE status = 'processing'
                  AND EXISTS (
                      SELECT 1
                        FROM categorization_jobs cj
                       WHERE cj.id = categorization_attempts.job_id
                         AND cj.status = 'processing'
                         AND COALESCE(
                             cj.processing_started_at,
                             cj.updated_at,
                             cj.created_at
                         ) < ?
                  )""",
            (stale_error, now, stale_before),
        )
        conn.execute(
            """UPDATE categorization_jobs
                  SET status = 'pending', processing_started_at = NULL,
                      error = ?, updated_at = ?, completed_at = NULL,
                      next_eligible_at = ?
                WHERE status = 'processing'
                  AND attempt_count < ?
                  AND COALESCE(processing_started_at, updated_at, created_at) < ?""",
            (stale_error, now, now, _MAX_ATTEMPTS, stale_before),
        )
        conn.execute(
            """UPDATE categorization_jobs
                  SET status = 'failed', processing_started_at = NULL,
                      error = ?, updated_at = ?, completed_at = ?,
                      next_eligible_at = NULL
                WHERE status = 'processing'
                  AND attempt_count >= ?
                  AND COALESCE(processing_started_at, updated_at, created_at) < ?""",
            (
                f"{stale_error}; retry limit reached ({_MAX_ATTEMPTS})",
                now,
                now,
                _MAX_ATTEMPTS,
                stale_before,
            ),
        )
        # Scripts and other out-of-band writers can curate or delete notes
        # without retiring their queue entries. Sweep reclaimed leases too,
        # even when the provider is paused, retaining the same admin evidence.
        obsolete = conn.execute(
            """SELECT id FROM categorization_jobs cj
                WHERE cj.status = 'pending'
                  AND NOT EXISTS (
                      SELECT 1 FROM notes n
                       WHERE n.id = cj.note_id AND n.category = cj.baseline_category
                  )
                ORDER BY cj.id LIMIT 100"""
        ).fetchall()
        reason = "superseded by out-of-band category change or note deletion"
        for job in obsolete:
            updated = conn.execute(
                """UPDATE categorization_jobs
                      SET status = 'superseded', error = ?,
                          raw_response = COALESCE(raw_response, ?),
                          updated_at = ?, completed_at = COALESCE(completed_at, ?)
                    WHERE id = ? AND status = 'pending'""",
                (reason, _raw_json(_supersession_payload(reason)), now, now, job["id"]),
            ).rowcount
            if updated == 1:
                _record_admin_supersession(conn, job_id=job["id"], reason=reason, now=now)

        conn.execute(
            """UPDATE categorization_jobs
                  SET status = 'failed', error = ?, updated_at = ?,
                      completed_at = ?, next_eligible_at = NULL
                WHERE status = 'pending' AND attempt_count >= ?""",
            (
                f"retry limit reached ({_MAX_ATTEMPTS})",
                now,
                now,
                _MAX_ATTEMPTS,
            ),
        )

        provider_state = conn.execute(
            "SELECT not_before FROM categorization_provider_state WHERE provider = ?",
            (_current_provider(),),
        ).fetchone()
        if (
            provider_state is not None
            and provider_state["not_before"] is not None
            and provider_state["not_before"] > now
        ):
            return None

        row = conn.execute(
            """SELECT cj.*, n.title, n.body
                 FROM categorization_jobs cj
                 JOIN notes n ON n.id = cj.note_id
                WHERE cj.status = 'pending'
                  AND n.category = cj.baseline_category
                  AND cj.attempt_count < ?
                  AND (cj.next_eligible_at IS NULL OR cj.next_eligible_at <= ?)
                ORDER BY cj.created_at, cj.id
                LIMIT 1""",
            (_MAX_ATTEMPTS, now),
        ).fetchone()
        if row is None:
            return None

        attempt_count = int(row["attempt_count"] or 0) + 1
        attempt_no = int(row["last_attempt_no"] or 0) + 1
        changed = conn.execute(
            """UPDATE categorization_jobs
                  SET status = 'processing', processing_started_at = ?,
                      attempt_count = ?, last_attempt_no = ?, updated_at = ?, error = NULL,
                      next_eligible_at = NULL
                WHERE id = ? AND status = 'pending'
                  AND attempt_count = ?
                  AND (next_eligible_at IS NULL OR next_eligible_at <= ?)
                  AND attempt_count < ?""",
            (
                now,
                attempt_count,
                attempt_no,
                now,
                row["id"],
                attempt_count - 1,
                now,
                _MAX_ATTEMPTS,
            ),
        ).rowcount
        if changed != 1:
            return None

        conn.execute(
            """INSERT INTO categorization_attempts
                 (job_id, attempt_no, status, provider, started_at)
               VALUES (?, ?, 'processing', ?, ?)""",
            (row["id"], attempt_no, _current_provider(), now),
        )
        _prune_attempt_history(conn, int(row["id"]))
        job = dict(row)
        job["attempt_no"] = attempt_no
        job["attempt_count"] = attempt_count
        job["processing_started_at"] = now
        return job


def _tags_with_kind(existing_raw: Any, choice: str) -> list[str]:
    try:
        existing = json.loads(existing_raw or "[]")
    except (TypeError, ValueError):
        existing = []
    if not isinstance(existing, list):
        existing = []

    primary = f"kind:{choice}"
    out = [primary]
    seen = {primary}
    for tag in existing:
        if not isinstance(tag, str) or not tag or tag.lower().startswith("kind:"):
            continue
        if tag not in seen:
            seen.add(tag)
            out.append(tag)
    return out


def _raw_json(raw_response: Optional[dict]) -> Optional[str]:
    if raw_response is None:
        return None

    def redact(value: Any) -> Any:
        if isinstance(value, str):
            return redact_jev_secrets(value)
        if isinstance(value, dict):
            return {
                redact_jev_secrets(key): redact(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [redact(item) for item in value]
        return value

    return json.dumps(redact(raw_response), ensure_ascii=False)


def _decision_evidence(decision: JevDecision) -> dict:
    """Return the allowlisted provider evidence safe for durable storage."""
    evidence: dict[str, Any] = {
        "choice": decision.choice,
        "confidence": decision.confidence,
    }
    if decision.model:
        evidence["model"] = redact_jev_secrets(decision.model)[:200]
    if decision.request_id:
        evidence["request_id"] = redact_jev_secrets(decision.request_id)[:200]
    return evidence


def _supersession_payload(
    reason: str, raw_response: Optional[dict] = None
) -> dict:
    payload: dict = {"supersession_reason": reason}
    if raw_response is not None:
        payload["jev_response"] = raw_response
    return payload


def _record_admin_supersession(
    conn: Any, *, job_id: int, reason: str, now: str
) -> None:
    """Append one non-provider attempt recording a curation supersession."""
    payload = _raw_json(_supersession_payload(reason))
    admin_attempt_no = conn.execute(
        """SELECT COALESCE(
                      MIN(CASE WHEN attempt_no < 0 THEN attempt_no END), 0
                  ) - 1 AS attempt_no
             FROM categorization_attempts
            WHERE job_id = ?""",
        (job_id,),
    ).fetchone()["attempt_no"]
    conn.execute(
        """INSERT INTO categorization_attempts
             (job_id, attempt_no, status, provider, raw_response, error,
              started_at, finished_at)
           VALUES (?, ?, 'superseded', 'curation', ?, ?, ?, ?)""",
        (job_id, admin_attempt_no, payload, reason, now, now),
    )
    _prune_attempt_history(conn, job_id)


def _record_admin_retry_reset(conn: Any, *, job_id: int, now: str) -> None:
    """Append one human-authorized attempt-budget reset event."""
    admin_attempt_no = conn.execute(
        """SELECT COALESCE(
                      MIN(CASE WHEN attempt_no < 0 THEN attempt_no END), 0
                  ) - 1 AS attempt_no
             FROM categorization_attempts
            WHERE job_id = ?""",
        (job_id,),
    ).fetchone()["attempt_no"]
    reason = "manual retry reset attempt budget"
    conn.execute(
        """INSERT INTO categorization_attempts
             (job_id, attempt_no, status, provider, raw_response, error,
              started_at, finished_at)
           VALUES (?, ?, 'completed', 'admin', ?, NULL, ?, ?)""",
        (
            job_id,
            admin_attempt_no,
            _raw_json({"retry_reason": reason}),
            now,
            now,
        ),
    )
    _prune_attempt_history(conn, job_id)


def supersede_categorizations_for_note(
    conn: Any, *, note_id: str, reason: str, now: str
) -> int:
    """Supersede queue state after a manual category write.

    The caller owns the transaction so the note update and every job transition
    commit together. Negative attempt numbers record supersession events,
    attempt zero is reserved for revival, and provider attempts start at one.
    """
    # Curation also retires older content versions already superseded by hash
    # churn, so reverting the body cannot resurrect pre-curation work.
    rows = conn.execute(
        """SELECT id, status, attempt_count
             FROM categorization_jobs
            WHERE note_id = ?
              AND (status != 'superseded' OR error IN (?, ?))""",
        (note_id, *_CONTENT_SUPERSESSION_REASONS),
    ).fetchall()
    payload = _raw_json(_supersession_payload(reason))
    changed = 0
    for row in rows:
        updated = conn.execute(
            """UPDATE categorization_jobs
                  SET status = 'superseded', error = ?,
                      raw_response = COALESCE(raw_response, ?),
                      updated_at = ?, completed_at = COALESCE(completed_at, ?)
                WHERE id = ? AND status = ?""",
            (reason, payload, now, now, row["id"], row["status"]),
        ).rowcount
        if updated != 1:
            continue
        changed += 1
        if row["status"] == "processing":
            conn.execute(
                """UPDATE categorization_attempts
                      SET status = 'superseded', error = ?, finished_at = ?
                    WHERE job_id = ? AND status = 'processing'""",
                (reason, now, row["id"]),
            )
        _record_admin_supersession(
            conn, job_id=row["id"], reason=reason, now=now
        )
    return changed


def _supersede_processing_job(
    conn: Any,
    job: Dict[str, Any],
    *,
    reason: str,
    now: str,
    provider: str,
    raw_response: Optional[dict] = None,
) -> bool:
    """Close only the current lease as superseded and retain its evidence."""
    payload = _supersession_payload(reason, raw_response)
    changed = conn.execute(
        """UPDATE categorization_jobs
              SET status = 'superseded', provider = ?, raw_response = ?,
                  error = ?, updated_at = ?, completed_at = ?
            WHERE id = ? AND note_id = ? AND status = 'processing'
              AND content_hash = ? AND attempt_count = ?""",
        (
            provider,
            _raw_json(payload),
            reason,
            now,
            now,
            job["id"],
            job["note_id"],
            job["content_hash"],
            job["attempt_count"],
        ),
    ).rowcount
    if changed != 1:
        return False
    if not _finish_attempt(
        conn,
        job,
        status="superseded",
        provider=provider,
        raw_response=payload,
        error=reason,
        finished_at=now,
    ):
        raise JevError("current categorization attempt row is missing")
    return True


def _finish_attempt(
    conn: Any,
    job: Dict[str, Any],
    *,
    status: str,
    provider: Optional[str] = None,
    raw_response: Optional[dict] = None,
    error: Optional[str] = None,
    finished_at: str,
) -> bool:
    safe_error = _safe_error(error) if error is not None else None
    safe_provider = redact_jev_secrets(provider or _current_provider())
    changed = conn.execute(
        """UPDATE categorization_attempts
              SET status = ?, provider = ?, raw_response = ?, error = ?,
                  finished_at = ?
            WHERE job_id = ? AND attempt_no = ? AND status = 'processing'""",
        (
            status,
            safe_provider,
            _raw_json(raw_response),
            safe_error,
            finished_at,
            job["id"],
            job["attempt_no"],
        ),
    ).rowcount
    if changed == 1:
        _prune_attempt_history(conn, int(job["id"]))
    return changed == 1


def _prune_attempt_history(conn: Any, job_id: int) -> int:
    """Bound one job's history to the newest rows by insertion order."""
    keep = max(1, _ATTEMPT_RETENTION_PER_JOB)
    return conn.execute(
        """DELETE FROM categorization_attempts
            WHERE job_id = ?
              AND id NOT IN (
                  SELECT id FROM categorization_attempts
                   WHERE job_id = ?
                   ORDER BY id DESC
                   LIMIT ?
              )""",
        (job_id, job_id, keep),
    ).rowcount


def _mark_failed(
    job: Dict[str, Any],
    error: str,
    raw_response: Optional[dict] = None,
    *,
    provider_pause_delay: Optional[float] = None,
) -> None:
    """Terminally fail the still-current attempt without provider response data."""
    now_dt = _utcnow()
    now = now_dt.isoformat()
    short_error = _safe_error(error)
    with transaction() as conn:
        changed = conn.execute(
            """UPDATE categorization_jobs
                  SET status = 'failed', error = ?, raw_response = ?,
                      provider = ?, updated_at = ?, completed_at = NULL
                WHERE id = ? AND status = 'processing'
                  AND content_hash = ? AND attempt_count = ?""",
            (
                short_error,
                None,
                _current_provider(),
                now,
                job["id"],
                job["content_hash"],
                job["attempt_count"],
            ),
        ).rowcount
        if changed != 1:
            return
        if not _finish_attempt(
            conn,
            job,
            status="failed",
            raw_response=None,
            error=short_error,
            finished_at=now,
        ):
            raise JevError("current categorization attempt row is missing")
        if provider_pause_delay is not None:
            _persist_provider_pause(conn, provider_pause_delay, now_dt)


def _requeue_transient_failure(
    job: Dict[str, Any],
    error: str,
    *,
    retry_after_seconds: Optional[float] = None,
    pause_provider: bool = False,
    preserve_attempt_budget: bool = False,
) -> float:
    """Persist a bounded retry delay, or dead-letter at the attempt cap.

    ``preserve_attempt_budget`` (HTTP 402 billing pauses) never consumes the
    attempt budget and never dead-letters: the claimed attempt is refunded
    (``attempt_count = MAX(0, attempt_count - 1)``) when the job returns to
    pending, so a topped-up provider resumes draining with no restart.
    """
    delay = _retry_delay_seconds(int(job["attempt_count"]), retry_after_seconds)
    if not preserve_attempt_budget and int(job["attempt_count"]) >= _MAX_ATTEMPTS:
        _mark_failed(
            job,
            f"{_safe_error(error)}; retry limit reached ({_MAX_ATTEMPTS})",
            provider_pause_delay=delay if pause_provider else None,
        )
        return delay
    now_dt = _utcnow()
    now = now_dt.isoformat()
    next_eligible_at = (now_dt + timedelta(seconds=delay)).isoformat()
    short_error = _safe_error(error)
    with transaction() as conn:
        changed = conn.execute(
            """UPDATE categorization_jobs
                  SET status = 'pending', error = ?, raw_response = NULL,
                      provider = ?, processing_started_at = NULL,
                      attempt_count = MAX(0, attempt_count - ?),
                      updated_at = ?, completed_at = NULL,
                      next_eligible_at = ?
                WHERE id = ? AND status = 'processing'
                  AND content_hash = ? AND attempt_count = ?""",
            (
                short_error,
                _current_provider(),
                1 if preserve_attempt_budget else 0,
                now,
                next_eligible_at,
                job["id"],
                job["content_hash"],
                job["attempt_count"],
            ),
        ).rowcount
        if changed != 1:
            return delay
        if not _finish_attempt(
            conn,
            job,
            status="failed",
            raw_response=None,
            error=short_error,
            finished_at=now,
        ):
            raise JevError("current categorization attempt row is missing")
        if pause_provider:
            _persist_provider_pause(conn, delay, now_dt)
    return delay


def _persist_provider_pause(
    conn: Any, delay_seconds: float, now_dt: datetime
) -> None:
    """Extend the provider-wide UTC not-before gate without shortening it."""
    now = now_dt.isoformat()
    not_before = (now_dt + timedelta(seconds=delay_seconds)).isoformat()
    conn.execute(
        """INSERT INTO categorization_provider_state
             (provider, not_before, updated_at)
           VALUES (?, ?, ?)
           ON CONFLICT(provider) DO UPDATE SET
               not_before = CASE
                   WHEN categorization_provider_state.not_before IS NULL
                     OR categorization_provider_state.not_before < excluded.not_before
                   THEN excluded.not_before
                   ELSE categorization_provider_state.not_before
               END,
               updated_at = excluded.updated_at""",
        (_current_provider(), not_before, now),
    )


def _apply_decision(job: Dict[str, Any], decision: JevDecision) -> None:
    """Apply a decision only while this exact job attempt remains eligible."""
    now = datetime.now(timezone.utc).isoformat()
    if decision.choice not in category_choices():
        raise JevError("invalid categorization kind")
    confident = (
        decision.confidence >= float(os.environ.get("JEV_MIN_CONFIDENCE", "0.55"))
        and decision.choice != "unsorted"
    )
    status = "completed" if confident else "kept_legacy"
    outcome = (
        "kept-legacy-unsorted" if decision.choice == "unsorted"
        else "kept-legacy-low-confidence"
    )
    if confident:
        outcome = (
            "overridden" if decision.choice != job["baseline_category"] else "confirmed-same"
        )
    evidence = {
        **_decision_evidence(decision),
        "baseline_category": job["baseline_category"],
        "outcome": outcome,
    }
    provider = redact_jev_secrets(
        f"{_current_provider()}:{decision.model or 'unknown'}"
    )

    with transaction() as conn:
        # Acquire the write lock and prove eligibility before reading the note.
        # This serializes against /ingest/reclassify, whose category write and
        # supersession use the same transaction boundary.
        changed = conn.execute(
            """UPDATE categorization_jobs
                  SET updated_at = updated_at
                WHERE id = ? AND note_id = ? AND status = 'processing'
                  AND content_hash = ? AND attempt_count = ?""",
            (
                job["id"],
                job["note_id"],
                job["content_hash"],
                job["attempt_count"],
            ),
        ).rowcount
        if changed != 1:
            raise JevError("categorization job is no longer eligible for apply")

        note = conn.execute(
            "SELECT title, body, tags, category FROM notes WHERE id = ?",
            (job["note_id"],),
        ).fetchone()
        if note is None:
            raise JevError(f"note disappeared while categorizing: {job['note_id']}")
        if note["category"] != job["baseline_category"]:
            _supersede_processing_job(
                conn,
                job,
                reason=(
                    "note category was curated while categorization was in flight: "
                    f"{note['category']}"
                ),
                now=now,
                provider=provider,
                raw_response=evidence,
            )
            return

        current_hash = note_content_hash(note["title"], note["body"])
        if current_hash != job["content_hash"]:
            reason = _CONTENT_CHANGED_REASON
            if not _supersede_processing_job(
                conn,
                job,
                reason=reason,
                now=now,
                provider=provider,
                raw_response=evidence,
            ):
                raise JevError("categorization job is no longer eligible for supersession")
            ensure_pending_job(
                conn,
                job["note_id"],
                current_hash,
                reason="content changed while an earlier version was processing",
                baseline_category=job["baseline_category"],
            )
            return

        changed = conn.execute(
            """UPDATE categorization_jobs
                  SET status = ?, primary_tag = ?, category = ?,
                      confidence = ?, provider = ?, raw_response = ?,
                      error = NULL, updated_at = ?, completed_at = ?
                WHERE id = ? AND note_id = ? AND status = 'processing'
                  AND content_hash = ? AND attempt_count = ?""",
            (
                status,
                f"kind:{decision.choice}" if confident else None,
                decision.choice if confident else None,
                decision.confidence,
                provider,
                _raw_json(evidence),
                now,
                now,
                job["id"],
                job["note_id"],
                job["content_hash"],
                job["attempt_count"],
            ),
        ).rowcount
        if changed != 1:
            raise JevError("categorization job is no longer eligible for apply")

        if confident and decision.choice != note["category"]:
            tags = _tags_with_kind(note["tags"], decision.choice)
            tags_json = json.dumps(tags, ensure_ascii=False)
            note_changed = conn.execute(
                """UPDATE notes
                      SET category = ?, tags = ?, updated_at = ?
                    WHERE id = ?""",
                (decision.choice, tags_json, now, job["note_id"]),
            ).rowcount
            if note_changed != 1:
                raise JevError(f"note disappeared while categorizing: {job['note_id']}")
            conn.execute(
                "UPDATE chunks SET tags = ? WHERE note_id = ?",
                (tags_json, job["note_id"]),
            )
            # Non-HTTP background worker: it cannot reject the note, so a
            # malformed expiry maps to the expired sentinel (VX2.2 list).
            from brain.note_visibility import EXPIRED_SENTINEL
            from brain.valid_until_backfill import sync_note_expiry

            try:
                sync_note_expiry(conn, job["note_id"], tags)
            except ValueError:
                conn.execute(
                    "UPDATE notes SET valid_until = ? WHERE id = ?",
                    (EXPIRED_SENTINEL, job["note_id"]),
                )
            conn.execute(
                "UPDATE categorization_jobs SET secondary_tags = ? WHERE id = ?",
                (json.dumps(tags[1:], ensure_ascii=False), job["id"]),
            )
            from brain.utils.anchor import sync_category_hub

            sync_category_hub(
                conn,
                job["note_id"],
                note["category"],
                decision.choice,
                now,
            )
        if not _finish_attempt(
            conn,
            job,
            status=status,
            provider=provider,
            raw_response=evidence,
            finished_at=now,
        ):
            raise JevError("current categorization attempt row is missing")


async def process_categorization_job(
    job: Dict[str, Any],
    categorizer: Optional[Callable[[str, str], JevDecision]] = None,
) -> Optional[float]:
    """Categorize one claimed job; an injected callable keeps tests offline."""
    fn = categorizer or (lambda title, body: categorize(title, body))
    decision: Optional[JevDecision] = None
    try:
        decision = await asyncio.to_thread(fn, job["title"], job["body"])
        _apply_decision(job, decision)
        return None
    except DatabaseSwappedError as exc:
        safe_error = _safe_error(exc)
        logger.warning(
            "categorization hit a DB swap job=%s; requeueing: %s",
            job.get("id"),
            safe_error,
        )
        _requeue_transient_failure(job, safe_error)
        return None
    except JevError as exc:
        safe_error = _safe_error(exc)
        logger.warning(
            "categorization failed job=%s class=%s status=%s request_id=%s: %s",
            job.get("id"),
            exc.error_class,
            exc.status_code,
            exc.request_id,
            safe_error,
        )
        if exc.transient:
            pause_provider = exc.status_code in {402, 429}
            delay = _requeue_transient_failure(
                job,
                safe_error,
                retry_after_seconds=exc.retry_after_seconds,
                pause_provider=pause_provider,
                preserve_attempt_budget=exc.status_code == 402,
            )
            if pause_provider and delay > 0:
                return delay
            return None
        _mark_failed(job, safe_error)
        return None
    except Exception as exc:  # a per-job failure must not stop the queue
        safe_error = _safe_error(exc)
        logger.warning("categorization failed job=%s: %s", job.get("id"), safe_error)
        _mark_failed(job, safe_error)
        return None


def revive_billing_failed_jobs(*, batch_size: int = 200) -> int:
    """Revive historical HTTP 402 failures back to pending for a topped-up provider.

    Only rows whose note still sits at the job's baseline category and whose
    content hash still matches the current note version are revived, so a
    curated or edited note is never reopened by a billing recovery sweep.
    Acquires an immediate write lock per bounded batch to avoid TOCTOU races
    with concurrent note edits. Returns the number of jobs revived.
    """
    now = _utcnow().isoformat()
    revived = 0
    limit = max(1, int(batch_size))
    last_id = 0
    while True:
        with transaction(immediate=True) as conn:
            rows = conn.execute(
                """SELECT cj.id, cj.content_hash, cj.baseline_category,
                          n.title, n.body, n.category AS note_category
                     FROM categorization_jobs cj
                     JOIN notes n ON n.id = cj.note_id
                    WHERE cj.id > ?
                      AND cj.status = 'failed'
                      AND cj.error LIKE '%HTTP 402%'
                      AND n.category = cj.baseline_category
                    ORDER BY cj.id ASC
                    LIMIT ?""",
                (last_id, limit),
            ).fetchall()
            if not rows:
                break
            last_id = int(rows[-1]["id"])
            for row in rows:
                if note_content_hash(row["title"], row["body"]) != row["content_hash"]:
                    continue
                changed = conn.execute(
                    """UPDATE categorization_jobs
                          SET status = 'pending', attempt_count = 0,
                              next_eligible_at = NULL, error = NULL,
                              processing_started_at = NULL, completed_at = NULL,
                              updated_at = ?
                        WHERE id = ? AND status = 'failed'
                          AND error LIKE '%HTTP 402%'""",
                    (now, row["id"]),
                ).rowcount
                revived += changed
            if len(rows) < limit:
                break
    return revived


def requeue_failed_job(job_id: int) -> bool:
    """Compatibility wrapper for callers that only need a retry boolean."""
    return bool(prepare_categorization_retry(job_id).get("requeued"))


def prepare_categorization_retry(job_id: int) -> Dict[str, Any]:
    """Validate a retry and explicitly reset its bounded attempt budget.

    Resetting the budget intentionally bypasses the dead-letter cap. Provider
    attempt numbers remain monotonic, prior terminal evidence is retained, and
    a negative-numbered admin event records the human-authorized reset.
    """
    now = _utcnow().isoformat()
    with transaction() as conn:
        row = conn.execute(
            """SELECT cj.*, n.title, n.body, n.category AS note_category
                 FROM categorization_jobs cj
                 JOIN notes n ON n.id = cj.note_id
                WHERE cj.id = ?""",
            (job_id,),
        ).fetchone()
        if row is None:
            return {"requeued": False, "reason": "missing"}
        if row["note_category"] != row["baseline_category"]:
            return {
                "requeued": False,
                "reason": "curated",
                "message": "note category is curated; categorization retry is disabled",
                "note_category": row["note_category"],
            }

        current_hash = note_content_hash(row["title"], row["body"])
        if current_hash != row["content_hash"]:
            reason = _RETRY_CONTENT_CHANGED_REASON
            if row["status"] != "superseded":
                conn.execute(
                    """UPDATE categorization_jobs
                          SET status = 'superseded', error = ?, updated_at = ?,
                              completed_at = COALESCE(completed_at, ?)
                        WHERE id = ?""",
                    (reason, now, now, job_id),
                )
                if row["status"] == "processing":
                    conn.execute(
                        """UPDATE categorization_attempts
                              SET status = 'superseded', error = ?, finished_at = ?
                            WHERE job_id = ? AND status = 'processing'""",
                        (reason, now, job_id),
                    )
                _record_admin_supersession(
                    conn, job_id=job_id, reason=reason, now=now
                )

            current = ensure_pending_job(
                conn,
                row["note_id"],
                current_hash,
                reason="retry found a different current note content version",
                baseline_category=row["baseline_category"],
            )
            return {
                "requeued": False,
                "reason": "content_hash_mismatch",
                "message": reason,
                "current_job_id": current["id"],
                "current_job_status": current["status"],
            }

        current = ensure_pending_job(
            conn,
            row["note_id"],
            current_hash,
            reason="retry requested for current note content version",
            allow_capped_failed=True,
            allow_curated_superseded=True,
        )
        if current["action"] != "revived":
            return {"requeued": False, "reason": "not_failed"}
        conn.execute(
            """UPDATE categorization_jobs
                  SET attempt_count = 0, next_eligible_at = NULL
                WHERE id = ? AND status = 'pending'""",
            (job_id,),
        )
        _record_admin_retry_reset(conn, job_id=job_id, now=now)
        return {"requeued": True, "reason": None}


async def categorization_loop() -> None:
    """Poll only after remote opt-in and the selected backend is ready.

    The legacy `jev` backend additionally requires a nonblank JEV_API_KEY;
    non-Jev backends (local openai-compat, CLI agents) do not.
    """
    revived_historical_402 = False
    while True:
        try:
            if not _categorization_ready():
                await asyncio.sleep(INGEST_POLL_INTERVAL)
                continue

            if not revived_historical_402:
                try:
                    revived = revive_billing_failed_jobs()
                    if revived:
                        logger.info(
                            "revived %d historical HTTP 402 categorization job(s)",
                            revived,
                        )
                except Exception:
                    logger.warning(
                        "historical HTTP 402 revival sweep failed", exc_info=True
                    )
                revived_historical_402 = True

            job = _claim_next_job()
            if job is None:
                await asyncio.sleep(INGEST_POLL_INTERVAL)
                continue
            global_pause = await process_categorization_job(job)
            if global_pause:
                await asyncio.sleep(global_pause)
        except Exception:
            logger.exception("categorization loop error")
            await asyncio.sleep(INGEST_POLL_INTERVAL)
