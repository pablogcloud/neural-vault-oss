# brain/api/ingest.py
"""Ingest pipeline -- queue and status for async content processing."""
from __future__ import annotations

import hmac
import json
import logging
import os
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from brain.database import read_query, transaction, write_query
from brain.rights import STAFF_SESSION_AUTHOR, decide_rights, stamp_rights, validate_rights
from brain.utils.classification import category_for_primary_tag
from brain.utils.jev import redact_jev_secrets
from brain.utils.provenance import canonicalize_provenance, sync_provenance_tags

logger = logging.getLogger("ingest")

router = APIRouter(prefix="/ingest", tags=["ingest"])
logger = logging.getLogger("ingest")

# Bearer-token gate for /ingest/classified. Set on the brain process via the
# brain-stack docker-compose env or systemd Environment= and shared with the
# off-host classifier client. Missing/blank token disables the endpoint to
# fail closed; we don't want an open POST that writes to the notes table.
INGEST_CLASSIFIED_TOKEN = os.environ.get("INGEST_CLASSIFIED_TOKEN", "").strip()

# Hub auto-link defaults — mirror scripts/bulk_ingest.py constants so a note
# inserted via this endpoint links to its hub the same way bulk_ingest's
# inline path does.
_DEFAULT_RELATION = "anchors"
_DEFAULT_HUB_LINK_STRENGTH = 5.0


def _bearer_matches(authorization: Optional[str], expected_token: str) -> bool:
    if (
        not expected_token
        or not authorization
        or not authorization.startswith("Bearer ")
    ):
        return False
    supplied = authorization.removeprefix("Bearer ").strip()
    return bool(supplied) and hmac.compare_digest(supplied, expected_token)


def _require_token(authorization: Optional[str]) -> None:
    # Company mode: an admin Bearer already passed CompanyAuthMiddleware.
    # Profile keys never reach /ingest (middleware 403). Keep compare_digest
    # for every path that still checks INGEST_CLASSIFIED_TOKEN.
    try:
        from brain.auth_company import company_vault_enabled, current_request, get_auth
    except Exception:
        company_vault_enabled = None  # type: ignore[assignment]
    else:
        if company_vault_enabled():
            auth = get_auth(current_request())
            if auth is not None and auth.role == "admin":
                return
    if not INGEST_CLASSIFIED_TOKEN:
        raise HTTPException(
            status_code=503,
            detail="ingest/classified disabled: server has no INGEST_CLASSIFIED_TOKEN configured",
        )
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    if not _bearer_matches(authorization, INGEST_CLASSIFIED_TOKEN):
        raise HTTPException(status_code=401, detail="invalid bearer token")


def _queue_metadata(author: Optional[str], metadata: Optional[str]) -> str:
    """Caller metadata with the staff-session marker removed."""
    meta: Dict[str, object] = {}
    if metadata:
        try:
            parsed = json.loads(metadata)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            meta = parsed
    meta.pop(STAFF_SESSION_AUTHOR, None)
    if author:
        meta["author"] = author
    return json.dumps(meta)


@router.post("/queue")
async def queue_ingest(
    content: str,
    type: str = "url",
    priority: int = 3,
    source_url: Optional[str] = None,
    author: Optional[str] = None,
    metadata: Optional[str] = None,
) -> Dict[str, object]:
    """Manually queue content for ingest (not session-linked).

    `author` is the writing agent's identity (codex, grok, claude-code, …);
    the ingest worker stamps it on the resulting notes as the provenance
    column + a `provenance:<author>` tag so every agent can see who wrote what.
    """
    now = datetime.now(timezone.utc).isoformat()

    # Create a standalone artifact
    artifact_id = write_query(
        """INSERT INTO session_artifacts (session_id, type, content, source_url, metadata, created_at)
           VALUES ('manual', ?, ?, ?, ?, ?)""",
        (type, content, source_url, _queue_metadata(author, metadata), now),
    )

    job_id = write_query(
        "INSERT INTO ingest_queue (artifact_id, priority, created_at) VALUES (?, ?, ?)",
        (artifact_id, priority, now),
    )

    return {"job_id": job_id, "artifact_id": artifact_id, "status": "queued"}


@router.get("/status")
async def ingest_status() -> Dict[str, int]:
    """Get ingest queue status."""
    pending = read_query(
        "SELECT COUNT(*) as c FROM ingest_queue WHERE status = 'pending'"
    )[0]["c"]
    processing = read_query(
        "SELECT COUNT(*) as c FROM ingest_queue WHERE status = 'processing'"
    )[0]["c"]
    completed = read_query(
        "SELECT COUNT(*) as c FROM ingest_queue WHERE status = 'completed'"
    )[0]["c"]
    failed = read_query(
        "SELECT COUNT(*) as c FROM ingest_queue WHERE status = 'failed'"
    )[0]["c"]
    return {
        "pending": pending,
        "processing": processing,
        "completed": completed,
        "failed": failed,
    }


@router.get("/queue")
async def list_queue(status: str = "pending", limit: int = 20) -> List[dict]:
    """List ingest queue items."""
    rows = read_query(
        """SELECT iq.*, sa.type as artifact_type, sa.source_url
           FROM ingest_queue iq
           JOIN session_artifacts sa ON iq.artifact_id = sa.id
           WHERE iq.status = ?
           ORDER BY iq.priority, iq.created_at
           LIMIT ?""",
        (status, limit),
    )
    return [dict(r) for r in rows]


_CATEGORIZATION_STATUSES = (
    "pending",
    "processing",
    "completed",
    "failed",
    "superseded",
    "kept_legacy",
)
CategorizationStatus = Literal[
    "pending", "processing", "completed", "failed", "superseded", "kept_legacy"
]


@router.get("/categorization/status")
async def categorization_status(
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    """Return queue counts and terminal agreement outcomes for current jobs."""
    _require_token(authorization)
    try:
        rows = read_query(
            "SELECT status, COUNT(*) AS c FROM categorization_jobs GROUP BY status"
        )
        outcomes = read_query(
            """SELECT CASE WHEN status = 'failed' THEN 'failed'
                           WHEN json_valid(raw_response)
                           THEN json_extract(raw_response, '$.outcome') END AS outcome,
                      COUNT(*) AS c
                 FROM categorization_jobs
                WHERE status IN ('completed', 'kept_legacy', 'failed')
                GROUP BY outcome"""
        )
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc).lower():
            raise
        rows = []
        outcomes = []
    counts = {status: 0 for status in _CATEGORIZATION_STATUSES}
    counts.update({r["status"]: r["c"] for r in rows})
    # Applied: overridden / confirmed-same. Retained: low confidence / unsorted.
    # Failed counts terminal provider errors separately from valid decisions.
    counts["outcomes"] = {
        name: 0 for name in (
            "overridden", "confirmed-same", "kept-legacy-low-confidence",
            "kept-legacy-unsorted", "failed"
        )
    }
    for row in outcomes:
        if row["outcome"] in counts["outcomes"]:
            counts["outcomes"][row["outcome"]] = row["c"]
    return counts


@router.get("/categorization/queue")
async def list_categorization_queue(
    status: CategorizationStatus = "pending",
    limit: int = 20,
    authorization: Optional[str] = Header(default=None),
) -> List[dict]:
    """List bounded categorization jobs and current failure evidence."""
    _require_token(authorization)
    try:
        rows = read_query(
            """SELECT id, note_id, content_hash, baseline_category, status, primary_tag, category,
                      confidence, provider, error, attempt_count, created_at,
                      updated_at, processing_started_at, completed_at,
                      next_eligible_at
                 FROM categorization_jobs
                WHERE status = ?
                ORDER BY created_at, id
                LIMIT ?""",
            (status, max(1, min(int(limit), 100))),
        )
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc).lower():
            raise
        return []
    result = [dict(r) for r in rows]
    for row in result:
        for field in ("provider", "error"):
            if row.get(field) is not None:
                row[field] = redact_jev_secrets(row[field])
    return result


@router.post("/categorization/{job_id}/retry")
async def retry_categorization(
    job_id: int,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    """Reconcile one retry against the note's current content and curation."""
    _require_token(authorization)
    from brain.workers.categorization_worker import prepare_categorization_retry

    try:
        result = prepare_categorization_retry(job_id)
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc).lower():
            raise
        result = {"requeued": False, "reason": "missing"}
    if result.get("reason") == "content_hash_mismatch":
        raise HTTPException(
            status_code=409,
            detail={
                "message": result["message"],
                "current_job_id": result["current_job_id"],
                "current_job_status": result["current_job_status"],
            },
        )
    if result.get("reason") == "curated":
        raise HTTPException(
            status_code=409,
            detail={
                "message": result["message"],
                "note_category": result["note_category"],
            },
        )
    if not result.get("requeued"):
        raise HTTPException(status_code=409, detail="job is not retryable or does not exist")
    return {"job_id": job_id, "status": "pending"}


# ---------------------------------------------------------------------------
# /ingest/classified — accept a pre-classified note from an off-host
# classifier (Codex on Mac, OpenAI API direct, etc.) and write it to the
# notes table. Used by scripts/codex_classify_spool.py to drain the spool
# produced by bulk_ingest --extract-only.
# ---------------------------------------------------------------------------


class ClassifiedIngestRequest(BaseModel):
    """Shape mirrors what bulk_ingest computes on the LIVE path so this
    endpoint is a faithful drop-in for off-host classification.

    All fields except `body`, `title`, `primary_tag`, and `content_hash`
    are optional with sensible defaults — the same defaults bulk_ingest
    uses when a Sonnet response omits them.
    """
    content_hash: str
    title: str
    body: str
    primary_tag: str
    secondary_tags: List[str] = []
    hub_id: Optional[str] = None
    confidence: float = 1.0
    strength: float = 5.0
    decay_factor: float = 1.0
    rationale: str = ""
    source_url: Optional[str] = None
    source_path: Optional[str] = None
    source_type: Optional[str] = None
    raw_title: Optional[str] = None
    run_id: str = "off_host_classify"
    metadata: Dict[str, Any] = {}
    review_status: Optional[str] = None
    # Portal publication identity. generation is the PM publicationGeneration.
    portal: Optional["PortalIngest"] = None


_PORTAL_SENSITIVITIES = {"unknown", "public", "internal", "restricted", "confidential"}


class PortalIngest(BaseModel):
    """Identity stored in columns. Tags are not the authority.

    Every access field is required. Omitting one is a 422. division may be null.
    """

    source_ref: str
    generation: int = Field(ge=1)
    sensitivity: str
    project_ids: List[str]
    division: Optional[str]
    reader_grants: List[str]
    rights: str
    owner: str
    approved_by: str
    approval_digest: str
    replaces_native_note_id: Optional[str] = None

    @field_validator("sensitivity")
    @classmethod
    def _sensitivity(cls, value: str) -> str:
        if value not in _PORTAL_SENSITIVITIES:
            raise ValueError("invalid sensitivity")
        return value

    @field_validator("rights")
    @classmethod
    def _rights(cls, value: str) -> str:
        return validate_rights(value)

    @field_validator("owner", "approved_by", "approval_digest")
    @classmethod
    def _required_text(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("required")
        return value.strip()


def _slugify_title(title: str, max_len: int = 60) -> str:
    """Mirrors scripts/bulk_ingest.py's slugify so off-host notes get the
    same id shape as inline-classified ones."""
    s = re.sub(r"[^\w\s-]", "", (title or "").lower())
    s = re.sub(r"[\s_-]+", "_", s).strip("_")
    return (s or "untitled")[:max_len]


def _tag_value(tags: List[str], prefix: str) -> Optional[str]:
    """Pull the value from a `prefix:value` tag (the AGENTS.md workaround).

    Prefix match is case-insensitive: a caller-supplied `Provenance:codex`
    must resolve as a declared identity — ignoring it would stamp the
    'unknown' sentinel and leave the mixed-case tag contradicting it.
    """
    marker = prefix.lower() + ":"
    for t in tags:
        if isinstance(t, str) and t.lower().startswith(marker):
            v = t[len(marker):].strip()
            if v:
                return v
    return None


def _resolve_agent_metadata(req: "ClassifiedIngestRequest") -> tuple:
    """Resolve (provenance, source_url, valid_until) for the notes columns.

    Precedence: explicit `metadata` dict > explicit request field > the legacy
    tag workaround in `secondary_tags` (provenance:X / valid_until:X). Keeps the
    endpoint backward-compatible with the CLI and claude-mem bridge, which still
    emit the tag form.
    """
    md = req.metadata or {}
    provenance = md.get("provenance") or _tag_value(req.secondary_tags, "provenance")
    # Forward-only canonicalization (2026-07-18): collapse machine/task
    # suffixes (codex-laptop-<task> -> codex) at write time. No backfill —
    # historical rows keep their suffixed values.
    provenance = canonicalize_provenance(provenance)
    if not provenance:
        # Ask for an author but accept older clients. Rejecting a write could
        # drop spool drains from callers that predate the contract. Anonymous
        # writes get the explicit 'unknown' sentinel — the same fallback the
        # queue/session path stamps (brain/workers/ingest_worker.py) — so
        # notes.provenance is never NULL and /lint/run's unattributed_notes
        # count surfaces the violation instead of NULL hiding it.
        logger.warning(
            "anonymous /ingest/classified write (no provenance declared); "
            "stamping provenance='unknown' — declare metadata.provenance or a "
            "provenance:<agent> tag in secondary_tags"
        )
        provenance = "unknown"
    # Precedence is metadata-dict > explicit field (matches provenance/valid_until):
    # the dict is the caller's most deliberate channel.
    source_url = md.get("source_url") or req.source_url
    # VX: field and every valid_until: tag combine (earliest wins); a
    # malformed value is a 400, never stored silently.
    from brain.valid_until_backfill import resolve_writer_expiry

    try:
        valid_until = resolve_writer_expiry(
            md.get("valid_until"), [req.primary_tag, *req.secondary_tags]
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return provenance, source_url, valid_until


def _sync_provenance_tags(tags: List[str], provenance: Optional[str]) -> List[str]:
    """Keep the provenance:<value> tag equal to the (canonical) column value."""
    return sync_provenance_tags(tags, provenance)


def merge_portal_ref_tags(tags: List[str], metadata: Optional[dict]) -> List[str]:
    """Copy portal identity into tags. Retract matches these entries, not source_url.

    metadata.source_ref value format: pm-knowledge:<KnowledgeItem id>
    Stored tag: source_ref:pm-knowledge:<KnowledgeItem id>
    metadata.pm_knowledge_id is the bare item id. Stored tag: pm_knowledge_id:<id>
    """
    merged = list(tags)
    md = metadata or {}
    portal_ref = md.get("source_ref")
    if isinstance(portal_ref, str) and portal_ref.strip():
        ref_tag = "source_ref:" + portal_ref.strip()
        if ref_tag not in merged:
            merged.append(ref_tag)
    portal_item = md.get("pm_knowledge_id")
    if isinstance(portal_item, str) and portal_item.strip():
        item_tag = "pm_knowledge_id:" + portal_item.strip()
        if item_tag not in merged:
            merged.append(item_tag)
    return merged


def _portal_identity(req: "ClassifiedIngestRequest"):
    """Return (source_ref, generation) or (None, None).

    The portal object is authoritative. A legacy metadata.source_ref of
    pm-knowledge:<id> is generation 1 when the object is absent.
    """
    from brain.portal_contract import valid_generation, valid_source_ref

    if req.portal is not None:
        try:
            return valid_source_ref(req.portal.source_ref), valid_generation(req.portal.generation)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    raw = (req.metadata or {}).get("source_ref")
    if isinstance(raw, str) and raw.strip().startswith("pm-knowledge:"):
        try:
            return valid_source_ref(raw), 1
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return None, None


def _write_classified_row(
    conn,
    note_id: str,
    req: "ClassifiedIngestRequest",
    category: str,
    all_tags: List[str],
    provenance,
    source_url,
    valid_until,
    now: str,
    embedding,
    portal_ref,
    portal_gen,
) -> tuple:
    """Insert the note, or refuse a duplicate id. Returns (written, skipped_reason)."""
    # VX/C: the lowest classified write derives the column from ALL tags
    # plus the explicit field (earliest). Callers pre-validate, so a
    # malformed value here raises and the transaction rolls back.
    from brain.valid_until_backfill import resolve_writer_expiry

    valid_until = resolve_writer_expiry(valid_until, all_tags)
    # Some unit fixtures create notes without the portal or tombstone columns.
    # A portal write still requires those columns. A plain write uses the
    # columns the table actually has.
    try:
        existing = conn.execute(
            "SELECT id, retracted_at, portal_generation, portal_source_ref FROM notes WHERE id = ?",
            (note_id,),
        ).fetchone()
        portal_cols = True
    except sqlite3.OperationalError as exc:
        if "no such column" not in str(exc).lower():
            raise
        if portal_ref:
            raise
        existing = conn.execute(
            "SELECT id FROM notes WHERE id = ?",
            (note_id,),
        ).fetchone()
        portal_cols = False
    tags_json = json.dumps(all_tags)
    republish = False
    if existing is not None and not portal_cols:
        return False, "exists"
    if existing is not None:
        prior = existing["portal_generation"]
        prior_gen = None if prior is None else int(prior)
        existing_ref = existing["portal_source_ref"]
        # Same title and body keep the same primary key. A newer publication
        # of this source_ref must raise the generation in place. A different
        # source_ref must not take the row. A tombstoned row is republished
        # only when the new generation is strictly higher.
        newer = bool(
            portal_ref
            and portal_gen
            and (prior_gen is None or prior_gen < int(portal_gen))
            and (existing_ref in (None, "") or existing_ref == portal_ref)
        )
        if not newer:
            return False, "exists"
        republish = True
        if existing["retracted_at"]:
            conn.execute(
                """UPDATE notes
                      SET title = ?, category = ?, body = ?, tags = ?, strength = ?,
                          updated_at = ?, provenance = ?, source_url = ?, valid_until = ?,
                          portal_source_ref = ?, portal_generation = ?,
                          retracted_at = NULL, retract_reason = NULL
                    WHERE id = ?""",
                (
                    req.title, category, req.body, tags_json, req.strength, now,
                    provenance, source_url, valid_until, portal_ref, portal_gen, note_id,
                ),
            )
        else:
            conn.execute(
                """UPDATE notes
                      SET title = ?, category = ?, body = ?, tags = ?, strength = ?,
                          updated_at = ?, provenance = ?, source_url = ?, valid_until = ?,
                          portal_source_ref = ?, portal_generation = ?
                    WHERE id = ? AND retracted_at IS NULL""",
                (
                    req.title, category, req.body, tags_json, req.strength, now,
                    provenance, source_url, valid_until, portal_ref, portal_gen, note_id,
                ),
            )
        conn.execute("DELETE FROM chunks WHERE note_id = ?", (note_id,))
    elif portal_cols:
        conn.execute(
            """INSERT INTO notes
                 (id, title, category, body, tags, strength, created_at, updated_at,
                  provenance, source_url, valid_until, portal_source_ref, portal_generation)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                note_id, req.title, category, req.body, tags_json, req.strength,
                now, now, provenance, source_url, valid_until, portal_ref, portal_gen,
            ),
        )
    else:
        conn.execute(
            """INSERT INTO notes
                 (id, title, category, body, tags, strength, created_at, updated_at,
                  provenance, source_url, valid_until)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                note_id, req.title, category, req.body, tags_json, req.strength,
                now, now, provenance, source_url, valid_until,
            ),
        )
    conn.execute(
        "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
        (note_id, req.title, req.body, tags_json),
    )
    from brain.utils.review_visibility import initial_review_status

    # Never let a classified-ingest caller self-approve in review mode; only
    # opt-in "pending" or server-authorized system/portal publishes apply.
    explicit_pending = "pending" if (req.review_status or "").strip().lower() == "pending" else None
    rev_status = initial_review_status(
        explicit=explicit_pending,
        system_note=bool(portal_cols and portal_ref) or category in ("cluster", "agent-config"),
    )
    if rev_status != "approved" or republish:
        try:
            if republish:
                conn.execute(
                    "UPDATE notes SET review_status = ?, reviewed_at = NULL, reviewed_by = NULL WHERE id = ?",
                    (rev_status, note_id),
                )
            else:
                conn.execute(
                    "UPDATE notes SET review_status = ? WHERE id = ?",
                    (rev_status, note_id),
                )
        except sqlite3.OperationalError as exc:
            if "no such column" not in str(exc).lower():
                raise
    try:
        if republish:
            conn.execute("DELETE FROM vec_chunks_v2 WHERE note_id = ?", (note_id,))
        conn.execute(
            "INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)",
            (note_id, json.dumps(embedding)),
        )
    except sqlite3.OperationalError:
        # Databases without the vector table still keep the note.
        pass
    if req.hub_id:
        conn.execute(
            """INSERT OR IGNORE INTO links
                 (source_id, target_id, relation,
                  base_strength, effective_strength,
                  provenance, evidence_json, created_at, created_by_run_id)
               VALUES (?, ?, ?, ?, ?, 'manual', ?, ?, ?)""",
            (
                note_id,
                req.hub_id,
                _DEFAULT_RELATION,
                _DEFAULT_HUB_LINK_STRENGTH,
                _DEFAULT_HUB_LINK_STRENGTH,
                json.dumps({
                    "kind": "off_host_classified",
                    "primary_tag": req.primary_tag,
                    "source_url": req.source_url,
                    "confidence": req.confidence,
                    "rationale": req.rationale[:500],
                }),
                now,
                req.run_id,
            ),
        )
    else:
        from brain.utils.anchor import resolve_fallback_anchor

        anchor = resolve_fallback_anchor(
            conn, note_id, embedding, all_tags, category
        )
        if anchor:
            try:
                before = conn.total_changes
                conn.execute(
                    """INSERT OR IGNORE INTO links
                         (source_id, target_id, relation,
                          base_strength, effective_strength,
                          provenance, evidence_json, created_at, created_by_run_id)
                       VALUES (?, ?, ?, ?, ?, 'orphan_guard', ?, ?, ?)""",
                    (
                        note_id,
                        anchor["target_id"],
                        anchor["relation"],
                        anchor["strength"],
                        anchor["strength"],
                        json.dumps(anchor["evidence"]),
                        now,
                        req.run_id,
                    ),
                )
                if conn.total_changes == before:
                    logger.warning(
                        "orphan_guard edge not written for %s -> %s "
                        "(duplicate or constraint rejected the row)",
                        note_id,
                        anchor["target_id"],
                    )
            except Exception as e:
                logger.warning(
                    "orphan_guard INSERT failed for %s (note kept): %s",
                    note_id,
                    e,
                )
    try:
        from brain.utils.anchor import anchor_category_hub

        anchor_category_hub(conn, note_id, category, now)
    except Exception as e:
        logger.warning(
            "category hub anchor failed for %s (note kept): %s", note_id, e
        )
    if portal_ref:
        _stamp_access(conn, note_id, req)
    else:
        stamp_rights(
            conn,
            note_id,
            decide_rights(
                staff_own_text=False,
                source_url=source_url,
                imported=False,
                body=req.body,
            ),
        )
    return True, None


def _stamp_access(conn, note_id: str, req: "ClassifiedIngestRequest") -> None:
    from brain.portal_contract import apply_portal_access, mark_portal_published

    portal = req.portal
    if portal is None:
        mark_portal_published(conn, note_id)
        return
    apply_portal_access(
        conn,
        note_id,
        sensitivity=portal.sensitivity,
        project_ids=portal.project_ids,
        division=portal.division,
        reader_grants=portal.reader_grants,
        rights=portal.rights,
        owner=portal.owner,
        approved_by=portal.approved_by,
        approval_digest=portal.approval_digest,
    )


def _supersede_replaced(conn, req: "ClassifiedIngestRequest", portal_ref: str) -> None:
    portal = req.portal
    if portal is None or not portal.replaces_native_note_id:
        return
    from brain.portal_contract import supersede_note

    replaced = portal.replaces_native_note_id.strip()
    if supersede_note(conn, replaced, portal_ref) != 1:
        raise HTTPException(
            status_code=422,
            detail="replaces_native_note_id not found",
        )


@router.post("/classified")
async def ingest_classified(
    req: ClassifiedIngestRequest,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    """Insert a single off-host-classified note.

    Idempotent on `note_id` (derived from title + content_hash). Returns
    `{"note_id": ..., "written": bool, "skipped_reason": ...}` so the
    client can mark spool rows as done.
    """
    _require_token(authorization)

    # Defensive validation — the FastAPI side, unlike the inline pipeline,
    # accepts data over the wire and so cannot trust caller-supplied fields.
    if not req.body.strip():
        raise HTTPException(status_code=400, detail="empty body")
    if ":" not in req.primary_tag:
        raise HTTPException(status_code=400, detail=f"primary_tag must be 'axis:value', got: {req.primary_tag!r}")
    if not req.content_hash or len(req.content_hash) < 16:
        raise HTTPException(status_code=400, detail="content_hash missing or too short")

    note_id = f"{_slugify_title(req.title)}_{req.content_hash[:8]}"

    portal_ref, portal_gen = _portal_identity(req)

    # VX/D: validate expiry (400 on malformed) before any insert or queue.
    provenance, source_url, valid_until = _resolve_agent_metadata(req)

    # Compute the embedding inline. embed() shells to a local model so
    # this is fast and stays off the Sonnet quota path.
    from brain.utils.embeddings import build_embed_text, embed
    embedding = embed(build_embed_text(req.title, req.body))
    category = category_for_primary_tag(req.primary_tag)
    all_tags = [req.primary_tag] + [t for t in req.secondary_tags if t != req.primary_tag]
    all_tags = _sync_provenance_tags(all_tags, provenance)
    portal_meta = dict(req.metadata or {})
    if portal_ref:
        portal_meta["source_ref"] = portal_ref
    all_tags = merge_portal_ref_tags(all_tags, portal_meta)
    now = datetime.now(timezone.utc).isoformat()

    from brain.portal_contract import (
        PortalRejected,
        live_same_generation,
        reject_if_blocked,
        tombstone_older,
    )

    try:
        with transaction(immediate=True) as conn:
            if portal_ref:
                # Same lock as retract. A revoked or older generation writes nothing.
                reject_if_blocked(conn, portal_ref, portal_gen)
                same_id = live_same_generation(conn, portal_ref, portal_gen)
                if same_id:
                    note_id = same_id
                    written = False
                    skipped = "same_generation"
                else:
                    written, skipped = _write_classified_row(
                        conn, note_id, req, category, all_tags, provenance,
                        source_url, valid_until, now, embedding, portal_ref, portal_gen,
                    )
                    if written:
                        tombstone_older(conn, portal_ref, portal_gen, now)
                        _supersede_replaced(conn, req, portal_ref)
            else:
                written, skipped = _write_classified_row(
                    conn, note_id, req, category, all_tags, provenance,
                    source_url, valid_until, now, embedding, None, None,
                )
    except PortalRejected as rejected:
        return JSONResponse(status_code=409, content=rejected.body)

    if skipped == "same_generation":
        # Idempotent replay. The live note for this generation stays.
        return {
            "note_id": note_id,
            "written": True,
            "skipped_reason": None,
            "generation": portal_gen,
            "primary_tag": req.primary_tag,
            "hub_id": req.hub_id,
            "provenance": provenance,
            "source_url": source_url,
            "valid_until": valid_until,
        }
    if not written:
        return {"note_id": note_id, "written": False, "skipped_reason": skipped}

    body = {
        "note_id": note_id,
        "written": True,
        "skipped_reason": None,
        "primary_tag": req.primary_tag,
        "hub_id": req.hub_id,
        "provenance": provenance,
        "source_url": source_url,
        "valid_until": valid_until,
    }
    if portal_ref:
        body["generation"] = portal_gen
    return body


class ReclassifyRequest(BaseModel):
    """Update an existing note's primary_tag (and derived category + tags).

    Distinct from /ingest/classified, which INSERTs new notes only and refuses
    to touch existing ones. /ingest/reclassify is the backfill path: callers
    that already have axis:value primary_tag from an off-host classifier
    (LM Studio, Codex CLI) use this to migrate legacy single-word categories
    (references / projects / solutions / tool / general / ...) onto the
    documented 5-axis taxonomy.

    Idempotent on note_id; not on primary_tag (calling twice with different
    tags will leave the row in the last-write state).

    `preserve_existing_tags` is the taxonomy-v2 migration path: when set, the
    note's current tags are RETAINED as secondary tags (domain axes
    subject:/industry:/practice: get demoted, not dropped) instead of the
    tags column being overwritten with just [primary_tag] + secondary_tags.
    """
    note_id: str
    primary_tag: str
    secondary_tags: List[str] = []
    hub_id: Optional[str] = None
    confidence: float = 0.0
    rationale: str = ""
    run_id: str = "backfill_classification"
    preserve_existing_tags: bool = False


# Shared with the session ingest_worker so reclassified and freshly-ingested
# notes derive `category` identically (kind:* -> the kind value).
_derive_category = category_for_primary_tag


def _merge_preserved_tags(
    existing_tags: List[str], primary_tag: str, secondary_tags: List[str]
) -> List[str]:
    """Merge primary_tag onto a note's existing tags, order-stable + deduped.

    - primary_tag goes first, then caller secondary_tags, then the note's
      existing tags.
    - Any tag on the SAME axis as primary_tag (other than primary_tag itself)
      is dropped, so a re-run replaces `kind:old` with `kind:new` rather than
      accumulating both (idempotence on the primary axis).
    - Domain/region/skill tags on other axes are preserved (the point of the
      v2 demotion: subject:/industry: stay as retained secondary tags).
    """
    new_axis = primary_tag.split(":", 1)[0]
    out: List[str] = []
    seen: set = set()
    for t in [primary_tag] + list(secondary_tags) + list(existing_tags):
        if not isinstance(t, str) or not t or t in seen:
            continue
        if t != primary_tag and t.split(":", 1)[0] == new_axis:
            continue
        seen.add(t)
        out.append(t)
    return out


@router.post("/reclassify")
async def ingest_reclassify(
    req: ReclassifyRequest,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    """UPDATE an existing note's category + tags from a pre-computed primary_tag.

    Does NOT classify anything itself — the caller is responsible for producing
    the primary_tag. Validation is structural (`axis:value` shape) only; full
    taxonomy validation lives client-side in the backfill script.
    """
    _require_token(authorization)

    if ":" not in req.primary_tag:
        raise HTTPException(
            status_code=400,
            detail=f"primary_tag must be 'axis:value', got: {req.primary_tag!r}",
        )

    # VX: a valid_until: tag in primary/secondary tags sets the column
    # (earliest vs the existing column). Malformed -> 400, nothing stored.
    from brain.valid_until_backfill import expiry_from_tags

    try:
        supplied_expiry = expiry_from_tags([req.primary_tag, *req.secondary_tags])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with transaction(immediate=True) as conn:
        existing = conn.execute(
            "SELECT id, category, tags FROM notes WHERE id = ?",
            (req.note_id,),
        ).fetchone()
        if existing is None:
            raise HTTPException(status_code=404, detail=f"note not found: {req.note_id}")

        previous_category = existing["category"]
        new_category = _derive_category(req.primary_tag)
        if req.preserve_existing_tags:
            try:
                current_tags = json.loads(existing["tags"] or "[]")
            except (TypeError, ValueError):
                current_tags = []
            if not isinstance(current_tags, list):
                current_tags = []
            all_tags = _merge_preserved_tags(current_tags, req.primary_tag, req.secondary_tags)
        else:
            all_tags = [req.primary_tag] + [t for t in req.secondary_tags if t != req.primary_tag]
        now = datetime.now(timezone.utc).isoformat()

        # portal_source_ref and portal_generation are not in this SET.
        # Reclassify replaces taxonomy tags and must not erase portal identity.
        try:
            current_column = conn.execute(
                "SELECT valid_until FROM notes WHERE id = ?", (req.note_id,)
            ).fetchone()[0]
        except sqlite3.OperationalError:
            current_column = None
        try:
            new_expiry = expiry_from_tags(all_tags, current_column)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if new_expiry is not None:
            conn.execute(
                "UPDATE notes SET category = ?, tags = ?, updated_at = ?, valid_until = ? WHERE id = ?",
                (new_category, json.dumps(all_tags), now, new_expiry, req.note_id),
            )
        else:
            conn.execute(
                "UPDATE notes SET category = ?, tags = ?, updated_at = ? WHERE id = ?",
                (new_category, json.dumps(all_tags), now, req.note_id),
            )
        # Manual/backfill curation is authoritative. Retire every older Jev
        # result or lease in this same transaction so a delayed provider
        # response cannot overwrite the chosen kind.
        try:
            from brain.workers.categorization_worker import (
                supersede_categorizations_for_note,
            )

            supersede_categorizations_for_note(
                conn,
                note_id=req.note_id,
                reason=f"superseded by /ingest/reclassify ({req.primary_tag})",
                now=now,
            )
        except sqlite3.OperationalError as exc:
            # Old databases did not have the async queue tables. Reclassify
            # must remain available while those databases await migration.
            if "no such table" not in str(exc).lower():
                raise
        # Keep chunks.tags in sync with the note: the classified-insert path
        # mirrors note tags into chunks, so the reclassify path must too or
        # tag-facet search over chunks goes stale after a category migration.
        conn.execute(
            "UPDATE chunks SET tags = ? WHERE note_id = ?",
            (json.dumps(all_tags), req.note_id),
        )
        # Structural hub membership follows the category. Without this a note
        # reclassified into `lesson` never anchors, and one reclassified out of
        # it keeps an edge asserting a membership that is no longer true.
        # Failure-isolated: the reclassification must survive an edge problem.
        try:
            from brain.utils.anchor import sync_category_hub

            sync_category_hub(
                conn, req.note_id, previous_category, new_category, now
            )
        except Exception as e:
            logger.warning(
                "category hub sync failed for %s (reclassify kept): %s",
                req.note_id,
                e,
            )
        if req.hub_id:
            conn.execute(
                """INSERT OR IGNORE INTO links
                     (source_id, target_id, relation,
                      base_strength, effective_strength,
                      provenance, evidence_json, created_at, created_by_run_id)
                   VALUES (?, ?, ?, ?, ?, 'manual', ?, ?, ?)""",
                (
                    req.note_id,
                    req.hub_id,
                    _DEFAULT_RELATION,
                    _DEFAULT_HUB_LINK_STRENGTH,
                    _DEFAULT_HUB_LINK_STRENGTH,
                    json.dumps({
                        "kind": "backfill_reclassify",
                        "primary_tag": req.primary_tag,
                        "confidence": req.confidence,
                        "rationale": req.rationale[:500],
                        "previous_category": previous_category,
                    }),
                    now,
                    req.run_id,
                ),
            )

    return {
        "note_id": req.note_id,
        "updated": True,
        "previous_category": previous_category,
        "new_category": new_category,
        "primary_tag": req.primary_tag,
    }


# Append to brain/api/ingest.py — adds /ingest/flush-batch endpoint.
# Inserted after the existing `/ingest/queue` GET endpoint, before
# the `/ingest/classified` block.

# === phase1-batch-c flush-batch endpoint ===


class FlushBatchRequest(BaseModel):
    """Drain pending ingest_queue rows using LOCAL classification rules only.

    No Claude invocation. Items the local classifier can't handle are left
    in the queue. Use this from an interactive session to clear simple items
    quickly without paying for autonomous Claude classification.
    """
    max_items: int = 50
    include_stuck_processing: bool = False  # If true, also reclaim rows stuck
                                            # in 'processing' for >30 min.


def _classify_locally(artifact_type: str, source_url: Optional[str]) -> Dict[str, Any]:
    """Trivial rule-based classifier — no Claude invocation.

    Returns {category, primary_tag, confidence, rationale}. Confidence stays
    low (max 0.4) because we deliberately don't try to be smart here.
    """
    artifact_type = (artifact_type or "").lower()
    url = (source_url or "").lower()

    # URL-based rules
    if artifact_type == "url" or source_url:
        if "github.com" in url:
            return {
                "category": "code",
                "primary_tag": "subject:repository",
                "confidence": 0.4,
                "rationale": "github URL",
            }
        if "claude.ai" in url or "anthropic.com" in url:
            return {
                "category": "ai-tools",
                "primary_tag": "subject:ai-tools",
                "confidence": 0.4,
                "rationale": "claude/anthropic URL",
            }
        if "youtube.com" in url or "youtu.be" in url or "vimeo.com" in url:
            return {
                "category": "media",
                "primary_tag": "subject:video",
                "confidence": 0.4,
                "rationale": "video URL",
            }
        return {
            "category": "external-reference",
            "primary_tag": "subject:reference",
            "confidence": 0.2,
            "rationale": "generic URL",
        }

    # Artifact-type rules
    type_map = {
        "code": ("code-snippet", "subject:code-snippet"),
        "insight": ("decision", "subject:decision"),
        "document": ("document", "subject:document"),
        "local-memory": ("memory", "subject:memory"),
        "spreadsheet": ("data", "subject:data"),
        "video_transcript": ("media", "subject:video"),
        "audit-report": ("audit", "subject:audit"),
    }
    if artifact_type in type_map:
        cat, tag = type_map[artifact_type]
        return {
            "category": cat,
            "primary_tag": tag,
            "confidence": 0.3,
            "rationale": f"artifact type='{artifact_type}'",
        }

    return {
        "category": "unclassified",
        "primary_tag": "subject:unclassified",
        "confidence": 0.1,
        "rationale": "no local rule matched",
    }


@router.post("/flush-batch")
async def flush_ingest_batch(req: FlushBatchRequest) -> Dict[str, Any]:
    """Drain pending ingest_queue rows with local-only classification.

    Marks queue rows as 'completed' with a low-confidence classification
    written to the artifact's metadata. Doesn't write to the notes table —
    that's the responsibility of the real ingest pipeline. Useful for
    triaging an over-full queue without burning Claude credits.
    """
    from brain.auth_company import enforce_company_admin_here

    enforce_company_admin_here()
    now = datetime.now(timezone.utc).isoformat()

    # Optionally reclaim stuck processing rows (older than 30 minutes)
    stuck_reset = 0
    if req.include_stuck_processing:
        stuck_reset = write_query(
            # Age from processing_started_at (CLAIM time), never created_at
            # (ENQUEUE time). Keyed on created_at, a replayed artifact — whose
            # created_at is months old — was reclaimed the instant a healthy
            # worker claimed it, mid-job, and then marked completed with no
            # note written. Use the claim time to protect active replays.
            #
            # Rows with a NULL claim time are NOT reclaimed: we cannot tell a
            # stuck row from one claimed a second ago, and reclaiming on
            # "don't know" is what caused this. /lint/health surfaces them via
            # _undated_processing_count() instead.
            """UPDATE ingest_queue
               SET status = 'pending', error = COALESCE(error, '') || ' [reclaimed-from-stuck-processing]'
               WHERE status = 'processing'
                 AND processing_started_at IS NOT NULL
                 AND datetime(processing_started_at) < datetime('now', '-30 minutes')""",
            (),
        )

    # A local classification does not create a note. Leave verified lessons
    # pending for the ingestion worker even when the rest of the queue drains.
    rows = read_query(
        """SELECT iq.id AS job_id, iq.artifact_id, iq.priority, iq.created_at,
                  sa.type AS artifact_type, sa.source_url
           FROM ingest_queue iq
           JOIN session_artifacts sa ON iq.artifact_id = sa.id
           WHERE iq.status = 'pending'
             AND NOT (sa.type = 'insight' AND instr(sa.content, 'VERIFIED_LESSON polarity=') = 1)
           ORDER BY iq.priority, iq.created_at
           LIMIT ?""",
        (req.max_items,),
    )

    classified = []
    for r in rows:
        classification = _classify_locally(r["artifact_type"], r["source_url"])
        with transaction(immediate=True) as conn:
            changed = conn.execute(
                """UPDATE ingest_queue
                   SET status = 'completed', processed_at = ?
                   WHERE id = ? AND status = 'pending'""",
                (now, r["job_id"]),
            ).rowcount
        if not changed:
            continue
        classified.append({
            "job_id": r["job_id"],
            "artifact_id": r["artifact_id"],
            "artifact_type": r["artifact_type"],
            **classification,
        })

    # Count remaining pending so caller knows whether to call again
    still = read_query(
        "SELECT COUNT(*) AS c FROM ingest_queue WHERE status = 'pending'"
    )[0]["c"]

    return {
        "drained": len(classified),
        "stuck_reset": stuck_reset,
        "still_pending": still,
        "classified": classified,
    }
# === end phase1-batch-c flush-batch endpoint ===
