# brain/api/sessions.py
"""Session collector -- tracks every Claude conversation."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from collections import Counter

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

from brain.access import marks_note_access
from brain.rights import STAFF_SESSION_AUTHOR
from brain.database import read_query, transaction, write_query
from brain.models import (
    CaptureStatusResponse,
    CONTINUATION_ID_MAX_LEN,
    CONTINUATION_ITEMS_MAX,
    CONTINUATION_QUERY_SERIALIZED_CAP,
    CONTINUATION_SUMMARY_MAX_LEN,
    CONTINUATION_TIMESTAMP_MAX_LEN,
    CONTINUATION_TOPIC_MAX_LEN,
    CONTINUATION_TOPICS_MAX,
    CONTINUATION_UNKNOWN_FIELDS_MAX,
    CONTINUATION_WARNING_MAX_LEN,
    CONTINUATION_WARNINGS_MAX,
    ContinuationCounts,
    ContinuationQueryRequest,
    ContinuationQueryResponse,
    ContinuationSessionItem,
    ContinuationStatusResponse,
    SessionStart,
    SessionArtifact,
    SessionEnd,
    normalize_caller_source,
)
from brain.utils.provenance import canonicalize_provenance

logger = logging.getLogger("sessions")

router = APIRouter(prefix="/sessions", tags=["sessions"])

# Warn about anonymous sessions without blocking them.
_ANONYMOUS_SOURCES = {"", "cli", "mcp"}
_IDENTITY_WARNING = (
    "Anonymous session source {src!r}: declare who you are with "
    "source=<agent>-<machine> (e.g. codex-laptop, claude-code-workstation) "
    "or cron-<job> so note provenance can be attributed."
)

# ---------------------------------------------------------------------------
# Activity privacy firewall
# ---------------------------------------------------------------------------
# Legacy PostToolUse hooks may still post type names below during a rolling
# deploy. Normalize them to type=activity with fixed allowlisted content and
# metadata; never store paths, commands, prompts, URLs, or caller metadata,
# and never enqueue them for semantic ingest.
# `code` is NOT unconditional: only the narrow old-tracker envelope below.
_ACTIVITY_LEGACY_TYPES = frozenset({
    "read", "edit", "write", "bash", "command", "tool_use", "activity",
})
# Old vault-activity-tracker.js emitted type=code with these exact prefixes,
# source_url=null, and metadata={}. Semantic session_artifact(type="code")
# must remain ingestable — match only that rolling-deploy envelope.
_LEGACY_TRACKER_CODE_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("Edit: ", "edit"),
    ("Write: ", "write"),
    ("Read: ", "read"),
    ("Bash: ", "bash"),
)
# Old tracker truncated bash content near ~209 chars; paths stay short.
_LEGACY_TRACKER_CODE_CONTENT_MAX = 1024
_ACTIVITY_CONTENT_ALLOWLIST = frozenset({"activity_event"})
_ACTIVITY_CONTENT_SENTINEL = "activity_event"
_ACTIVITY_EVENT_ALLOWLIST = frozenset({
    "read", "edit", "write", "bash", "command", "tool_use", "unknown",
})
_ACTIVITY_METADATA_ALLOWLIST = frozenset({"event"})
# Ambiguous old-tracker type=code envelope: privacy scrub stays, but callers get
# an explicit machine-readable outcome instead of generic status=stored.
_LEGACY_CODE_ACTIVITY_STATUS = "stored_as_legacy_activity"
_LEGACY_CODE_RESUBMIT_HINT = (
    "Ambiguous legacy code envelope stored as activity metadata only; "
    "resubmit semantic code with explicit metadata or source_url."
)
# Bound for continuation warnings (count + length); never include summaries.
_CONTINUATION_WARNING_MAX = CONTINUATION_WARNINGS_MAX
_CONTINUATION_WARNING_LEN = CONTINUATION_WARNING_MAX_LEN
_CONTINUATION_STATUS_WINDOW = CONTINUATION_ITEMS_MAX
# Final continuation_query JSON size (MCP json.dumps(..., ensure_ascii=False), no indent).
_CONTINUATION_QUERY_SERIALIZED_CAP = CONTINUATION_QUERY_SERIALIZED_CAP
# Fixed fail-closed detail when even the absolute-floor skeleton exceeds the cap.
_CONTINUATION_CAP_MISCONFIG_DETAIL = "Continuation payload exceeds serialized size bound."
# Fixed HTTP 422 detail for non-Unicode-scalar ingress (labels only; never echo input).
_NON_SCALAR_INGRESS_DETAIL = (
    "Request field contains non-Unicode-scalar code units."
)
# Finite depth for recursive metadata/tag scalar walks (hostile nesting → 422).
_REQUEST_TREE_MAX_DEPTH = 64
# Explicit marker when an optional context module is absent (never empty {}).
_SESSION_START_UNAVAILABLE = {"_unavailable": True}


def _is_legacy_tracker_code(
    artifact_type: str,
    content: str,
    metadata: Optional[Dict] = None,
    source_url: Optional[str] = None,
) -> Optional[str]:
    """Return allowlisted event if payload matches the old tracker envelope.

    Envelope: normalized type exactly code; source_url absent; metadata empty;
    content is a single line starting with one exact old prefix and a nonempty
    bounded payload. Multi-line or oversize bodies are semantic code, not
    legacy telemetry — prefix-at-byte-zero alone is not enough.
    """
    if (artifact_type or "").strip().lower() != "code":
        return None
    if source_url is not None and source_url != "":
        return None
    if metadata is None:
        pass
    elif isinstance(metadata, dict):
        if len(metadata) != 0:
            return None
    else:
        return None
    if not isinstance(content, str):
        return None
    if not content or len(content) > _LEGACY_TRACKER_CODE_CONTENT_MAX:
        return None
    # Old tracker emitted one telemetry line; newlines mark a real code artifact.
    if "\n" in content or "\r" in content:
        return None
    for prefix, event in _LEGACY_TRACKER_CODE_PREFIXES:
        if content.startswith(prefix):
            if content[len(prefix) :]:
                return event
            return None
    return None


def _is_activity_artifact(
    artifact_type: str,
    content: str = "",
    metadata: Optional[Dict] = None,
    source_url: Optional[str] = None,
) -> bool:
    """True for unconditional telemetry types or the narrow legacy code envelope.

    Bare type=code (semantic snippets) is False — callers must supply the
    old-tracker envelope fields for code to classify as activity.
    """
    t = (artifact_type or "").strip().lower()
    if t in _ACTIVITY_LEGACY_TYPES:
        return True
    return (
        _is_legacy_tracker_code(artifact_type, content, metadata, source_url)
        is not None
    )


def _activity_event_from_type(artifact_type: str) -> str:
    t = (artifact_type or "").strip().lower()
    if t in _ACTIVITY_EVENT_ALLOWLIST and t != "unknown":
        return t
    return "unknown"


def normalize_activity_artifact(
    artifact_type: str,
    content: str,
    metadata: Optional[Dict] = None,
    source_url: Optional[str] = None,  # noqa: ARG001 — intentionally dropped
) -> Tuple[str, str, Dict]:
    """Return (type, content, metadata) for activity rows.

    Always type=activity, content from the fixed allowlist, metadata restricted
    to allowlisted keys. Caller content/source_url/metadata are discarded except
    an allowlisted `event` when present. Debug flags must not widen this.
    Only call after `_is_activity_artifact` (or equivalent) has classified the
    row — this helper does not decide whether type=code is telemetry.
    """
    meta_in = metadata if isinstance(metadata, dict) else {}
    event = meta_in.get("event") if isinstance(meta_in.get("event"), str) else None
    if event is not None:
        event = event.strip().lower()
    if event not in _ACTIVITY_EVENT_ALLOWLIST:
        legacy_event = _is_legacy_tracker_code(
            artifact_type, content, metadata, source_url
        )
        if legacy_event is not None:
            event = legacy_event
        else:
            event = _activity_event_from_type(artifact_type)
    # Content: only the sentinel is allowed (ignore caller content entirely).
    content_out = _ACTIVITY_CONTENT_SENTINEL
    assert content_out in _ACTIVITY_CONTENT_ALLOWLIST
    meta_out = {"event": event}
    assert set(meta_out).issubset(_ACTIVITY_METADATA_ALLOWLIST)
    return "activity", content_out, meta_out

# Hard ceiling for the session_start payload. MCP session_start ships compact
# json.dumps(..., ensure_ascii=False); the guard measures indent=2 as a
# conservative character upper bound so the delivered compact result stays under
# the tool-result cap. Claude Code drops an oversize tool result entirely
# (delivering ZERO context), so the response must stay structurally incapable of
# exceeding this size under the conservative measure.
_SESSION_START_CHAR_CAP = 15000


def _serialized_len(obj) -> int:
    """Conservative char length vs MCP compact ensure_ascii=False (indent=2)."""
    return len(json.dumps(obj, ensure_ascii=False, indent=2))


def _enforce_payload_cap(response: dict, cap: int = _SESSION_START_CHAR_CAP) -> dict:
    """Backstop: guarantee session_start can never blow the tool-result cap.

    The lean payload is already tiny in the common case; this only fires if some
    field grows pathologically. It trims the largest list fields first and marks
    the response with `_truncated` so the client knows content was dropped.
    Measured size uses indent=2 (conservative vs MCP compact) and must stay <=
    cap even when a non-list top-level personality or working_memory field is
    pathologically large.
    """
    if _serialized_len(response) <= cap:
        return response

    response["_truncated"] = True

    # Additive index first: a context_index or scoped_index overflow must not
    # evict legacy personality / working_memory / recent_sessions.
    if isinstance(response.get("context_index"), dict):
        ci_only = dict(response)
        ci_only["context_index"] = {"_truncated": True}
        if _serialized_len(ci_only) <= cap:
            response["context_index"] = {"_truncated": True}
            return response

    if isinstance(response.get("scoped_index"), dict):
        si_only = dict(response)
        si_only["scoped_index"] = {"_truncated": True}
        if _serialized_len(si_only) <= cap:
            response["scoped_index"] = {"_truncated": True}
            return response

    if isinstance(response.get("context_index"), dict) and isinstance(
        response.get("scoped_index"), dict
    ):
        both = dict(response)
        both["context_index"] = {"_truncated": True}
        both["scoped_index"] = {"_truncated": True}
        if _serialized_len(both) <= cap:
            response["context_index"] = {"_truncated": True}
            response["scoped_index"] = {"_truncated": True}
            return response

    # Before any list-halving, try an isolated personality replacement so a
    # personality-only overflow preserves ordinary working_memory / recent_sessions.
    # Mutate in place: callers/tests expect the same response object.
    personality_only = dict(response)
    personality_only["personality"] = {"_truncated": True}
    if _serialized_len(personality_only) <= cap:
        response["personality"] = {"_truncated": True}
        return response

    # Before list-halving, also try isolated working_memory replacement so a
    # working-memory-only / toolbox-only overflow preserves personality and
    # recent_sessions (toolbox.* is not in the halving tuple).
    wm_only = dict(response)
    wm_only["working_memory"] = {"_truncated": True}
    if _serialized_len(wm_only) <= cap:
        response["working_memory"] = {"_truncated": True}
        return response

    # (parent, child) -> list field to halve; child=None means parent is a list.
    fields = (
        ("scoped_index", "principles"),
        ("scoped_index", "playbooks"),
        ("scoped_index", "gotchas"),
        ("scoped_index", "skills"),
        ("context_index", "flagged_issues"),
        ("context_index", "paths"),
        ("context_index", "tools"),
        ("context_index", "hubs"),
        ("working_memory", "recent_topics"),
        ("recent_sessions", None),
        ("working_memory", "hub_nodes"),
        ("working_memory", "active_paths"),
        ("working_memory", "flagged_issues"),
        ("personality", "priorities"),
    )
    # Halve the offending list fields repeatedly until the payload fits. Each
    # pass shrinks every non-empty list; halving reaches empty in ~log2(n) rounds
    # so the outer bound cannot spin.
    for _ in range(64):
        if _serialized_len(response) <= cap:
            break
        progressed = False
        for parent, child in fields:
            if _serialized_len(response) <= cap:
                break
            container = response.get(parent)
            if child is None:
                lst = container if isinstance(container, list) else None
            else:
                lst = container.get(child) if isinstance(container, dict) else None
            if not lst:
                continue
            trimmed = lst[: len(lst) // 2]
            if child is None:
                response[parent] = trimmed
            else:
                container[child] = trimmed
            progressed = True
        if not progressed:
            break

    # Absolute backstop: lists alone cannot cap a huge non-list field.
    # Try isolated block replacements when personality-only was insufficient
    # because other blocks are also large.
    if _serialized_len(response) > cap:
        isolated = (
            ("scoped_index", {"_truncated": True}),
            ("context_index", {"_truncated": True}),
            ("personality", {"_truncated": True}),
            ("recent_sessions", []),
            ("working_memory", {"_truncated": True}),
        )
        fitted = False
        for key, replacement in isolated:
            if key == "scoped_index" and key not in response:
                continue
            trial = dict(response)
            trial[key] = replacement
            if _serialized_len(trial) <= cap:
                response[key] = replacement
                fitted = True
                break
        if not fitted:
            response["personality"] = {"_truncated": True}
            response["recent_sessions"] = []
            response["working_memory"] = {"_truncated": True}
    # Minimal structural fallback after list trimming: preserve session_id and
    # response shape; never retain the oversized text.
    if _serialized_len(response) > cap:
        sid = response.get("session_id") or ""
        had_scoped = "scoped_index" in response
        response.clear()
        response.update(
            {
                "session_id": sid,
                "personality": {"_truncated": True},
                "working_memory": {"_truncated": True},
                "recent_sessions": [],
                "context_index": {"_truncated": True},
                "_truncated": True,
            }
        )
        if had_scoped:
            response["scoped_index"] = {"_truncated": True}
    return response


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class InsightRequest(BaseModel):
    content: str
    tags: List[str] = []
    title: Optional[str] = None
    kind: Optional[str] = None
    scope: Optional[str] = None
    source_url: Optional[str] = None
    valid_until: Optional[str] = None
    resolves_note_id: Optional[str] = None
    supersedes_note_id: Optional[str] = None
    contradicts_note_id: Optional[str] = None
    applies_to_ids: List[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _accept_insight_alias(cls, data):
        """Tolerate `insight` as an alias for `content`.

        Sessions repeatedly post the insight text under the key `insight`
        instead of the canonical `content`; accepting both server-side is
        cheaper than retraining every call site. `content` wins if both are set.
        """
        if isinstance(data, dict) and data.get("content") is None and data.get("insight") is not None:
            data = {**data, "content": data["insight"]}
        return data


# === phase1-batch-a additions inserted === (models)
class JudgeResult(BaseModel):
    """Local-NLP-derived summary of a closed session."""
    session_id: str
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    duration_seconds: Optional[float] = None
    artifact_count: int = 0
    by_type: Dict[str, int] = Field(default_factory=dict)
    files_touched: List[str] = Field(default_factory=list)
    distinct_files: int = 0
    distinct_urls: int = 0
    queries: List[str] = Field(default_factory=list)
    notes_loaded: List[str] = Field(default_factory=list)
    summary: Optional[str] = None
    topics: List[str] = Field(default_factory=list)  # === phase1-batch-c batch-c session fixes ===


class ExtractInsightsRequest(BaseModel):
    mode: str = "propose"  # "propose" returns candidates; "write" also inserts into patterns table
    min_evidence_count: int = 2  # only surface patterns with >= N occurrences
    max_proposals: int = 20
# === end phase1-batch-a models ===


# ---------------------------------------------------------------------------
# Company session gate (no-op unless COMPANY_VAULT is on)
# Identity comes from the middleware ContextVar so direct personal callers
# can still pass only a SessionStart model.
# ---------------------------------------------------------------------------


def require_open_session(request, session_id: Optional[str]) -> dict:
    """Company write gate.

    409 — missing session_id, unknown id, or session already closed.
    403 — calling profile slug != sessions.source.
    401 — company auth missing.
    """
    sid = (session_id or "").strip()
    if not sid:
        raise HTTPException(status_code=409, detail="session_id required")

    rows = read_query("SELECT * FROM sessions WHERE id = ?", (sid,))
    if not rows:
        raise HTTPException(status_code=409, detail="session not found")
    sess = rows[0]
    if sess.get("ended_at"):
        raise HTTPException(status_code=409, detail="session closed")

    from brain.auth_company import company_vault_enabled, get_auth

    if company_vault_enabled():
        auth = get_auth(request)
        if auth is None:
            raise HTTPException(status_code=401, detail="unauthorized")
        if auth.role == "profile" and auth.profile is not None:
            if (sess.get("source") or "") != auth.profile.slug:
                raise HTTPException(
                    status_code=403,
                    detail="session profile mismatch",
                )
    return sess


def company_profile_author(request, session_id: str) -> str:
    """Profile slug in company mode. Personal mode keeps canonical provenance."""
    from brain.auth_company import company_vault_enabled, get_auth

    if company_vault_enabled():
        auth = get_auth(request)
        if auth is not None and auth.profile is not None:
            return auth.profile.slug
        if auth is not None and auth.role == "admin":
            return "admin"
    return _session_author(session_id)


def _staff_session_slug() -> Optional[str]:
    """Exact profile slug for a session write. None for admin and personal mode.

    The value is not stripped and not case-folded. Callers store it under
    STAFF_SESSION_AUTHOR and drop any caller-supplied copy of that key first.
    """
    from brain.auth_company import company_vault_enabled, current_request, get_auth

    if not company_vault_enabled():
        return None
    request = current_request()
    if request is None:
        return None
    auth = get_auth(request)
    if auth is None or auth.role != "profile" or auth.profile is None:
        return None
    slug = auth.profile.slug
    if not isinstance(slug, str) or slug == "":
        return None
    return slug


_COMPANY_WRITER_META_KEY = "_company_writer"


def _company_writer_context() -> Optional[dict]:
    """Server-stamped authorization context for async ingest link checks (H3)."""
    from brain.access import _profile_is_service, current_employee_identity
    from brain.auth_company import company_vault_enabled, current_request, get_auth

    if not company_vault_enabled():
        return None
    ident = current_employee_identity()
    if ident is not None:
        return {
            "admin": bool(ident.admin),
            "denied": bool(ident.denied),
            "sub": ident.sub,
            "uid": ident.uid,
            "email": ident.email,
            "owner": bool(ident.owner),
            "confidential": bool(ident.confidential),
            "internal": bool(ident.internal),
            "projects": list(ident.projects),
            "divisions": list(ident.divisions),
            "review_projects": list(ident.review_projects),
            "review_divisions": list(ident.review_divisions),
        }
    request = current_request()
    auth = get_auth(request) if request is not None else None
    if auth is not None and auth.role == "admin":
        return {"admin": True, "service": False, "slug": "admin", "denied": False}
    if auth is not None and auth.role == "profile" and _profile_is_service(auth.profile):
        return {
            "admin": False,
            "service": True,
            "slug": getattr(auth.profile, "slug", None),
            "denied": False,
        }
    return {"admin": False, "service": False, "denied": True}


def _session_queue_metadata(base: dict, session_id: str) -> str:
    """Author stamp plus server-only staff/auth markers. Caller copies are dropped."""
    meta = dict(base)
    meta.pop(STAFF_SESSION_AUTHOR, None)
    meta.pop(_COMPANY_WRITER_META_KEY, None)
    meta["author"] = _company_write_author(session_id)
    slug = _staff_session_slug()
    if slug is not None:
        meta[STAFF_SESSION_AUTHOR] = slug
    writer = _company_writer_context()
    if writer is not None:
        meta[_COMPANY_WRITER_META_KEY] = writer
    return json.dumps(meta)


def _company_write_author(session_id: str) -> str:
    """Slug stamp in company mode. Personal mode uses canonical provenance."""
    from brain.auth_company import company_vault_enabled, current_request

    if not company_vault_enabled():
        return _session_author(session_id)
    request = current_request()
    if request is None:
        return _session_author(session_id)
    return company_profile_author(request, session_id)


def _company_require_write(session_id: str) -> None:
    from brain.auth_company import company_vault_enabled, current_request

    if not company_vault_enabled():
        return
    request = current_request()
    if request is None:
        raise HTTPException(status_code=401, detail="unauthorized")
    require_open_session(request, session_id)


def _company_session_identity(req: SessionStart) -> tuple:
    """Bind company session source. Returns (source, extra response fields)."""
    from brain.auth_company import current_request, require_auth

    request = current_request()
    if request is None:
        raise HTTPException(status_code=401, detail="unauthorized")
    auth = require_auth(request)
    if auth.role == "profile" and auth.profile is not None:
        profile = auth.profile
        if req.confirm_email is not None:
            expected = (profile.employee_email or "").strip().lower()
            got = req.confirm_email.strip().lower()
            if not expected or got != expected:
                raise HTTPException(
                    status_code=400,
                    detail="confirm_email does not match profile",
                )
        return profile.slug, {
            "profile_slug": profile.slug,
            "display_name": profile.display_name,
            "employee_email": profile.employee_email,
            "source": profile.slug,
        }
    if auth.role == "admin":
        source = req.source or "admin"
        return source, {
            "profile_slug": "admin",
            "display_name": "Admin",
            "employee_email": None,
            "source": source,
        }
    raise HTTPException(status_code=401, detail="unauthorized")


async def _company_sync_lesson(
    *,
    content: str,
    kind: str,
    session_id: str,
    tags: Optional[List[str]] = None,
    source_url: Optional[str] = None,
    title: Optional[str] = None,
    applies_to: Optional[str] = None,
    artifact_type: Optional[str] = None,
) -> Optional[dict]:
    """Sync-write a note stamped provenance:<slug> and session:<id>."""
    from brain.auth_company import company_vault_enabled, current_request

    if not company_vault_enabled():
        return None
    request = current_request()
    if request is None:
        return None
    from brain.api.lessons import LessonCaptureRequest, capture_lesson

    return await capture_lesson(
        LessonCaptureRequest(
            content=content,
            title=title,
            kind=kind,
            tags=tags or [],
            source_url=source_url,
            applies_to=applies_to,
            session_id=session_id,
            artifact_type=artifact_type,
        ),
        request,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

_SCOPED_INDEX_LIMIT = 8


def _parse_json_str_list(raw) -> List[str]:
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


def _scope_match_spec(scope: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Return (exact_tag_slugs, text_variants) with dash/underscore variants."""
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


def _note_matches_scope_direct(
    note: dict, scope_spec: Tuple[Tuple[str, ...], Tuple[str, ...]]
) -> bool:
    exact_tags, text_vars = scope_spec
    if not exact_tags and not text_vars:
        return False
    tags = [t.lower() for t in _parse_json_str_list(note.get("tags"))]
    for slug in exact_tags:
        if f"scope:{slug}" in tags or f"subject:{slug}" in tags:
            return True
    for variant in text_vars:
        if any(variant in t for t in tags):
            return True
    watched = " ".join(_parse_json_str_list(note.get("watched_paths")))
    haystack = f"{note.get('title') or ''} {note.get('body') or ''} {watched}".lower()
    return any(variant in haystack for variant in text_vars)


def _is_hub_match(
    note: dict, scope: str, scope_spec: Tuple[Tuple[str, ...], Tuple[str, ...]]
) -> bool:
    if note.get("id") == scope:
        return True
    exact_tags, text_vars = scope_spec
    tags = [t.lower() for t in _parse_json_str_list(note.get("tags"))]
    for slug in exact_tags:
        if f"scope:{slug}" in tags or f"subject:{slug}" in tags:
            return True
    for variant in text_vars:
        if any(variant in t for t in tags):
            return True
    title = (note.get("title") or "").lower()
    return any(variant in title for variant in text_vars)


def _compact_scoped_item(note: dict) -> dict:
    return {
        "id": note.get("id"),
        "title": note.get("title") or "",
        "category": note.get("category") or "",
    }


def _build_scoped_index(scope: str) -> dict:
    """Build bounded additive scoped_index enforcing visibility/review/expiry."""
    from brain.access import current_employee_identity, note_visible
    from brain.note_visibility import EXPIRED_SENTINEL, resolved_valid_until
    from brain.utils.review_visibility import is_pending_or_rejected

    scope = (scope or "").strip()
    empty = {
        "scope": scope,
        "principles": [],
        "playbooks": [],
        "gotchas": [],
        "skills": [],
    }
    if not scope:
        return empty

    reader = current_employee_identity()
    if reader is not None and reader.denied:
        return empty

    try:
        rows = read_query(
            "SELECT * FROM notes WHERE retracted_at IS NULL "
            "ORDER BY updated_at DESC, id ASC"
        )
    except sqlite3.OperationalError:
        try:
            rows = read_query("SELECT * FROM notes ORDER BY updated_at DESC, id ASC")
        except sqlite3.OperationalError:
            return empty

    today = datetime.now(timezone.utc).date().isoformat()
    visible_notes: List[dict] = []
    for raw in rows or []:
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
        visible_notes.append(note)

    scope_spec = _scope_match_spec(scope)
    hub_ids = {
        n["id"]
        for n in visible_notes
        if n.get("id") and _is_hub_match(n, scope, scope_spec)
    }

    applies_to: Dict[str, set] = {}
    try:
        edges = read_query(
            "SELECT source_id, target_id FROM links WHERE relation = 'applies_to'"
        )
    except sqlite3.OperationalError:
        edges = []
    for edge in edges or []:
        src = edge.get("source_id")
        tgt = edge.get("target_id")
        if src and tgt:
            applies_to.setdefault(src, set()).add(tgt)
            applies_to.setdefault(tgt, set()).add(src)

    def _matches_scope(note: dict) -> bool:
        if _note_matches_scope_direct(note, scope_spec):
            return True
        nid = note.get("id")
        if nid and hub_ids and (applies_to.get(nid, set()) & hub_ids):
            return True
        return False

    scoped_ids = {
        n["id"] for n in visible_notes if n.get("id") and _matches_scope(n)
    }

    # 1. Principles: scoped first, then explicitly scope:global.
    scoped_principles: List[dict] = []
    global_principles: List[dict] = []
    seen_principles: set = set()
    for note in visible_notes:
        if (note.get("category") or "").lower() != "principle":
            continue
        nid = note.get("id")
        if not nid or nid in seen_principles:
            continue
        if _matches_scope(note):
            seen_principles.add(nid)
            scoped_principles.append(_compact_scoped_item(note))
        else:
            tags_lower = {t.lower() for t in _parse_json_str_list(note.get("tags"))}
            if "scope:global" in tags_lower:
                seen_principles.add(nid)
                global_principles.append(_compact_scoped_item(note))
    principles = (scoped_principles + global_principles)[:_SCOPED_INDEX_LIMIT]

    # 2. Playbooks: approved playbooks table rows (personal/admin only), plus
    # active scoped category='procedure' notes.
    playbooks: List[dict] = []
    if reader is None or reader.admin:
        try:
            pb_rows = read_query(
                "SELECT * FROM playbooks WHERE status = 'approved' "
                "ORDER BY updated_at DESC, slug ASC"
            )
        except sqlite3.OperationalError:
            pb_rows = []
        _exact_tags, text_vars = scope_spec
        pb_variants = text_vars or (scope.lower(),)
        for raw_pb in pb_rows or []:
            pb = dict(raw_pb) if not isinstance(raw_pb, dict) else raw_pb
            haystack = " ".join(
                str(pb.get(k) or "")
                for k in (
                    "slug",
                    "title",
                    "domain",
                    "reasoning",
                    "trigger_keywords",
                    "steps_json",
                    "watched_paths",
                )
            ).lower()
            if not any(variant in haystack for variant in pb_variants):
                continue
            slug = pb.get("slug") or ""
            playbooks.append(
                {
                    "id": slug,
                    "slug": slug,
                    "title": pb.get("title") or "",
                    "category": "playbook",
                }
            )
            if len(playbooks) >= _SCOPED_INDEX_LIMIT:
                break
    if len(playbooks) < _SCOPED_INDEX_LIMIT:
        for note in visible_notes:
            if (note.get("category") or "").lower() != "procedure":
                continue
            if _matches_scope(note):
                playbooks.append(_compact_scoped_item(note))
                if len(playbooks) >= _SCOPED_INDEX_LIMIT:
                    break

    # 3. Gotchas: active scoped problem / failed-path notes.
    gotchas: List[dict] = []
    for note in visible_notes:
        if not _matches_scope(note):
            continue
        cat = (note.get("category") or "").lower()
        tags_lower = {t.lower() for t in _parse_json_str_list(note.get("tags"))}
        if (
            cat in ("problem", "failed-path")
            or "failed-path" in tags_lower
            or "polarity:failed-path" in tags_lower
        ):
            gotchas.append(_compact_scoped_item(note))
            if len(gotchas) >= _SCOPED_INDEX_LIMIT:
                break

    # 4. Skills: active scoped skill notes or skills linked via applies_to to a scoped note.
    skills: List[dict] = []
    seen_skills: set = set()
    for note in visible_notes:
        if (note.get("category") or "").lower() != "skill":
            continue
        nid = note.get("id")
        if not nid or nid in seen_skills:
            continue
        linked = applies_to.get(nid, set())
        if _matches_scope(note) or (linked & scoped_ids):
            seen_skills.add(nid)
            skills.append(_compact_scoped_item(note))
            if len(skills) >= _SCOPED_INDEX_LIMIT:
                break

    return {
        "scope": scope,
        "principles": principles,
        "playbooks": playbooks,
        "gotchas": gotchas,
        "skills": skills,
    }


@router.post("/start")
@marks_note_access
async def session_start(req: SessionStart):
    """Register new session, return personality + working memory context."""
    _require_unicode_scalar_text(req.source)
    if req.scope is not None:
        _require_unicode_scalar_text(req.scope)
    scope = (req.scope or "").strip()
    session_id = str(uuid.uuid4())[:12]
    now = datetime.now(timezone.utc).isoformat()

    # Company identity before any insert. A 401/400 must not leave a row.
    # Personal mode keeps req.source (the local variable is the same string).
    source = req.source
    company_fields = None
    from brain.auth_company import company_vault_enabled

    if company_vault_enabled():
        source, company_fields = _company_session_identity(req)

    # Build and cap the full safe response BEFORE inserting the session row.
    # Personality/memory/recent/cap failures must not leave an orphan session.
    # Missing optional modules → explicit _unavailable (never empty {});
    # MemoryError/RecursionError/DB/runtime failures propagate.
    try:
        from brain.api.personality import personality_summary
    except ImportError:
        personality: Dict = dict(_SESSION_START_UNAVAILABLE)
    else:
        personality = await personality_summary()

    try:
        from brain.api.memory import build_working_memory
    except ImportError:
        memory: Dict = dict(_SESSION_START_UNAVAILABLE)
    else:
        memory = await build_working_memory(personality=personality)

    recent_rows = await asyncio.to_thread(
        read_query,
        """SELECT id, source, topics, summary FROM sessions
           WHERE ended_at IS NOT NULL
           ORDER BY started_at DESC LIMIT 5"""
    )
    recent = [_normalize_session_start_recent_row(r) for r in recent_rows]

    # Avoid sending the top-level personality data twice.
    context_index = {
        "paths": [],
        "flagged_issues": [],
        "tools": [],
        "hubs": [],
    }
    if isinstance(memory, dict):
        memory.pop("personality", None)
        try:
            from brain.api.memory import take_context_index
        except ImportError:
            pass
        else:
            context_index = take_context_index(memory)

    # The MCP server already ships these instructions to the model on connect;
    # repeating them here just burns tokens, so they are intentionally omitted.
    # Expand-contract: keep existing keys and add address-only context_index.
    response = {
        "session_id": session_id,
        "personality": personality,
        "working_memory": memory,
        "recent_sessions": recent,
        "context_index": context_index,
    }
    if scope:
        response["scoped_index"] = _build_scoped_index(scope)
    if company_fields:
        response.update(company_fields)
    src = (source or "").strip().lower()
    if src in _ANONYMOUS_SOURCES:
        logger.warning(
            "session_start registered with anonymous source %r (session %s); "
            "caller should declare source=<agent>-<machine> or cron-<job>",
            source, session_id,
        )
        response["identity_warning"] = _IDENTITY_WARNING.format(src=source)
    capped = _enforce_payload_cap(response)

    await asyncio.to_thread(
        write_query,
        "INSERT INTO sessions (id, source, started_at) VALUES (?, ?, ?)",
        (session_id, source, now),
    )
    return capped


# Session `source` → canonical writing-agent identity for note provenance.
# "cli" is the Claude Code MCP default and collides with the vault CLI's own
# default provenance string, so it maps to the explicit agent name.
_SOURCE_AUTHOR_MAP = {
    "cli": "claude-code",   # legacy default; MCP now infers claude-code/claude-web
    "mcp": "claude-mcp",    # MCP client that never declared a source (auto-registered)
    "web": "claude-web",    # claude.ai connector
    "claude-ai": "claude-web",
}


def _session_author(session_id: str) -> str:
    """Resolve the writing agent for a session from sessions.source.

    The raw source stays verbatim in the sessions table; only this DERIVED
    author (destined for notes.provenance + the provenance:<author> tag) is
    canonicalized, so machine-suffixed declarations (codex-laptop-<task>,
    claude-workstation, ...) collapse to the canonical agent name.
    """
    rows = read_query("SELECT source FROM sessions WHERE id = ?", (session_id,))
    src = (rows[0].get("source") or "").strip() if rows else ""
    author = _SOURCE_AUTHOR_MAP.get(src, src) or "unknown"
    return canonicalize_provenance(author) or "unknown"


# ---------------------------------------------------------------------------
# Bounded continuation (continuation.v1)
# Static paths MUST be declared before /{session_id} so "continuation" is
# never captured as a session id.
# ---------------------------------------------------------------------------


def _normalize_caller_source(raw: Optional[str]) -> str:
    return normalize_caller_source(raw)


# Fixed status warning when latest_closed_at is overlong or non-scalar.
# Labels only — never echo the discarded suffix or code unit.
_LATEST_CLOSED_AT_DEGRADED_WARNING = (
    "Latest closed timestamp clipped or omitted to continuation bounds."
)


def _is_unicode_scalar_text(value: object) -> bool:
    """True when value is a str encodable as UTF-8 (no lone UTF-16 surrogates)."""
    if not isinstance(value, str):
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _require_unicode_scalar_text(value: object) -> None:
    """Reject non-UTF-8-scalar ingress with a fixed 422 detail (never echo input)."""
    if not _is_unicode_scalar_text(value):
        raise HTTPException(status_code=422, detail=_NON_SCALAR_INGRESS_DETAIL)


def _require_unicode_scalar_request_tree(value: object) -> None:
    """Reject lone surrogates in a finite JSON-like request tree.

    Walks dict string keys/values and list items iteratively. Ordinary JSON
    scalars (null/bool/int/float) pass. Does not echo raw keys/values.
    MemoryError and RecursionError are never caught here.
    """
    stack: List[Tuple[object, int]] = [(value, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > _REQUEST_TREE_MAX_DEPTH:
            raise HTTPException(status_code=422, detail=_NON_SCALAR_INGRESS_DETAIL)
        if isinstance(node, str):
            _require_unicode_scalar_text(node)
            continue
        if node is None or isinstance(node, (bool, int, float)):
            continue
        if isinstance(node, dict):
            for key, child in node.items():
                if isinstance(key, str):
                    _require_unicode_scalar_text(key)
                else:
                    raise HTTPException(
                        status_code=422, detail=_NON_SCALAR_INGRESS_DETAIL
                    )
                stack.append((child, depth + 1))
            continue
        if isinstance(node, list):
            for child in node:
                stack.append((child, depth + 1))
            continue


def _normalize_session_start_recent_row(row: dict) -> dict:
    """Bound one legacy recent-session row for session_start context.

    Uses the same scalar/bound helpers as continuation.v1. Non-scalar or
    oversize fields become unknown/truncated markers — never echoed.
    """
    unknown: List[str] = []
    item_id, id_truncated = _bound_id(row.get("id") if isinstance(row, dict) else None)
    if id_truncated:
        _append_unknown(unknown, "id_truncated")

    source = normalize_caller_source(
        row.get("source") if isinstance(row, dict) else None
    )

    topics, topics_ok = _parse_session_topics(
        row.get("topics") if isinstance(row, dict) else None
    )
    if not topics_ok:
        _append_unknown(unknown, "topics")
        topics = []
    topics, topics_truncated = _bound_topics(topics)
    if topics_truncated:
        _append_unknown(unknown, "topics_truncated")

    raw_summary = None
    if isinstance(row, dict) and _summary_present(row.get("summary")):
        raw_summary = row.get("summary")
    if raw_summary is None:
        _append_unknown(unknown, "summary")
    summary, summary_truncated = _bound_summary(raw_summary)
    if summary_truncated:
        _append_unknown(unknown, "summary_truncated")

    return {
        "id": item_id,
        "source": source,
        "summary": summary,
        "topics": topics,
        "unknown_fields": unknown[:CONTINUATION_UNKNOWN_FIELDS_MAX],
    }


def _bound_warnings(warnings: List[str]) -> List[str]:
    out: List[str] = []
    for w in warnings:
        if not isinstance(w, str):
            continue
        if not _is_unicode_scalar_text(w):
            continue
        text = w.strip()
        if not text:
            continue
        out.append(text[:_CONTINUATION_WARNING_LEN])
        if len(out) >= _CONTINUATION_WARNING_MAX:
            break
    return out


def _parse_session_topics(raw) -> Tuple[List[str], bool]:
    """Return (topics, topics_ok). Malformed values are unknown, not invented.

    SQL NULL, empty/whitespace-only storage strings, and JSON ``null`` are
    absent (topics_ok=False), not a known-empty list. Only a persisted valid
    JSON list (including ``[]``) of Unicode-scalar strings is known. Lone
    UTF-16 surrogates are unknown gaps — never echoed. Catches only
    json.JSONDecodeError and RecursionError. MemoryError and other resource
    failures must propagate — never downgrade them to a topics gap.
    """
    if raw is None:
        return [], False  # SQL NULL / missing → unknown, not known-empty
    if isinstance(raw, list):
        if all(isinstance(t, str) and _is_unicode_scalar_text(t) for t in raw):
            return list(raw), True
        return [], False
    if isinstance(raw, str):
        s = raw.strip()
        if s == "":
            return [], False  # empty / whitespace-only → unknown
        try:
            parsed = json.loads(s)
        except (json.JSONDecodeError, RecursionError):
            return [], False
        if parsed is None:
            return [], False  # JSON null → unknown, not known-empty
        if isinstance(parsed, list) and all(
            isinstance(t, str) and _is_unicode_scalar_text(t) for t in parsed
        ):
            return list(parsed), True
        return [], False
    return [], False


def _summary_present(summary) -> bool:
    return (
        isinstance(summary, str)
        and bool(summary.strip())
        and _is_unicode_scalar_text(summary)
    )


def _append_unknown(unknown: List[str], field: str) -> None:
    if field not in unknown and len(unknown) < CONTINUATION_UNKNOWN_FIELDS_MAX:
        unknown.append(field)


def _bound_topics(topics: List[str]) -> Tuple[List[str], bool]:
    """Clip topic count/length. Returns (topics, truncated)."""
    truncated = False
    out: List[str] = []
    for raw in topics:
        if len(out) >= CONTINUATION_TOPICS_MAX:
            truncated = True
            break
        if not isinstance(raw, str) or not _is_unicode_scalar_text(raw):
            truncated = True
            continue
        if len(raw) > CONTINUATION_TOPIC_MAX_LEN:
            truncated = True
            out.append(raw[:CONTINUATION_TOPIC_MAX_LEN])
        else:
            out.append(raw)
    if len(topics) > CONTINUATION_TOPICS_MAX:
        truncated = True
    return out, truncated


def _bound_summary(summary: Optional[str]) -> Tuple[Optional[str], bool]:
    """Clip summary length. Returns (summary, truncated)."""
    if summary is None:
        return None, False
    if not _is_unicode_scalar_text(summary):
        # Never echo unpaired surrogates; caller marks summary unknown.
        return None, False
    if len(summary) > CONTINUATION_SUMMARY_MAX_LEN:
        return summary[:CONTINUATION_SUMMARY_MAX_LEN], True
    return summary, False


def _bound_id(raw) -> Tuple[str, bool]:
    """Clip session id length. Returns (id, truncated).

    Non-scalar text becomes empty with truncated=True — never echo the unit.
    """
    if raw is None:
        return "", False
    text = raw if isinstance(raw, str) else str(raw)
    if not _is_unicode_scalar_text(text):
        return "", True
    if len(text) > CONTINUATION_ID_MAX_LEN:
        return text[:CONTINUATION_ID_MAX_LEN], True
    return text, False


def _bound_timestamp(raw) -> Tuple[str, bool]:
    """Clip timestamp length. Returns (timestamp, truncated).

    Non-scalar text becomes empty with truncated=True — never echo the unit.
    """
    if raw is None:
        return "", False
    text = raw if isinstance(raw, str) else str(raw)
    if not _is_unicode_scalar_text(text):
        return "", True
    if len(text) > CONTINUATION_TIMESTAMP_MAX_LEN:
        return text[:CONTINUATION_TIMESTAMP_MAX_LEN], True
    return text, False


def _session_item_from_row(row: dict, artifact_count: int) -> ContinuationSessionItem:
    topics, topics_ok = _parse_session_topics(row.get("topics"))
    unknown: List[str] = []
    raw_summary = row.get("summary") if _summary_present(row.get("summary")) else None
    if raw_summary is None:
        _append_unknown(unknown, "summary")
    if not topics_ok:
        _append_unknown(unknown, "topics")
        topics = []

    summary, summary_truncated = _bound_summary(raw_summary)
    if summary_truncated:
        _append_unknown(unknown, "summary_truncated")

    topics, topics_truncated = _bound_topics(topics)
    if topics_truncated:
        _append_unknown(unknown, "topics_truncated")

    item_id, id_truncated = _bound_id(row.get("id"))
    if id_truncated:
        _append_unknown(unknown, "id_truncated")

    started_at, started_truncated = _bound_timestamp(row.get("started_at"))
    if started_truncated:
        _append_unknown(unknown, "started_at_truncated")

    ended_at, ended_truncated = _bound_timestamp(row.get("ended_at"))
    if ended_truncated:
        _append_unknown(unknown, "ended_at_truncated")

    completeness = "complete" if not unknown else "incomplete"
    return ContinuationSessionItem(
        id=item_id,
        source=normalize_caller_source(row.get("source")),
        started_at=started_at,
        ended_at=ended_at,
        summary=summary,
        topics=topics,
        artifact_count=artifact_count,
        completeness=completeness,
        unknown_fields=unknown[:CONTINUATION_UNKNOWN_FIELDS_MAX],
    )


def _continuation_query_serialized_len(payload: dict) -> int:
    """Byte length of the MCP continuation_query JSON (no indent).

    Must stay matched with brain/mcp_server.py ``json.dumps(..., ensure_ascii=False)``.
    """
    return len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))


def _clip_item_for_cap(item: ContinuationSessionItem) -> bool:
    """Further clip one item's summary/topics for the serialized cap.

    Returns True when something was reduced. Never drops the item slot.
    Warnings must not echo clipped text.
    """
    progressed = False
    unknown = list(item.unknown_fields)

    if item.summary and len(item.summary) > 0:
        new_len = max(0, len(item.summary) // 2)
        if new_len < len(item.summary):
            item.summary = item.summary[:new_len] if new_len else None
            _append_unknown(unknown, "summary_truncated")
            progressed = True

    if item.topics:
        if len(item.topics) > 1:
            item.topics = item.topics[: len(item.topics) // 2]
            _append_unknown(unknown, "topics_truncated")
            progressed = True
        elif item.topics:
            topic = item.topics[0]
            new_len = max(0, len(topic) // 2)
            if new_len > 0:
                item.topics = [topic[:new_len]]
            else:
                item.topics = []
            _append_unknown(unknown, "topics_truncated")
            progressed = True

    item.unknown_fields = unknown[:CONTINUATION_UNKNOWN_FIELDS_MAX]
    item.completeness = "complete" if not item.unknown_fields else "incomplete"
    return progressed


def _continuation_query_response_from_items(
    items: List[ContinuationSessionItem],
    extra_warnings: List[str],
) -> ContinuationQueryResponse:
    """Build health + exact unknown-item warning from the final item set."""
    gap_count = sum(1 for it in items if it.unknown_fields)
    warnings = [w for w in extra_warnings if isinstance(w, str) and w.strip()]
    if not items:
        health = "empty"
        if not any("No closed sessions" in w for w in warnings):
            warnings.append("No closed sessions available for continuation.")
    elif gap_count > 0:
        health = "gaps_present"
        warnings.append(
            f"{gap_count} of {len(items)} returned sessions have unknown fields."
        )
    else:
        health = "ready"
    return ContinuationQueryResponse(
        health=health,  # type: ignore[arg-type]
        items=items,
        warnings=_bound_warnings(warnings),
    )


def _force_clear_item_text_for_cap(item: ContinuationSessionItem) -> bool:
    """Last-resort text clear for the serialized cap. Never drops the item."""
    progressed = False
    unknown = list(item.unknown_fields)
    if item.summary:
        item.summary = None
        _append_unknown(unknown, "summary_truncated")
        progressed = True
    if item.topics:
        item.topics = []
        _append_unknown(unknown, "topics_truncated")
        progressed = True
    item.unknown_fields = unknown[:CONTINUATION_UNKNOWN_FIELDS_MAX]
    item.completeness = "complete" if not item.unknown_fields else "incomplete"
    return progressed


def _enforce_continuation_query_cap(
    items: List[ContinuationSessionItem],
    extra_warnings: List[str],
) -> ContinuationQueryResponse:
    """Guarantee final query JSON stays under _CONTINUATION_QUERY_SERIALIZED_CAP.

    Prefer per-item summary/topics clipping with explicit unknown_fields.
    Recompute health and the exact unknown-item count warning from the final
    items after every clip. The delivered model_dump() UTF-8 size — including
    the clipping warning — must be at or below the cap. Never omit an already
    selected item; if ordinary clipping stalls, apply a deterministic backstop
    to safe text/warning fields only.
    """
    clip_warning = "Continuation payload clipped to serialized size bound."
    # Read invariant: warning emits only after a real text reduction.
    cap_clipped = False

    def _candidate() -> ContinuationQueryResponse:
        warns = list(extra_warnings)
        if cap_clipped:
            warns.append(clip_warning)
        return _continuation_query_response_from_items(items, warns)

    resp = _candidate()
    if (
        _continuation_query_serialized_len(resp.model_dump())
        <= _CONTINUATION_QUERY_SERIALIZED_CAP
    ):
        return resp

    # Halving reaches empty summaries/topics in ~log2(n) rounds.
    for _ in range(64):
        resp = _candidate()
        if (
            _continuation_query_serialized_len(resp.model_dump())
            <= _CONTINUATION_QUERY_SERIALIZED_CAP
        ):
            return resp
        progressed = False
        # Largest summaries first so small items are preserved longer.
        order = sorted(
            range(len(items)),
            key=lambda i: len(items[i].summary or "")
            + sum(len(t) for t in items[i].topics),
            reverse=True,
        )
        for idx in order:
            resp = _candidate()
            if (
                _continuation_query_serialized_len(resp.model_dump())
                <= _CONTINUATION_QUERY_SERIALIZED_CAP
            ):
                return resp
            if _clip_item_for_cap(items[idx]):
                progressed = True
                cap_clipped = True
        if not progressed:
            break

    # Deterministic backstop: clear remaining text, then shrink warnings.
    for item in items:
        if _force_clear_item_text_for_cap(item):
            cap_clipped = True
    resp = _candidate()
    if (
        _continuation_query_serialized_len(resp.model_dump())
        <= _CONTINUATION_QUERY_SERIALIZED_CAP
    ):
        return resp

    # Shrink warning strings / drop trailing warnings; keep all item slots.
    warns: List[str] = []
    if cap_clipped:
        warns.append(clip_warning)
    for w in extra_warnings:
        if isinstance(w, str) and w.strip() and w != clip_warning:
            warns.append(w.strip()[: max(16, _CONTINUATION_WARNING_LEN // 4)])
    while True:
        resp = _continuation_query_response_from_items(items, warns)
        if (
            _continuation_query_serialized_len(resp.model_dump())
            <= _CONTINUATION_QUERY_SERIALIZED_CAP
        ):
            return resp
        if len(warns) > 1:
            warns.pop()
            continue
        if warns and len(warns[0]) > 8:
            warns[0] = warns[0][: max(8, len(warns[0]) // 2)]
            continue
        # Absolute floor: empty warnings, skeleton items only. Measure before
        # return — never deliver an over-cap or dishonest response. Health
        # follows the final item set (gaps only when unknown_fields exist).
        gap_count = sum(1 for it in items if it.unknown_fields)
        if not items:
            floor_health = "empty"
        elif gap_count > 0:
            floor_health = "gaps_present"
        else:
            floor_health = "ready"
        floor = ContinuationQueryResponse(
            health=floor_health,  # type: ignore[arg-type]
            items=items,
            warnings=[],
        )
        if (
            _continuation_query_serialized_len(floor.model_dump())
            <= _CONTINUATION_QUERY_SERIALIZED_CAP
        ):
            return floor
        # Misconfigured constants: even the schema skeleton exceeds the cap.
        raise HTTPException(
            status_code=500,
            detail=_CONTINUATION_CAP_MISCONFIG_DETAIL,
        )


def _audit_continuation(
    operation: str,
    caller_source: str,
    health: str,
    requested_limit: Optional[int] = None,
    returned_count: Optional[int] = None,
) -> None:
    """Metadata-only access log — never store filters beyond limit or content."""
    now = datetime.now(timezone.utc).isoformat()
    write_query(
        """INSERT INTO continuation_access_log
           (accessed_at, operation, caller_source, requested_limit, returned_count, health)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            now,
            operation,
            _normalize_caller_source(caller_source),
            requested_limit,
            returned_count,
            health,
        ),
    )


def _artifact_counts_for_sessions(session_ids: List[str]) -> Dict[str, int]:
    if not session_ids:
        return {}
    placeholders = ",".join("?" for _ in session_ids)
    rows = read_query(
        f"""SELECT session_id, COUNT(*) AS cnt
            FROM session_artifacts
            WHERE session_id IN ({placeholders})
            GROUP BY session_id""",
        tuple(session_ids),
    )
    return {r["session_id"]: int(r["cnt"]) for r in rows}


@router.get("/continuation/status", response_model=ContinuationStatusResponse)
async def continuation_status(
    caller_source: str = Query(default="unknown"),
):
    """Bounded continuation health — counts and warnings only, never summaries."""
    closed_rows = read_query(
        """SELECT id, summary, topics, ended_at FROM sessions
           WHERE ended_at IS NOT NULL
           ORDER BY ended_at DESC
           LIMIT ?""",
        (_CONTINUATION_STATUS_WINDOW,),
    )
    # counts.closed / counts.gaps share this newest-eight window only.
    window_closed = len(closed_rows)

    gap_count = 0
    warnings: List[str] = []
    for row in closed_rows:
        topics, topics_ok = _parse_session_topics(row.get("topics"))
        del topics  # unused — presence check only
        if (not _summary_present(row.get("summary"))) or (not topics_ok):
            gap_count += 1

    # Bound/sanitize before response construction — overlong or non-scalar
    # values must never raise ValidationError or skip audit.
    latest_closed_at: Optional[str] = None
    if closed_rows:
        bounded_latest, latest_degraded = _bound_timestamp(
            closed_rows[0].get("ended_at")
        )
        if latest_degraded:
            warnings.append(_LATEST_CLOSED_AT_DEGRADED_WARNING)
            latest_closed_at = bounded_latest or None
        else:
            latest_closed_at = bounded_latest or None

    if window_closed == 0:
        health = "empty"
        warnings.append("No closed sessions available for continuation.")
    elif gap_count > 0:
        health = "gaps_present"
        warnings.append(
            f"{gap_count} of {window_closed} recent closed sessions have gaps."
        )
    else:
        health = "ready"

    # Existence beyond the window is a bounded warning, never a mixed-scope count.
    total_closed_rows = read_query(
        "SELECT COUNT(*) AS cnt FROM sessions WHERE ended_at IS NOT NULL"
    )
    total_closed = int(total_closed_rows[0]["cnt"]) if total_closed_rows else 0
    if total_closed > _CONTINUATION_STATUS_WINDOW:
        warnings.append(
            f"Status window covers {_CONTINUATION_STATUS_WINDOW} newest closed sessions."
        )

    resp = ContinuationStatusResponse(
        health=health,  # type: ignore[arg-type]
        counts=ContinuationCounts(closed=window_closed, gaps=gap_count),
        latest_closed_at=latest_closed_at,
        warnings=_bound_warnings(warnings),
    )
    _audit_continuation(
        operation="status",
        caller_source=caller_source,
        health=resp.health,
        requested_limit=None,
        returned_count=0,
    )
    return resp


@router.post("/continuation/query", response_model=ContinuationQueryResponse)
async def continuation_query(req: ContinuationQueryRequest):
    """Return newest closed sessions under the continuation.v1 bound (max 8)."""
    limit = req.limit
    rows = read_query(
        """SELECT id, source, started_at, ended_at, topics, summary
           FROM sessions
           WHERE ended_at IS NOT NULL
           ORDER BY ended_at DESC
           LIMIT ?""",
        (limit,),
    )
    counts = _artifact_counts_for_sessions([r["id"] for r in rows])
    items: List[ContinuationSessionItem] = []
    extra_warnings: List[str] = []
    field_clip_warned = False
    _field_clip_markers = (
        "summary_truncated",
        "topics_truncated",
        "id_truncated",
        "started_at_truncated",
        "ended_at_truncated",
    )
    for row in rows:
        item = _session_item_from_row(row, counts.get(row["id"], 0))
        if any(m in item.unknown_fields for m in _field_clip_markers):
            if not field_clip_warned:
                extra_warnings.append(
                    "One or more session fields clipped to continuation bounds."
                )
                field_clip_warned = True
        items.append(item)

    # Health, unknown-item count warning, and serialized-size clip warning are
    # finalized inside the cap enforcer from the post-clip item set.
    resp = _enforce_continuation_query_cap(items, extra_warnings)
    _audit_continuation(
        operation="query",
        caller_source=req.caller_source,
        health=resp.health,
        requested_limit=limit,
        returned_count=len(resp.items),
    )
    return resp


def _close_receipt(session_id: str):
    """Confirm an exact close for its owner without returning summary or topics."""
    from fastapi.responses import JSONResponse
    from brain.auth_company import company_vault_enabled, current_request, get_auth

    owner = None
    if company_vault_enabled():
        request = current_request()
        auth = get_auth(request) if request is not None else None
        if auth is None or auth.role not in {"admin", "profile"}:
            raise HTTPException(401, "unauthorized")
        if auth.role == "profile":
            owner = getattr(auth.profile, "slug", None)
            if not owner:
                raise HTTPException(401, "unauthorized")

    rows = read_query(
        "SELECT source, ended_at, summary, topics FROM sessions WHERE id = ?", (session_id,)
    )
    if not rows:
        raise HTTPException(404, "Session not found")
    row = rows[0]
    if owner is not None and row["source"] != owner:
        raise HTTPException(403, "session profile mismatch")

    ended = row["ended_at"]
    closed = isinstance(ended, str) and bool(ended.strip())
    digest = None
    if closed:
        try:
            topics = json.loads(row["topics"])
        except (TypeError, ValueError, RecursionError):
            topics = None
        summary = row["summary"]
        if (isinstance(topics, list) and all(isinstance(t, str) and _is_unicode_scalar_text(t) for t in topics)
                and (summary is None or isinstance(summary, str) and _is_unicode_scalar_text(summary))):
            # The CLI uses the same ordered encoding. None and "" are distinct.
            payload = json.dumps([session_id, summary, topics], ensure_ascii=True, separators=(",", ":"))
            digest = hashlib.sha256(payload.encode("ascii")).hexdigest()

    return JSONResponse(
        {"schema_version": "end-receipt.v1", "session_id": session_id,
         "lifecycle_status": "closed" if closed else "open", "digest": digest},
        headers={"Cache-Control": "no-store", "Vary": "Authorization"},
    )


@router.get("/{session_id}/capture-status", response_model=CaptureStatusResponse)
async def capture_status(session_id: str, receipt: Optional[str] = None):
    """Return the standard counts, or an owner-only receipt for an uncertain close."""
    if receipt is not None:
        if receipt != "close":
            raise HTTPException(422, "Invalid receipt type.")
        return await asyncio.to_thread(_close_receipt, session_id)
    rows = read_query(
        """SELECT
               s.id AS session_id,
               CASE WHEN s.ended_at IS NULL THEN 'open' ELSE 'closed' END
                   AS lifecycle_status,
               SUM(CASE WHEN a.type = 'insight' THEN 1 ELSE 0 END)
                   AS insight_count,
               SUM(CASE
                       WHEN a.type IS NOT NULL
                        AND a.type NOT IN ('insight', 'activity') THEN 1
                       ELSE 0
                   END) AS artifact_count
           FROM sessions AS s
           LEFT JOIN session_artifacts AS a ON a.session_id = s.id
           WHERE s.id = ?
           GROUP BY s.id, s.ended_at""",
        (session_id,),
    )
    if not rows:
        raise HTTPException(status_code=404, detail="Session not found")

    row = rows[0]
    insight_count = int(row["insight_count"] or 0)
    artifact_count = int(row["artifact_count"] or 0)
    capture_count = insight_count + artifact_count
    return CaptureStatusResponse(
        session_id=row["session_id"],
        lifecycle_status=row["lifecycle_status"],
        insight_count=insight_count,
        artifact_count=artifact_count,
        capture_count=capture_count,
        capture_ready=capture_count > 0,
    )


def _validate_expiry_tags(tags) -> None:
    """VX/D: a malformed valid_until tag is a 400 before anything persists."""
    from brain.valid_until_backfill import expiry_from_tags

    try:
        expiry_from_tags([t for t in (tags or []) if isinstance(t, str)])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _slugify_scope(value: str) -> str:
    """Normalize scope to a slug-safe lowercase token, or raise HTTP 400."""
    import re as _re

    text = value.strip()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise HTTPException(status_code=400, detail="scope contains control characters")
    if len(text) > 80:
        raise HTTPException(status_code=400, detail="scope exceeds 80 characters")
    slug = _re.sub(r"[^a-z0-9_-]+", "-", text.lower()).strip("-_")
    slug = _re.sub(r"-{2,}", "-", slug)
    if not slug:
        raise HTTPException(status_code=400, detail="scope is empty after normalization")
    if len(slug) > 80:
        raise HTTPException(status_code=400, detail="scope exceeds 80 characters")
    return slug


def _normalize_insight_structured(req: InsightRequest) -> None:
    """Validate and normalize optional structured InsightRequest fields in place."""
    for value in (
        req.title,
        req.kind,
        req.scope,
        req.source_url,
        req.valid_until,
        req.resolves_note_id,
        req.supersedes_note_id,
        req.contradicts_note_id,
    ):
        if value is not None:
            _require_unicode_scalar_text(value)
    _require_unicode_scalar_request_tree(req.applies_to_ids or [])

    if req.kind is not None:
        kind = req.kind.strip().lower()
        if kind == "skills":
            kind = "skill"
        if kind:
            try:
                from brain.utils.classification import load_taxonomy

                allowed = sorted(
                    (load_taxonomy().axes.get("kind", {}).get("values") or {}).keys()
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail="taxonomy unavailable; cannot validate kind",
                ) from exc
            if not allowed:
                raise HTTPException(
                    status_code=503,
                    detail="taxonomy has no allowed kinds configured",
                )
            if kind not in allowed:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"unknown kind {kind!r}; allowed kinds: {', '.join(allowed)}"
                    ),
                )
            req.kind = kind
        else:
            req.kind = None

    if req.valid_until is not None and req.valid_until.strip():
        from brain.valid_until_backfill import expiry_from_tags

        raw = req.valid_until.strip()
        try:
            req.valid_until = expiry_from_tags([f"valid_until:{raw}"]) or raw
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    elif req.valid_until is not None and not req.valid_until.strip():
        req.valid_until = None

    if req.scope is not None:
        if req.scope.strip():
            req.scope = _slugify_scope(req.scope)
        else:
            req.scope = None

    if req.title is not None:
        req.title = req.title.strip() or None
    for attr in (
        "source_url",
        "resolves_note_id",
        "supersedes_note_id",
        "contradicts_note_id",
    ):
        value = getattr(req, attr)
        if isinstance(value, str):
            setattr(req, attr, value.strip() or None)
    req.applies_to_ids = [
        item.strip()
        for item in (req.applies_to_ids or [])
        if isinstance(item, str) and item.strip()
    ]


_STRUCTURED_META_KEYS = (
    "title",
    "kind",
    "scope",
    "valid_until",
    "resolves_note_id",
    "supersedes_note_id",
    "contradicts_note_id",
    "applies_to_ids",
)


def _normalize_artifact_structured_metadata(metadata: Optional[Dict]) -> Dict:
    """Apply the same structured-field validator to session_artifact metadata (M9)."""
    meta = dict(metadata or {})
    if not any(k in meta and meta[k] is not None for k in _STRUCTURED_META_KEYS):
        return meta
    applies = meta.get("applies_to_ids")
    if applies is not None and not isinstance(applies, list):
        raise HTTPException(status_code=400, detail="applies_to_ids must be a list of note ids")
    for str_key in (
        "title", "kind", "scope", "valid_until",
        "resolves_note_id", "supersedes_note_id", "contradicts_note_id",
    ):
        val = meta.get(str_key)
        if val is not None and not isinstance(val, str):
            raise HTTPException(status_code=400, detail=f"{str_key} must be a string")
    probe = InsightRequest(
        content="artifact",
        tags=_metadata_tags(meta),
        title=meta.get("title"),
        kind=meta.get("kind"),
        scope=meta.get("scope"),
        valid_until=meta.get("valid_until"),
        resolves_note_id=meta.get("resolves_note_id"),
        supersedes_note_id=meta.get("supersedes_note_id"),
        contradicts_note_id=meta.get("contradicts_note_id"),
        applies_to_ids=list(applies or []),
    )
    _normalize_insight_structured(probe)
    for key in _STRUCTURED_META_KEYS:
        val = getattr(probe, key)
        if val:
            meta[key] = val
        else:
            meta.pop(key, None)
    return meta


def _tags_with_expiry(tags: List[str], valid_until: Optional[str]) -> List[str]:
    out = list(tags or [])
    if valid_until:
        tag = f"valid_until:{valid_until}"
        if not any(isinstance(t, str) and t.startswith("valid_until:") for t in out):
            out.append(tag)
    return out


def _metadata_tags(metadata) -> list:
    raw = (metadata or {}).get("tags")
    if not isinstance(raw, list):
        return []
    return [t for t in raw if isinstance(t, str)]


_DEFAULT_WRITE_QUERY = write_query


def _replay_lesson(conn, session_id, replay, now):
    """Reuse the artifact and restore work only when no worker can finish it.

    The caller holds BEGIN IMMEDIATE. Keep prior failed/drained attempts for
    diagnostics and leave already ingested, pending and in-flight jobs alone.
    """
    prior = conn.execute(
        "SELECT id, ingested FROM session_artifacts WHERE session_id=? AND type='insight' "
        "AND content=? AND metadata=? AND source_url IS ? ORDER BY ingested DESC, id LIMIT 1",
        (session_id, *replay),
    ).fetchone()
    if prior is None:
        return None
    aid = int(prior[0])
    if not prior[1]:
        conn.execute(
            """INSERT INTO ingest_queue (artifact_id, priority, created_at)
               SELECT ?, 1, ? WHERE NOT EXISTS (
                   SELECT 1 FROM ingest_queue
                   WHERE artifact_id=? AND status IN ('pending','processing')
               )""",
            (aid, now, aid),
        )
    return aid


def _store_capture(session_id, sql, params, priority, now, *, replay=None):
    """Store the artifact and the queue entry together on one SQLite connection."""
    enqueue = {
        1: "INSERT INTO ingest_queue (artifact_id, priority, created_at) VALUES (?, 1, ?)",
        3: "INSERT INTO ingest_queue (artifact_id, priority, created_at) VALUES (?, ?, ?)",
    }[priority]
    queue_values = (now,) if priority == 1 else (priority, now)
    if write_query is not _DEFAULT_WRITE_QUERY:
        # A custom write adapter owns its own transaction boundaries.
        aid = write_query(sql, params)
        write_query(enqueue, (aid, *queue_values))
        return aid
    with transaction(immediate=True) as conn:
        _company_require_write(session_id)
        if replay is not None:
            aid = _replay_lesson(conn, session_id, replay, now)
            if aid is not None:
                return aid
        aid = conn.execute(sql, params).lastrowid
        conn.execute(enqueue, (aid, *queue_values))
        return aid


@router.post("/{session_id}/artifact")
async def session_artifact(session_id: str, artifact: SessionArtifact):
    """Capture a URL/doc/image/code shared in conversation.

    Activity/telemetry types are privacy-normalized and stored without ingest.
    """
    # Reject non-Unicode-scalar direct text binds and metadata tree before
    # classification, author lookup, SQLite, or queue. ASCII-escaped storage is
    # not enough: judge json.loads rematerializes surrogates into the response.
    _require_unicode_scalar_text(artifact.type)
    _require_unicode_scalar_text(artifact.content)
    if artifact.source_url is not None:
        _require_unicode_scalar_text(artifact.source_url)
    _require_unicode_scalar_request_tree(artifact.metadata)
    normalized_meta = _normalize_artifact_structured_metadata(artifact.metadata)
    _validate_expiry_tags(_metadata_tags(normalized_meta))
    _company_require_write(session_id)
    from brain.auth_company import company_vault_enabled, current_request

    if company_vault_enabled() and current_request() is not None:
        from brain.api.lessons import reject_reserved_session_tags

        reject_reserved_session_tags(_metadata_tags(normalized_meta), current_request())
    now = datetime.now(timezone.utc).isoformat()

    legacy_code_event = _is_legacy_tracker_code(
        artifact.type,
        artifact.content,
        normalized_meta,
        artifact.source_url,
    )
    if _is_activity_artifact(
        artifact.type,
        artifact.content,
        normalized_meta,
        artifact.source_url,
    ):
        a_type, a_content, a_meta = normalize_activity_artifact(
            artifact.type,
            artifact.content,
            normalized_meta,
            artifact.source_url,
        )
        artifact_id = await asyncio.to_thread(
            write_query,
            """INSERT INTO session_artifacts
               (session_id, type, content, source_url, metadata, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (session_id, a_type, a_content, None, json.dumps(a_meta), now),
        )
        # Non-semantic: never enqueue activity rows for note ingest.
        # Ambiguous old-tracker type=code envelope: explicit outcome (not generic
        # stored) so callers know semantic snippets need metadata/source_url.
        if legacy_code_event is not None:
            return {
                "artifact_id": artifact_id,
                "status": _LEGACY_CODE_ACTIVITY_STATUS,
                "resubmit_hint": _LEGACY_CODE_RESUBMIT_HINT,
            }
        return {"artifact_id": artifact_id, "status": "stored"}

    artifact_id = await asyncio.to_thread(
        _store_capture,
        session_id,
        """INSERT INTO session_artifacts
           (session_id, type, content, source_url, metadata, created_at)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            session_id,
            artifact.type,
            artifact.content,
            artifact.source_url,
            _session_queue_metadata(normalized_meta, session_id),
            now,
        ),
        3, now,
    )

    artifact_tags = _tags_with_expiry(
        _metadata_tags(normalized_meta),
        normalized_meta.get("valid_until") if isinstance(normalized_meta.get("valid_until"), str) else None,
    )
    note = await _company_sync_lesson(
        content=artifact.content,
        kind="artifact",
        session_id=session_id,
        tags=artifact_tags,
        source_url=artifact.source_url,
        title=(
            normalized_meta.get("title")
            if isinstance(normalized_meta.get("title"), str) and normalized_meta.get("title")
            else (artifact.content or "")[:80] or "artifact"
        ),
        applies_to=normalized_meta.get("scope") if isinstance(normalized_meta.get("scope"), str) else None,
        artifact_type=artifact.type,
    )
    out = {"artifact_id": artifact_id, "status": "queued_for_ingest"}
    if note:
        out["note"] = note
    return out


def _validate_lesson_capture(content: str, tags: List[str]) -> None:
    """Reject partial structured lessons before acknowledging or enqueueing them."""
    # A truncated header can end immediately after the reserved marker.
    # Tags alone also appear on ordinary notes and do not opt them in.
    if not re.match(r"[\s\ufeff]*VERIFIED_LESSON\b", content):
        return
    lines = content.splitlines()
    header = re.fullmatch(r"VERIFIED_LESSON polarity=(worked|failed-path) id=([0-9a-f]{16})", lines[0])
    labels = (r"PROBLEM", r"RULE", r"EVIDENCE \([\w-]+\)", r"AGENT", r"SESSION")
    if (not header or len(lines) != 6
            or any(not re.fullmatch(label + r": \S.*", line)
                   for label, line in zip(labels, lines[1:]))
            or any(tag.startswith("rule:") and tag != "rule:" + header[2] for tag in tags)):
        raise HTTPException(422, "Incomplete verified lesson. Send the full record using standard input.")


@router.post("/{session_id}/insight")
async def session_insight(session_id: str, req: InsightRequest):
    """Capture an explicit insight from the session with higher priority."""
    # Reject non-Unicode-scalar content and tags before author lookup / SQLite.
    _require_unicode_scalar_text(req.content)
    _require_unicode_scalar_request_tree(req.tags)
    _normalize_insight_structured(req)
    _validate_expiry_tags(req.tags)
    _company_require_write(session_id)
    from brain.auth_company import company_vault_enabled, current_request

    if company_vault_enabled() and current_request() is not None:
        from brain.api.lessons import reject_reserved_session_tags

        reject_reserved_session_tags(list(req.tags or []), current_request())
    _validate_lesson_capture(req.content, req.tags)
    now = datetime.now(timezone.utc).isoformat()

    queue_meta: Dict[str, object] = {"tags": list(req.tags or [])}
    if req.title:
        queue_meta["title"] = req.title
    if req.kind:
        queue_meta["kind"] = req.kind
    if req.scope:
        queue_meta["scope"] = req.scope
    if req.source_url:
        queue_meta["source_url"] = req.source_url
    if req.valid_until:
        queue_meta["valid_until"] = req.valid_until
    if req.resolves_note_id:
        queue_meta["resolves_note_id"] = req.resolves_note_id
    if req.supersedes_note_id:
        queue_meta["supersedes_note_id"] = req.supersedes_note_id
    if req.contradicts_note_id:
        queue_meta["contradicts_note_id"] = req.contradicts_note_id
    if req.applies_to_ids:
        queue_meta["applies_to_ids"] = list(req.applies_to_ids)

    meta_json = _session_queue_metadata(queue_meta, session_id)
    if req.source_url is not None:
        sql = """INSERT INTO session_artifacts
                 (session_id, type, content, source_url, metadata, created_at)
                 VALUES (?, 'insight', ?, ?, ?, ?)"""
        params = (session_id, req.content, req.source_url, meta_json, now)
    else:
        sql = """INSERT INTO session_artifacts
                 (session_id, type, content, metadata, created_at)
                 VALUES (?, 'insight', ?, ?, ?)"""
        params = (session_id, req.content, meta_json, now)
    replay = None
    if not company_vault_enabled() and req.content.startswith("VERIFIED_LESSON polarity="):
        replay = (req.content, meta_json, req.source_url)
    artifact_id = await asyncio.to_thread(
        _store_capture, session_id, sql, params, 1, now, replay=replay
    )

    company_kind = (
        req.kind
        if req.kind in {"insight", "lesson", "artifact", "session_end"}
        else "insight"
    )
    company_tags = _tags_with_expiry(list(req.tags or []), req.valid_until)
    note = await _company_sync_lesson(
        content=req.content,
        kind=company_kind,
        session_id=session_id,
        tags=company_tags,
        title=(req.title or req.content[:80]),
        source_url=req.source_url,
        applies_to=req.scope,
    )
    out = {"artifact_id": artifact_id, "status": "queued_priority"}
    if note:
        out["note"] = note
    return out


@router.post("/{session_id}/end")
async def session_end(session_id: str, req: SessionEnd):
    """Close session, trigger async processing."""
    if req.summary is not None:
        _require_unicode_scalar_text(req.summary)
    for topic in req.topics:
        _require_unicode_scalar_text(topic)
    _company_require_write(session_id)
    now = datetime.now(timezone.utc).isoformat()

    # Stamp the summary note before close so the open-session gate still passes.
    note = None
    if req.summary:
        note = await _company_sync_lesson(
            content=req.summary,
            kind="session_end",
            session_id=session_id,
            tags=[f"topic:{t}" for t in (req.topics or [])[:12]],
            title=f"session-end:{session_id}",
        )

    await asyncio.to_thread(
        write_query,
        """UPDATE sessions SET ended_at = ?, summary = ?, topics = ?
           WHERE id = ?""",
        (now, req.summary, json.dumps(req.topics), session_id),
    )

    out = {"status": "closed", "session_id": session_id}
    if note:
        out["note"] = note
    return out


# === phase1-batch-a additions inserted === (endpoints)
@router.post("/{session_id}/judge", response_model=JudgeResult)
async def judge_session(session_id: str):
    """Local-NLP-style summary of a closed session.

    Reads sessions + session_artifacts tables. Computes simple statistics
    without invoking Claude. Useful as a SessionStop hook trigger to answer
    'what did this session touch?'.
    """
    from brain.auth_company import enforce_company_admin_here

    enforce_company_admin_here()
    rows = read_query("SELECT * FROM sessions WHERE id = ?", (session_id,))
    if not rows:
        return JudgeResult(session_id=session_id)
    sess = rows[0]

    arts = read_query(
        "SELECT type, content, source_url, metadata, created_at "
        "FROM session_artifacts WHERE session_id = ? ORDER BY created_at",
        (session_id,),
    )

    by_type: Counter = Counter()
    files: List[str] = []
    urls: List[str] = []
    queries: List[str] = []
    notes_loaded: List[str] = []

    for a in arts:
        t = a.get("type") or "unknown"
        by_type[t] += 1
        content = a.get("content") or ""
        meta_raw = a.get("metadata") or "{}"
        try:
            meta = json.loads(meta_raw) if isinstance(meta_raw, str) else (meta_raw or {})
        except Exception:
            meta = {}

        if t in ("tool_use", "edit", "write", "read"):
            path = meta.get("file_path") or meta.get("path") or content
            if path and isinstance(path, str):
                files.append(path)
        elif t == "url" or a.get("source_url"):
            urls.append(a.get("source_url") or content)
        elif t == "search":
            queries.append(content)
        elif t == "note_load":
            note_id = meta.get("note_id") or content
            if note_id:
                notes_loaded.append(note_id)

    duration = None
    started_at = sess.get("started_at")
    ended_at = sess.get("ended_at")
    if started_at and ended_at:
        try:
            t0 = datetime.fromisoformat(started_at)
            t1 = datetime.fromisoformat(ended_at)
            duration = (t1 - t0).total_seconds()
        except Exception:
            pass

    topics_raw = sess.get("topics") or "[]"
    try:
        topics = json.loads(topics_raw) if isinstance(topics_raw, str) else (topics_raw or [])
    except Exception:
        topics = []

    return JudgeResult(
        session_id=session_id,
        started_at=started_at,
        ended_at=ended_at,
        duration_seconds=duration,
        artifact_count=len(arts),
        by_type=dict(by_type),
        files_touched=sorted(set(files)),
        distinct_files=len(set(files)),
        distinct_urls=len(set(urls)),
        queries=queries[:20],
        notes_loaded=sorted(set(notes_loaded)),
        summary=sess.get("summary"),
        topics=topics,
    )


@router.post("/{session_id}/extract-insights")
async def extract_session_insights(session_id: str, req: ExtractInsightsRequest):
    """Surface candidate insights from a session without invoking Claude.

    Local frequency analysis of session_artifacts. mode='propose' returns
    candidates only. mode='write' also routes them through the canonical
    /patterns/record upsert path (with origin='extract_session_insights')
    so behavior matches record_pattern: dedupe by (type, description),
    confidence bumps on repeat.
    """
    from brain.auth_company import enforce_company_admin_here

    enforce_company_admin_here()
    import re as _re

    arts = read_query(
        "SELECT type, content, source_url, metadata, created_at "
        "FROM session_artifacts WHERE session_id = ?",
        (session_id,),
    )

    files: Counter = Counter()
    urls: Counter = Counter()
    queries: Counter = Counter()
    tool_types: Counter = Counter()
    keyword_pool: Counter = Counter()

    # Widened filter: extract recurring keywords from ALL content-bearing
    # artifact types (code, insight, document, local-memory, etc.).
    _STOPWORDS = {
        "about", "above", "after", "again", "against", "before", "being",
        "below", "between", "could", "doing", "during", "every", "from",
        "have", "having", "into", "more", "most", "myself", "other",
        "ourselves", "over", "same", "should", "some", "such", "than",
        "that", "their", "theirs", "them", "then", "there", "these",
        "they", "this", "those", "through", "under", "until", "very",
        "what", "when", "where", "which", "while", "with", "would",
        "your", "yours", "code", "test", "file", "files", "function",
    }
    _WORD_RE = _re.compile(r"[A-Za-z][A-Za-z0-9_-]{4,}")

    for a in arts:
        t = a.get("type") or "unknown"
        tool_types[t] += 1
        meta_raw = a.get("metadata") or "{}"
        try:
            meta = json.loads(meta_raw) if isinstance(meta_raw, str) else (meta_raw or {})
        except Exception:
            meta = {}

        content = a.get("content") or ""

        if t in ("tool_use", "edit", "write", "read"):
            path = meta.get("file_path") or meta.get("path") or content
            if path and isinstance(path, str):
                files[path] += 1
        elif t == "url" or a.get("source_url"):
            url = a.get("source_url") or content
            if url:
                urls[url] += 1
        elif t == "search":
            q = content
            if q:
                queries[q] += 1

        # Keyword pool covers all types with text content (code, insight,
        # document, local-memory, video_transcript, audit-report, etc.).
        if content and len(content) < 8000:
            for w in _WORD_RE.findall(content.lower())[:200]:
                if w in _STOPWORDS:
                    continue
                keyword_pool[w] += 1

    proposals = []

    for path, n in files.most_common(req.max_proposals):
        if n < req.min_evidence_count:
            break
        proposals.append({
            "type": "recurring_file",
            "description": f"File `{path}` touched {n} times in session",
            "evidence": [{"path": path, "count": n, "session_id": session_id}],
            "confidence": min(0.5, n / 10.0),
        })

    for q, n in queries.most_common(req.max_proposals):
        if n < req.min_evidence_count:
            break
        proposals.append({
            "type": "recurring_query",
            "description": f"Search query repeated {n} times: '{q[:80]}'",
            "evidence": [{"query": q, "count": n, "session_id": session_id}],
            "confidence": min(0.5, n / 5.0),
        })

    for url, n in urls.most_common(req.max_proposals):
        if n < req.min_evidence_count:
            break
        proposals.append({
            "type": "recurring_url",
            "description": f"URL referenced {n} times: {url[:80]}",
            "evidence": [{"url": url, "count": n, "session_id": session_id}],
            "confidence": min(0.5, n / 5.0),
        })

    for word, n in keyword_pool.most_common(req.max_proposals * 2):
        if n < max(req.min_evidence_count, 3):
            break
        proposals.append({
            "type": "recurring_keyword",
            "description": f"Keyword '{word}' appeared {n} times across artifacts",
            "evidence": [{"keyword": word, "count": n, "session_id": session_id}],
            "confidence": min(0.4, n / 30.0),
        })

    proposals = proposals[:req.max_proposals]

    inserted = 0
    if req.mode == "write" and proposals:
        # Route through the canonical upsert path so dedup/confidence-bump
        # behaviour matches record_pattern. Import lazily to avoid an import
        # cycle between sessions.py and patterns.py.
        from brain.api.patterns import record_pattern as _record_pattern
        for p in proposals:
            try:
                await _record_pattern(
                    type=p["type"],
                    description=p["description"],
                    evidence=p["evidence"],
                    confidence=p["confidence"],
                    origin="extract_session_insights",
                )
                inserted += 1
            except Exception:
                pass

    return {
        "session_id": session_id,
        "mode": req.mode,
        "proposals": proposals,
        "inserted_to_patterns": inserted,
        "tool_type_breakdown": dict(tool_types),
    }
    # === phase1-batch-c batch-c session fixes ===
# === end phase1-batch-a endpoints ===


@router.get("/{session_id}")
async def get_session(session_id: str):
    """Get session details with artifacts."""
    rows = await asyncio.to_thread(read_query, "SELECT * FROM sessions WHERE id = ?", (session_id,))
    if not rows:
        return {"error": "Session not found"}

    session = rows[0]
    artifacts = await asyncio.to_thread(read_query,
        "SELECT * FROM session_artifacts WHERE session_id = ? ORDER BY created_at",
        (session_id,),
    )

    return {**session, "artifacts": artifacts}


@router.get("/")
async def list_sessions(limit: int = 20):
    """List recent sessions."""
    rows = await asyncio.to_thread(read_query,
        "SELECT * FROM sessions ORDER BY started_at DESC LIMIT ?",
        (limit,),
    )
    return rows
