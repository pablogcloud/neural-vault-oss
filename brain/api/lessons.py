# brain/api/lessons.py
"""Company lesson capture: sync-write notes with profile provenance."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from brain.auth_company import company_vault_enabled, require_admin, require_auth
from brain.database import read_query, transaction
from brain.rights import (
    artifact_is_imported,
    decide_rights,
    rights_actor_is_service,
    stamp_rights,
)

router = APIRouter(prefix="/lessons", tags=["lessons"])

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_ATTEMPT_TAG_RE = re.compile(r"^[0-9a-f]{16}$")
RESERVED_PUBLICATION_TAGS = frozenset({"verified-lesson", "publication_state:published"})


def reject_reserved_session_tags(tags: list[str], request: Request) -> None:
    """Reject reserved publication markers before session endpoints write or enqueue."""
    if any(tag.strip().lower() in RESERVED_PUBLICATION_TAGS for tag in tags):
        require_admin(request)
        raise HTTPException(422, "explicit publication approval required")


def _allowed_divisions() -> frozenset[str]:
    raw = (os.environ.get("VAULT_ORG_UNITS") or "unit-a,unit-b,unit-c").strip()
    units = [u.strip().lower() for u in raw.split(",") if u.strip()]
    out = {"shared"}
    for u in units:
        out.add(u if u.startswith("bu:") else f"bu:{u}")
    return frozenset(out)


class LessonCaptureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    publish_verified: Literal["admin", "auto"] | None = None
    division: str | None = None

    @field_validator("division")
    @classmethod
    def _validate_division(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if v not in _allowed_divisions():
            raise ValueError(f"unsupported division: {v}")
        return v
    content: str = Field(..., min_length=3)
    title: str | None = None
    kind: str = Field(default="insight")
    tags: list[str] = Field(default_factory=list)
    source_url: str | None = None
    applies_to: str | None = None
    session_id: str | None = None
    artifact_type: str | None = None
    confidence: float = 0.5


def _slugify(title: str) -> str:
    slug = _SLUG_RE.sub("-", title.lower()).strip("-")
    return slug[:48] or "lesson"


def _write_note(
    *,
    title: str,
    body: str,
    provenance: str,
    tags: list[str],
    source_url: str | None = None,
    category: str = "insights",
    session_id: str | None = None,
    staff_own_text: bool = False,
    imported: bool = False,
    approved_by: str | None = None,
    division: str | None = None,
    conn=None,
) -> dict:
    """Insert a note stamped provenance:<slug> and session:<id>.

    Vectors stay with the embed worker. This path does not download a model.
    Pass conn to keep this insert in the caller's transaction.
    """
    content_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
    note_id = f"{_slugify(title)}_{content_hash[:8]}"

    def _existing_row(active):
        return active.execute(
            """SELECT id, publication_state, sensitivity, retracted_at,
                      approved_by, valid_until, provenance, tags
                 FROM notes WHERE id = ?""",
            (note_id,),
        ).fetchone()

    def _tag_values(tag_items: list[str], prefix: str) -> list[str]:
        return [t[len(prefix) :] for t in tag_items if isinstance(t, str) and t.startswith(prefix)]

    def _replay_receipt(row, incoming_tags: list[str]) -> dict | None:
        """Return an idempotent receipt only when retrying the exact live attempt."""
        if not approved_by or row is None:
            return None
        retracted = row["retracted_at"] if hasattr(row, "keys") else row[3]
        pub_state = row["publication_state"] if hasattr(row, "keys") else row[1]
        sens = row["sensitivity"] if hasattr(row, "keys") else row[2]
        row_approved = row["approved_by"] if hasattr(row, "keys") else row[4]
        row_valid = row["valid_until"] if hasattr(row, "keys") else row[5]
        row_prov = row["provenance"] if hasattr(row, "keys") else row[6]
        raw_tags = row["tags"] if hasattr(row, "keys") else row[7]
        if (
            retracted is not None
            or pub_state != "published"
            or sens != "internal"
            or row_approved != approved_by
        ):
            return None
        try:
            existing_tags = json.loads(raw_tags or "[]")
        except (TypeError, ValueError):
            return None
        if not isinstance(existing_tags, list):
            return None
        in_attempts = _tag_values(incoming_tags, "learning-publish-attempt:")
        ex_attempts = _tag_values(existing_tags, "learning-publish-attempt:")
        in_memories = _tag_values(incoming_tags, "learning-memory:")
        ex_memories = _tag_values(existing_tags, "learning-memory:")
        in_triggers = sorted(_tag_values(incoming_tags, "skill-trigger:"))
        ex_triggers = sorted(_tag_values(existing_tags, "skill-trigger:"))
        if (
            len(in_attempts) != 1
            or not _ATTEMPT_TAG_RE.fullmatch(in_attempts[0])
            or ex_attempts != in_attempts
            or len(in_memories) != 1
            or ex_memories != in_memories
            or ex_triggers != in_triggers
        ):
            return None
        return {
            "note_id": note_id,
            "written": True,
            "replayed": True,
            "publication_state": "published",
            "valid_until": row_valid,
            "provenance": row_prov,
            "tags": existing_tags,
        }

    # VX: a valid_until: tag sets the column; malformed raises ValueError.
    from brain.valid_until_backfill import expiry_from_tags

    valid_until = expiry_from_tags(tags)
    if approved_by:
        review = (datetime.now(UTC).date() + timedelta(days=365)).isoformat()
        valid_until = min(review, valid_until or review)
        tags = [*tags, f"valid_until:{valid_until}"]
    rights = decide_rights(
        staff_own_text=staff_own_text,
        source_url=source_url,
        imported=imported,
        body=body,
    )

    def _insert(active, all_tags, now):
        active.execute(
            """INSERT INTO notes
                 (id, title, category, body, tags, strength, created_at, updated_at,
                  provenance, source_url, valid_until)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                note_id,
                title,
                category,
                body,
                json.dumps(all_tags),
                5.0,
                now,
                now,
                provenance,
                source_url,
                valid_until,
            ),
        )
        from brain.utils.review_visibility import initial_review_status

        rev_status = initial_review_status(
            system_note=bool(approved_by) or company_vault_enabled(),
        )
        if rev_status != "approved":
            try:
                active.execute(
                    "UPDATE notes SET review_status = ? WHERE id = ?",
                    (rev_status, note_id),
                )
            except sqlite3.OperationalError as exc:
                if "no such column" not in str(exc).lower():
                    raise
        active.execute(
            "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
            (note_id, title, body, json.dumps(all_tags)),
        )
        stamp_rights(active, note_id, rights)
        if approved_by:
            # Only stamp this transaction's new note. A duplicate or tombstone
            # never enters _insert and cannot acquire a fresh approval.
            approval = json.dumps(
                [note_id, content_hash, all_tags, division, approved_by, valid_until],
                separators=(",", ":"),
            )
            updated = active.execute(
                """UPDATE notes SET publication_state='published', sensitivity='internal',
                          division=?, approved_by=?, approval_digest=? WHERE id=?""",
                (
                    division,
                    approved_by,
                    hashlib.sha256(approval.encode()).hexdigest(),
                    note_id,
                ),
            )
            if updated.rowcount != 1:
                raise RuntimeError("publication failed")

    author_tag = f"provenance:{provenance}"
    stamp = [author_tag, f"kind:{category}"]
    if session_id:
        stamp.append(f"session:{session_id}")
    all_tags = list(dict.fromkeys(list(tags) + stamp))
    now = datetime.now(UTC).isoformat()

    if conn is not None:
        existing_row = _existing_row(conn)
        if existing_row is not None:
            replayed = _replay_receipt(existing_row, all_tags)
            if replayed is not None:
                return replayed
            return {"note_id": note_id, "written": False, "skipped_reason": "exists"}
        _insert(conn, all_tags, now)
    else:
        with transaction() as owned:
            existing_row = _existing_row(owned)
            if existing_row is not None:
                replayed = _replay_receipt(existing_row, all_tags)
                if replayed is not None:
                    return replayed
                return {"note_id": note_id, "written": False, "skipped_reason": "exists"}
            _insert(owned, all_tags, now)

    return {
        "note_id": note_id,
        "written": True,
        **(
            {"publication_state": "published", "valid_until": valid_until}
            if approved_by
            else {}
        ),
        "provenance": provenance,
        "tags": all_tags,
    }


@router.post("/capture")
async def capture_lesson(req: LessonCaptureRequest, request: Request):
    """Stamp the calling profile on a note.

    COMPANY_VAULT requires an open session_id bound to that profile.
    """
    auth = require_auth(request)
    if req.publish_verified or any(
        tag.strip().lower() in RESERVED_PUBLICATION_TAGS for tag in req.tags
    ):
        require_admin(request)
        if not req.publish_verified:
            raise HTTPException(422, "explicit publication approval required")
    if req.division and not req.publish_verified:
        raise HTTPException(422, "division requires publication approval")
    session_id = (req.session_id or "").strip() or None

    if company_vault_enabled():
        if not session_id:
            raise HTTPException(status_code=409, detail="session_id required")
        from brain.api.sessions import require_open_session

        require_open_session(request, session_id)

    if auth.role == "profile":
        provenance = auth.provenance_slug
    else:
        provenance = "admin"
        for tag in req.tags:
            if tag.startswith("provenance:"):
                provenance = tag.split(":", 1)[1].strip() or provenance
                break

    kind = (req.kind or "insight").strip().lower()
    if kind not in {"insight", "lesson", "artifact", "session_end"}:
        raise HTTPException(status_code=400, detail="invalid kind")

    from brain.valid_until_backfill import expiry_from_tags

    try:
        expiry_from_tags(req.tags)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if req.publish_verified:

        def linked(prefix: str) -> bool:
            values = [t[len(prefix) :] for t in req.tags if t.startswith(prefix)]
            return len(values) == 1 and bool(re.fullmatch(r"[0-9a-f]{64}", values[0]))

        if (
            kind != "insight"
            or "verified-lesson" not in req.tags
            or [t for t in req.tags if t.startswith("provenance:")]
            != ["provenance:company-learning"]
            or not linked("learning-memory:")
            or not linked("learning-event-sha256:")
            or req.applies_to
            or req.source_url
            or req.artifact_type
        ):
            raise HTTPException(422, "expected a linked company learning procedure")

    title = (req.title or req.content[:80]).strip()
    body = req.content.strip()
    staff_own_text = auth.role == "profile" and not rights_actor_is_service(
        auth.profile
    )
    imported = artifact_is_imported(req.artifact_type, body)
    if req.applies_to:
        body = f"{body}\n\napplies_to: {req.applies_to}"

    extra_tags = list(req.tags)
    if kind == "lesson":
        extra_tags.append("lesson_rule")
    elif kind == "artifact":
        extra_tags.append("session_artifact")
    elif kind == "session_end":
        extra_tags.append("session_end")
    else:
        extra_tags.append("session_insight")

    note_category = "insights" if kind in {"insight", "lesson"} else "general"
    if kind == "lesson":
        # Gate already ran. Pattern and note commit together or not at all.
        # In personal review mode, persist deferred rule data and materialize
        # the active lesson_rule pattern only on first approval.
        from brain.api.patterns import persist_pattern
        from brain.utils.review_visibility import approval_mode

        evidence = [{"applies_to": req.applies_to or "general"}]
        if session_id:
            evidence[0]["session_id"] = session_id
        defer_pattern = (not company_vault_enabled()) and approval_mode() == "review"
        with transaction() as conn:
            result = _write_note(
                title=title,
                body=body,
                provenance=provenance,
                tags=extra_tags,
                source_url=req.source_url,
                category=note_category,
                session_id=session_id,
                staff_own_text=staff_own_text,
                imported=imported,
                conn=conn,
            )
            if not defer_pattern:
                persist_pattern(
                    "lesson_rule",
                    req.content.strip(),
                    evidence,
                    float(req.confidence),
                    "lesson_rule_user",
                    conn=conn,
                )
            else:
                try:
                    rev_row = conn.execute(
                        "SELECT COALESCE(review_status, 'approved') AS review_status, retracted_at "
                        "FROM notes WHERE id = ?",
                        (result["note_id"],),
                    ).fetchone()
                    effective_status = (
                        (rev_row["review_status"] or "approved").lower()
                        if rev_row
                        else "approved"
                    )
                    is_retracted = bool(rev_row and rev_row["retracted_at"])
                except sqlite3.OperationalError as exc:
                    if "no such column" not in str(exc).lower():
                        raise
                    effective_status = "approved"
                    is_retracted = False

                if effective_status == "pending" and not is_retracted:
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
                    conn.execute(
                        """INSERT OR IGNORE INTO pending_lesson_rules
                             (note_id, description, evidence, confidence, origin, created_at)
                           VALUES (?, ?, ?, ?, ?, ?)""",
                        (
                            result["note_id"],
                            req.content.strip(),
                            json.dumps(evidence),
                            float(req.confidence),
                            "lesson_rule_user",
                            datetime.now(UTC).isoformat(),
                        ),
                    )
                elif effective_status == "approved" and not is_retracted:
                    persist_pattern(
                        "lesson_rule",
                        req.content.strip(),
                        evidence,
                        float(req.confidence),
                        "lesson_rule_user",
                        conn=conn,
                    )
    else:
        result = _write_note(
            title=title,
            body=body,
            provenance=provenance,
            tags=extra_tags,
            source_url=req.source_url,
            category=note_category,
            session_id=session_id,
            staff_own_text=staff_own_text,
            imported=imported,
            approved_by=f"company-learning:{req.publish_verified}"
            if req.publish_verified
            else None,
            division=None if req.division == "shared" else req.division,
        )
    result["kind"] = kind
    result["session_id"] = session_id
    result["display_name"] = auth.profile.display_name if auth.profile else "Admin"
    return result
