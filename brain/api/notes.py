# brain/api/notes.py
"""Direct note lookup by id.

Adds the GET /notes/{id} endpoint the AGENTS.md contract calls out as missing
(the `vault` CLI previously binary-searched /memory/notes-by-category). Returns
the note plus the agent-metadata columns, falling back to the legacy tag/body
workaround for notes written before those columns existed.
"""
from __future__ import annotations

import json
import re
import sqlite3
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException

from brain.access import marks_note_access, row_allowed
from brain.database import read_query
from brain.note_visibility import resolved_valid_until
from brain.rights import response_rights
from brain.utils.review_visibility import is_pending_or_rejected
from brain.workers.categorization_worker import LATEST_JOB_ORDER_BY_SQL

router = APIRouter(prefix="/notes", tags=["notes"])

_SOURCE_LINE = re.compile(r"^\s*Source:\s*(\S+)", re.MULTILINE)


def _tag_value(tags: List[str], prefix: str) -> Optional[str]:
    marker = prefix + ":"
    for t in tags:
        if isinstance(t, str) and t.startswith(marker):
            v = t[len(marker):].strip()
            if v:
                return v
    return None


def _string_list(raw: Any) -> List[str]:
    """JSON text or a list. Non-strings are dropped. Same rule as search."""
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, str)]
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, str)]


def _coerce_tags(raw: Any) -> List[str]:
    if isinstance(raw, list):
        return raw
    try:
        parsed = json.loads(raw or "[]")
        return parsed if isinstance(parsed, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


@router.get("/{note_id}")
@marks_note_access
async def get_note(note_id: str, include_pending: bool = False) -> Dict[str, Any]:
    """Return a single note by id, or 404 if it doesn't exist.

    Agent-metadata fields prefer the dedicated columns; when those are NULL
    (notes captured before the 2026-07-05 migration) they fall back to the
    legacy `provenance:`/`valid_until:` tags and the `Source:` body line.
    """
    rows = read_query("SELECT * FROM notes WHERE id = ?", (note_id,))
    if not rows or rows[0].get("retracted_at") or not row_allowed(rows[0]):
        raise HTTPException(status_code=404, detail=f"note not found: {note_id}")
    if not include_pending and is_pending_or_rejected(rows[0]):
        raise HTTPException(status_code=404, detail=f"note not found: {note_id}")

    n = dict(rows[0])
    tags = _coerce_tags(n.get("tags"))

    try:
        categorization = read_query(
            f"""SELECT status, primary_tag, category, baseline_category, confidence, provider, error,
                      attempt_count, updated_at, completed_at
                 FROM categorization_jobs
                WHERE note_id = ?
                ORDER BY {LATEST_JOB_ORDER_BY_SQL}
                LIMIT 1""",
            (note_id,),
        )
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc).lower():
            raise
        categorization = []
    cat = dict(categorization[0]) if categorization else {
        "status": "completed",
        "primary_tag": None,
        "category": None,
        "confidence": None,
        "provider": None,
        "error": None,
        "attempt_count": 0,
        "updated_at": None,
        "completed_at": None,
    }
    job_category = cat.get("category")
    current_category = n.get("category")
    if (
        cat.get("status") == "superseded"
        or (
            cat.get("status") == "completed"
            and job_category is not None
            and job_category != current_category
        )
        or (
            current_category != cat.get("baseline_category")
            and cat.get("status") in {"pending", "processing", "failed", "kept_legacy"}
        )
    ):
        cat["status"] = "superseded"
    cat["job_category"] = job_category
    cat["category"] = current_category

    provenance = n.get("provenance") or _tag_value(tags, "provenance")
    valid_until = resolved_valid_until(n.get("valid_until"), tags)
    source_url = n.get("source_url")
    if not source_url:
        m = _SOURCE_LINE.search(n.get("body") or "")
        source_url = m.group(1) if m else None

    payload = {
        "id": n["id"],
        "title": n["title"],
        "category": n["category"],
        "body": n["body"],
        "tags": tags,
        "strength": n.get("strength"),
        "is_cluster": n.get("is_cluster", 0),
        "created_at": n.get("created_at"),
        "updated_at": n.get("updated_at"),
        "provenance": provenance,
        "source_url": source_url,
        "valid_until": valid_until,
        "sensitivity": n.get("sensitivity"),
        "project_ids": _string_list(n.get("project_ids")),
        "division": n.get("division") or None,
        "reader_grants": _string_list(n.get("reader_grants")),
        "publication_state": n.get("publication_state"),
        "categorization": cat,
    }
    if include_pending:
        payload["review_status"] = n.get("review_status") or "approved"
        payload["reviewed_at"] = n.get("reviewed_at")
        payload["approved_by"] = n.get("approved_by")
    rights = response_rights(n.get("rights"))
    if rights is not None:
        payload["rights"] = rights
    return payload
