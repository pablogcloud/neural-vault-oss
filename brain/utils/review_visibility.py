# brain/utils/review_visibility.py
"""Review-queue visibility helpers (kept separate from pinned brain/note_visibility.py)."""
from __future__ import annotations

import os
import sqlite3
from typing import Iterable, Optional

VALID_REVIEW_STATUSES = frozenset({"approved", "pending", "rejected"})


def approval_mode() -> str:
    """Return 'review' when human-in-the-loop approval is enabled, else 'auto'."""
    raw = (os.environ.get("VAULT_APPROVAL_MODE") or "auto").strip().lower()
    return "review" if raw in {"review", "manual", "approve", "strict"} else "auto"


def initial_review_status(
    *,
    explicit: Optional[str] = None,
    system_note: bool = False,
) -> str:
    """Compute review_status for a newly created note."""
    if explicit is not None:
        norm = str(explicit).strip().lower()
        if norm in VALID_REVIEW_STATUSES:
            return norm
    if system_note:
        return "approved"
    return "pending" if approval_mode() == "review" else "approved"


def is_pending_or_rejected(row) -> bool:
    """True when a note row is not approved for active recall."""
    if not isinstance(row, dict):
        return False
    status = row.get("review_status")
    if status is None:
        return False
    return str(status).strip().lower() in {"pending", "rejected"}


def unapproved_ids(ids: Iterable[str], read_query) -> set:
    """Ids that are pending or rejected in review_status.

    A database without the review_status column returns an empty set so older
    fixtures keep working without migration.
    """
    wanted = [item for item in ids if item]
    if not wanted:
        return set()
    placeholders = ",".join("?" for _ in wanted)
    try:
        rows = read_query(
            f"SELECT id FROM notes WHERE review_status IN ('pending', 'rejected') AND id IN ({placeholders})",
            tuple(wanted),
        )
    except sqlite3.OperationalError as exc:
        if "no such column" in str(exc).lower() and "review_status" in str(exc).lower():
            return set()
        raise
    allowed = set(wanted)
    found = set()
    for row in rows or []:
        if isinstance(row, dict) and row.get("id") in allowed:
            found.add(row["id"])
    return found
