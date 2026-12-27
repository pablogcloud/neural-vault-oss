"""Shared tag writers for curation and imports. The caller owns the transaction."""
from __future__ import annotations

import json
import sqlite3

from brain.valid_until_backfill import column_value_for_tags, expiry_from_tags


def insert_tagged_note(conn, *, note_id, title, body, category, tags, strength, now,
                       provenance, source_url=None, watched_paths="[]", last_confirmed_at=None):
    expiry = column_value_for_tags(tags)
    conn.execute(
        """INSERT INTO notes (id, title, category, body, tags, strength, created_at, updated_at,
                              provenance, source_url, valid_until, last_confirmed_at, watched_paths)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (note_id, title, category, body, json.dumps(tags), strength, now, now,
         provenance, source_url, expiry, last_confirmed_at, watched_paths),
    )


# Keep identities, grants and publication metadata out of caller-controlled keys.
_EDITABLE = frozenset({
    "title", "body", "category", "strength", "provenance", "source_url", "last_confirmed_at",
    "watched_paths", "refresh_required", "retracted_at", "retract_reason", "is_cluster",
})


def update_tagged_note(conn, note_id, tags, now, *, reinforce=False, active_only=False,
                       quarantine=False, **changes):
    """Edit tags and their expiry together, without extending a previous deadline."""
    if not changes.keys() <= _EDITABLE or (reinforce and "strength" in changes):
        raise ValueError("unsupported tagged-note update")
    row = conn.execute("SELECT valid_until FROM notes WHERE id = ?", (note_id,)).fetchone()
    if row is None:
        raise KeyError("note not found")
    expiry = expiry_from_tags(tags, row[0])
    assignments = ["tags = ?", "updated_at = ?"]
    values = [json.dumps(tags), now]
    if expiry is not None:
        assignments.append("valid_until = ?")
        values.append(expiry)
    for field, value in changes.items():
        assignments.append(f"{field} = ?")
        values.append(value)
    if reinforce:
        assignments.append("strength = MIN(10.0, COALESCE(strength, 4.0) + 0.5)")
    if quarantine:
        assignments.extend(("publication_state = 'quarantine'", "approved_by = NULL", "approval_digest = NULL"))
    where = "id = ?" + (" AND retracted_at IS NULL" if active_only else "")
    return conn.execute(
        "UPDATE notes SET " + ", ".join(assignments) + " WHERE " + where, (*values, note_id)
    ).rowcount


def supersede_jobs(conn: sqlite3.Connection, note_id: str, reason: str, now: str):
    """A legacy schema may predate the queue. Other database errors must roll back."""
    from brain.workers.categorization_worker import supersede_categorizations_for_note

    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='categorization_jobs'").fetchone():
        supersede_categorizations_for_note(conn, note_id=note_id, reason=reason, now=now)
