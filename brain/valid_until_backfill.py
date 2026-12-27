# brain/valid_until_backfill.py
"""VX backfill: fold every `valid_until:` tag into the SQL column, once.

Effective expiry per note (brief VX.1):
- valid column, no tags -> keep the column
- one or more tags -> earliest valid date among column and all tags
- any malformed tag, or a malformed non-blank column -> EXPIRED sentinel
- blank/whitespace column with no tags -> NULL
Tags are kept. Nothing is deleted. Re-running changes nothing.
"""
from __future__ import annotations

import json
from typing import Optional

from brain.note_visibility import EXPIRED_SENTINEL as SENTINEL
from brain.note_visibility import parse_tags, valid_date_text

__all__ = [
    "SENTINEL",
    "effective_valid_until",
    "plan_valid_until",
    "backfill_valid_until",
    "resolve_writer_expiry",
    "expiry_from_tags",
    "column_value_for_tags",
    "sync_note_expiry",
    "run_valid_until_migration",
]


def _tag_values(tags) -> tuple[list, bool]:
    """(valid dates, malformed?) from every valid_until: tag in `tags`.

    `tags` may be a list, JSON text, or a raw unparseable string. Raw text
    that mentions valid_until: but cannot be parsed counts as malformed.
    """
    values: list = []
    malformed = False
    if isinstance(tags, str) and tags.strip() and "valid_until:" in tags.lower():
        try:
            parsed = json.loads(tags)
            if not isinstance(parsed, list):
                malformed = True
        except (json.JSONDecodeError, TypeError):
            malformed = True
    for tag in parse_tags(tags):
        # Prefix is case-insensitive; the VALUE is validated raw:
        # no strip, trim, or case change.
        if tag[:len("valid_until:")].lower() != "valid_until:":
            continue
        value = tag[len("valid_until:"):]
        valid = valid_date_text(value)
        if valid is None:
            malformed = True
        else:
            values.append(valid)
    return values, malformed


def effective_valid_until(column, tags) -> tuple[Optional[str], str]:
    """(new column value, reason) for one note."""
    tag_values, tag_malformed = _tag_values(tags)
    column_valid = None
    column_malformed = False
    if column is not None and str(column).strip():
        column_valid = valid_date_text(str(column))
        column_malformed = column_valid is None
    if tag_malformed or column_malformed:
        return SENTINEL, "malformed->expired"
    values = ([column_valid] if column_valid else []) + tag_values
    if not values:
        return None, "blank->null"
    earliest = min(values)
    if tag_values and (column_valid is None or earliest < column_valid):
        return earliest, "earliest-tag"
    return earliest, "kept"


def plan_valid_until(conn) -> list[dict]:
    """Read-only plan: one row per note. Never writes.

    A scan failure raises: a partial or empty plan must never be treated
    as a completed migration (verification follow-up class 1).
    """
    rows = conn.execute("SELECT id, valid_until, tags FROM notes ORDER BY id").fetchall()
    plan = []
    for row in rows:
        note_id, column, tags = row[0], row[1], row[2]
        new_value, reason = effective_valid_until(column, tags)
        plan.append({
            "id": note_id,
            "old_column": column,
            "tags": tags,
            "new_value": new_value,
            "reason": reason,
        })
    return plan


def backfill_valid_until(conn) -> int:
    """Apply the plan. Returns the number of rows changed. Caller commits."""
    changed = 0
    for item in plan_valid_until(conn):
        old = item["old_column"]
        if old == item["new_value"]:
            continue
        # A stored valid date equal to the new value needs no write; a blank
        # stored string normalizing to NULL does.
        conn.execute(
            "UPDATE notes SET valid_until = ? WHERE id = ?",
            (item["new_value"], item["id"]),
        )
        changed += 1
    return changed


MIGRATION_NAME = "vx-valid-until-column"


def run_valid_until_migration(conn) -> int:
    """One-time, atomic backfill.

    Takes the write lock first (BEGIN IMMEDIATE, or a savepoint inside a
    caller's transaction), re-checks the schema_migrations marker under
    that lock, then scan + backfill + verification + marker insert all
    happen in the same transaction. Any exception means rollback, no
    marker, and the exception propagates so startup refuses. Two
    processes starting at once serialize on the lock; the second sees
    the marker and returns 0.
    """
    from datetime import datetime, timezone

    own_txn = not conn.in_transaction
    if own_txn:
        conn.execute("BEGIN IMMEDIATE")
    else:
        conn.execute("SAVEPOINT vx_valid_until_migration")
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations "
            "(name TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        done = conn.execute(
            "SELECT 1 FROM schema_migrations WHERE name = ?", (MIGRATION_NAME,)
        ).fetchone()
        if done:
            if own_txn:
                conn.commit()
            else:
                conn.execute("RELEASE vx_valid_until_migration")
            return 0
        # Plan from the RAW pre-migration inputs, apply, then verify the
        # stored column against that original plan (never a re-plan of
        # already-migrated rows, VX2.3).
        plan = plan_valid_until(conn)
        changed = backfill_valid_until(conn)
        stored = {
            row[0]: row[1]
            for row in conn.execute("SELECT id, valid_until FROM notes").fetchall()
        }
        for item in plan:
            if stored.get(item["id"]) != item["new_value"]:
                raise RuntimeError(
                    f"VX backfill verification failed for {item['id']}: "
                    f"stored {stored.get(item['id'])!r} != planned {item['new_value']!r}"
                )
        conn.execute(
            "INSERT INTO schema_migrations (name, applied_at) VALUES (?, ?)",
            (MIGRATION_NAME, datetime.now(timezone.utc).isoformat()),
        )
        if own_txn:
            conn.commit()
        else:
            conn.execute("RELEASE vx_valid_until_migration")
    except Exception:
        if own_txn:
            conn.rollback()
        else:
            conn.execute("ROLLBACK TO vx_valid_until_migration")
            conn.execute("RELEASE vx_valid_until_migration")
        raise
    return changed


def column_value_for_tags(tags, field_value=None) -> Optional[str]:
    """Column for writer call sites: earliest valid value, no expiry
    input -> None (NULL). Malformed input RAISES (VX2.2): the caller
    rolls back and stores nothing. Only the one-time legacy migration
    (effective_valid_until) maps malformed -> sentinel."""
    return resolve_writer_expiry(field_value, tags)


def sync_note_expiry(conn, note_id: str, tags, field_value=None) -> Optional[str]:
    """Write-layer sync for an existing note: set its column from the
    final tag set (against the existing column). Returns the new column,
    or None when the tag set carries no expiry input."""
    row = conn.execute(
        "SELECT valid_until FROM notes WHERE id = ?", (note_id,)
    ).fetchone()
    existing = None if row is None else row[0]
    # Malformed input raises (VX2.2/VX2b); the caller's transaction
    # rolls back and stores nothing.
    if field_value is not None:
        new_value = resolve_writer_expiry(field_value, tags)
        if new_value is None:
            new_value = expiry_from_tags(tags, existing)
        elif existing is not None and str(existing).strip():
            prior = valid_date_text(str(existing))
            if prior is None:
                raise ValueError(f"malformed existing valid_until: {existing!r}")
            new_value = min(new_value, prior)
    else:
        new_value = expiry_from_tags(tags, existing)
    if new_value is None:
        return None
    conn.execute(
        "UPDATE notes SET valid_until = ? WHERE id = ?", (new_value, note_id)
    )
    return new_value


def resolve_writer_expiry(field_value, tags) -> Optional[str]:
    """Writer rule (VX.4): earliest of field + tags; malformed -> ValueError."""
    values: list = []
    if field_value is not None and str(field_value).strip():
        valid = valid_date_text(str(field_value))
        if valid is None:
            raise ValueError(f"malformed valid_until: {field_value!r}")
        values.append(valid)
    tag_values, tag_malformed = _tag_values(list(tags) if isinstance(tags, (list, tuple)) else tags)
    if tag_malformed:
        raise ValueError("malformed valid_until tag")
    values.extend(tag_values)
    return min(values) if values else None


def expiry_from_tags(tags, existing_column=None) -> Optional[str]:
    """Earliest expiry from tags, combined with an existing valid column."""
    tag_values, tag_malformed = _tag_values(tags)
    if tag_malformed:
        raise ValueError("malformed valid_until tag")
    if not tag_values:
        return None
    values = list(tag_values)
    if existing_column is not None and str(existing_column).strip():
        valid = valid_date_text(str(existing_column))
        if valid is None:
            raise ValueError(f"malformed existing valid_until: {existing_column!r}")
        values.append(valid)
    return min(values)
