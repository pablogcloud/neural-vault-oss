# brain/note_visibility.py
"""Tombstone helpers. A retracted note is absent from every read path."""
from __future__ import annotations

import json
import sqlite3
from typing import Iterable, Optional


SOURCE_REF_TAG_PREFIX = "source_ref:"


def is_retracted(row) -> bool:
    if not isinstance(row, dict):
        return False
    return bool(row.get("retracted_at"))


EXPIRED_SENTINEL = "1970-01-01"


import re

_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def valid_date_text(value) -> Optional[str]:
    """A valid expiry is ASCII, exactly YYYY-MM-DD, and a real calendar date.

    No stripping, no truncation, no offsets, no non-ASCII digits: anything
    else returns None (malformed, so expired at every reader).
    """
    if not isinstance(value, str) or not value.isascii() or not _DATE_RE.fullmatch(value):
        return None
    try:
        from datetime import date

        date(int(value[0:4]), int(value[5:7]), int(value[8:10]))
    except ValueError:
        return None
    return value


def resolved_valid_until(column, tags=None) -> Optional[str]:
    """VX: the SQL column is the only expiry source. Tags are ignored.

    NULL column -> None (no expiry). A strict date -> that date.
    Any other non-blank value -> the expired sentinel, so every reader
    (Python and the registered SQLite twin) fails closed.
    """
    if column is None:
        return None
    # Class 4: only NULL means no expiry. Any other non-date value,
    # including "" and whitespace, is malformed, so expired.
    return valid_date_text(str(column)) or EXPIRED_SENTINEL


def parse_tags(raw) -> list:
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


def source_ref_tag(source_ref: str) -> str:
    """Exact tags entry stored for a portal source_ref value."""
    return SOURCE_REF_TAG_PREFIX + source_ref.strip()


def tags_match_source_ref(raw, source_ref: str) -> bool:
    ref = (source_ref or "").strip()
    if not ref:
        return False
    return source_ref_tag(ref) in parse_tags(raw)


def bare_source_ref(raw) -> Optional[str]:
    """Bare portal ref stored as a source_ref: tag. Null when the note has none.

    The tag is `source_ref:pm-knowledge:<uuid>`. The returned value drops that
    prefix, so callers see `pm-knowledge:<uuid>`.
    """
    values = []
    for tag in parse_tags(raw):
        if not tag.startswith(SOURCE_REF_TAG_PREFIX):
            continue
        value = tag[len(SOURCE_REF_TAG_PREFIX):].strip()
        if value:
            values.append(value)
    for value in values:
        if value.startswith("pm-knowledge:"):
            return value
    return values[0] if values else None


def read_visible(sql: str, params: tuple = (), fallback_sql: Optional[str] = None):
    """Run sql. Retry without retracted_at when that column is not migrated."""
    from brain.database import read_query

    try:
        return read_query(sql, params)
    except sqlite3.OperationalError as exc:
        message = str(exc).lower()
        if (
            fallback_sql is not None
            and "no such column" in message
            and "retracted_at" in message
        ):
            return read_query(fallback_sql, params)
        raise


def retracted_ids(ids: Iterable[str], read_query) -> set:
    """Ids that are tombstoned. Rows without an id key are ignored.

    `read_query` is the caller's binding so a test patch on that module applies.
    A database without the column returns an empty set.
    """
    wanted = [item for item in ids if item]
    if not wanted:
        return set()
    placeholders = ",".join("?" for _ in wanted)
    try:
        rows = read_query(
            f"SELECT id FROM notes WHERE retracted_at IS NOT NULL AND id IN ({placeholders})",
            tuple(wanted),
        )
    except sqlite3.OperationalError as exc:
        if "no such column" in str(exc).lower() and "retracted_at" in str(exc).lower():
            return set()
        raise
    allowed = set(wanted)
    found = set()
    for row in rows or []:
        if isinstance(row, dict) and row.get("id") in allowed:
            found.add(row["id"])
    return found
