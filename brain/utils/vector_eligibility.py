# brain/utils/vector_eligibility.py
"""Shared note eligibility rules for primary vector indexing and coverage health.

A note is eligible for primary vector indexing (`vec_chunks_v2`) when it is:
- not a cluster summary (`COALESCE(is_cluster, 0) = 0`),
- not retracted (`retracted_at IS NULL`), and
- not rejected in review (`LOWER(TRIM(COALESCE(review_status, 'approved'))) != 'rejected'`).

Pending notes (`review_status = 'pending'`) remain eligible for embedding so
approval makes them immediately searchable while recall gating still hides
unapproved notes from active reads.

Older schemas that predate one or more of `is_cluster`, `retracted_at`, or
`review_status` are supported by dropping only the specifically missing
optional column predicate when SQLite raises `OperationalError: no such column`.
Unrelated SQL or database errors are always re-raised.
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
from typing import Any, Callable, Mapping, Sequence

_OPTIONAL_ELIGIBILITY_COLUMNS: tuple[str, ...] = (
    "is_cluster",
    "retracted_at",
    "review_status",
)

VECTOR_EMBEDDING_DIMENSIONS = 384
VECTOR_EMBEDDING_BLOB_BYTES = VECTOR_EMBEDDING_DIMENSIONS * 4


def valid_embedding_sql(column: str = "embedding") -> str:
    """Return a SQL predicate that is true only for a usable 384-float vector.

    Native sqlite-vec payloads are float32 blobs. Fallback tables use JSON
    text. JSON arrays are fully type-checked because fallback rows are not
    constrained by sqlite-vec; blob rows use only typeof/length so native
    indexes are not payload-scanned. The nested CASE guards keep malformed
    JSON away from JSON operators that would otherwise raise errors.
    """
    if not re.fullmatch(
        r"(?:[A-Za-z_][A-Za-z0-9_]*\.)?[A-Za-z_][A-Za-z0-9_]*", column
    ):
        raise ValueError(f"unsafe SQL column reference: {column!r}")
    return f"""CASE
  WHEN typeof({column}) = 'blob' THEN length({column}) = {VECTOR_EMBEDDING_BLOB_BYTES}
  WHEN typeof({column}) = 'text' THEN
    CASE WHEN json_valid({column}) THEN
      CASE WHEN json_type({column}) = 'array' THEN
        json_array_length({column}) = {VECTOR_EMBEDDING_DIMENSIONS}
        AND NOT EXISTS (
          SELECT 1 FROM json_each({column}) je
          WHERE je.type NOT IN ('integer', 'real')
        )
      ELSE 0 END
    ELSE 0 END
  ELSE 0
END"""


def compute_note_content_sha256(title: Any, body: Any) -> str:
    """Canonical SHA-256 digest of a note's title and body for stale-write checks."""
    return hashlib.sha256(f"{title or ''}\n{body or ''}".encode("utf-8")).hexdigest()


def eligibility_where_clause(
    alias: str = "n",
    *,
    columns: Sequence[str] = _OPTIONAL_ELIGIBILITY_COLUMNS,
) -> str:
    """Build the SQL WHERE fragment for notes eligible for vector embedding."""
    prefix = f"{alias}." if alias else ""
    active = set(columns)
    parts: list[str] = []
    if "is_cluster" in active:
        parts.append(f"COALESCE({prefix}is_cluster, 0) = 0")
    if "retracted_at" in active:
        parts.append(f"{prefix}retracted_at IS NULL")
    if "review_status" in active:
        parts.append(
            f"LOWER(TRIM(COALESCE({prefix}review_status, 'approved'))) != 'rejected'"
        )
    return " AND ".join(parts) if parts else "1 = 1"


def _missing_optional_column(
    exc: BaseException, active_columns: Sequence[str]
) -> str | None:
    """Return the optional eligibility column named by a SQLite OperationalError."""
    if not isinstance(exc, sqlite3.OperationalError):
        return None
    msg = str(exc).lower()
    if "no such column" not in msg:
        return None
    for col in active_columns:
        if re.search(rf"(?<![a-z0-9_]){re.escape(col)}(?![a-z0-9_])", msg):
            return col
    return None


def run_with_eligibility_columns(
    build_and_run: Callable[[tuple[str, ...]], Any],
) -> Any:
    """Run a query callback, degrading only for absent optional eligibility columns."""
    active = list(_OPTIONAL_ELIGIBILITY_COLUMNS)
    while True:
        try:
            return build_and_run(tuple(active))
        except sqlite3.OperationalError as exc:
            missing = _missing_optional_column(exc, active)
            if missing is None:
                raise
            active.remove(missing)


def is_cluster_flag(value: Any) -> bool:
    """Return True when a note's is_cluster value marks a cluster note."""
    if value is None or value is False:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    raw = str(value).strip().lower()
    return raw not in ("", "0", "false", "no")


def is_note_vector_eligible(note: Mapping[str, Any] | None) -> bool:
    """Return True iff *note* is live and eligible for `vec_chunks_v2` indexing."""
    if note is None:
        return False
    if is_cluster_flag(note.get("is_cluster")):
        return False
    if note.get("retracted_at") is not None:
        return False
    review_status = note.get("review_status")
    if review_status is not None and str(review_status).strip().lower() == "rejected":
        return False
    return True


def is_live_note_stale_or_ineligible(
    live: Mapping[str, Any] | None,
    expected_sha256: str,
) -> bool:
    """Return True if *live* was deleted, became ineligible, or changed content."""
    if not is_note_vector_eligible(live):
        return True
    assert live is not None
    live_sha = compute_note_content_sha256(live.get("title"), live.get("body"))
    return live_sha != expected_sha256
