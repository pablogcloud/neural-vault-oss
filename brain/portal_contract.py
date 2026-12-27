# brain/portal_contract.py
"""Portal publication identity and the revocation ledger.

portal_source_ref and portal_generation are set at ingest and are the
authority for retract and search. Reclassify, retag, and edit do not
write these columns. Tags may still carry source_ref: for older readers.
"""
from __future__ import annotations

import json
import sqlite3
from typing import Optional

from brain.note_visibility import bare_source_ref

PORTAL_REF_PREFIX = "pm-knowledge:"


class PortalRejected(Exception):
    """Ingest must write nothing. The HTTP body is the contract shape."""

    def __init__(self, error: str, current_generation: int):
        self.body = {
            "error": error,
            "current_generation": int(current_generation),
        }
        super().__init__(error)


def valid_source_ref(source_ref: str) -> str:
    ref = (source_ref or "").strip()
    if not ref.startswith(PORTAL_REF_PREFIX) or ref == PORTAL_REF_PREFIX:
        raise ValueError("source_ref must be pm-knowledge:<id>")
    return ref


def valid_generation(generation: int) -> int:
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
        raise ValueError("generation must be an integer >= 1")
    return generation


def ensure_portal_schema(conn: sqlite3.Connection) -> int:
    """Add identity columns, the ledger, and backfill generation 1 from tags.

    Returns the number of notes backfilled. Idempotent.
    """
    cols = {row[1] for row in conn.execute("PRAGMA table_info(notes)").fetchall()}
    if not cols:
        return 0
    if "portal_source_ref" not in cols:
        conn.execute("ALTER TABLE notes ADD COLUMN portal_source_ref TEXT")
    if "portal_generation" not in cols:
        conn.execute("ALTER TABLE notes ADD COLUMN portal_generation INTEGER")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_notes_portal_source ON notes(portal_source_ref)"
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS portal_revocations (
            portal_source_ref TEXT PRIMARY KEY,
            revoked_through_generation INTEGER NOT NULL,
            updated_at TEXT NOT NULL
        )"""
    )
    filled = backfill_portal_identity(conn)
    backfill_access_columns(conn)
    return filled


def backfill_portal_identity(conn: sqlite3.Connection) -> int:
    """Copy source_ref:pm-knowledge:<id> tags into the columns.

    Generation is 1 when the column is null. Does not change a column that
    already has a value.
    """
    rows = conn.execute(
        """SELECT id, tags FROM notes
            WHERE portal_source_ref IS NULL
              AND tags LIKE '%source_ref:pm-knowledge:%'"""
    ).fetchall()
    filled = 0
    for row in rows:
        tags = row["tags"] if isinstance(row, sqlite3.Row) else row[1]
        note_id = row["id"] if isinstance(row, sqlite3.Row) else row[0]
        ref = bare_source_ref(tags)
        if not ref or not ref.startswith(PORTAL_REF_PREFIX):
            continue
        changed = conn.execute(
            """UPDATE notes
                  SET portal_source_ref = ?,
                      portal_generation = COALESCE(portal_generation, 1)
                WHERE id = ?
                  AND portal_source_ref IS NULL""",
            (ref, note_id),
        ).rowcount
        filled += changed
    return filled


def _cell(row, key: str, index: int):
    if row is None:
        return None
    if isinstance(row, sqlite3.Row):
        return row[key]
    return row[index]


def reject_if_blocked(conn: sqlite3.Connection, source_ref: str, generation: int) -> None:
    """Raise PortalRejected when this generation must not be written.

    Caller holds the write transaction shared with retract.
    """
    blocked = conn.execute(
        """SELECT revoked_through_generation
             FROM portal_revocations
            WHERE portal_source_ref = ?""",
        (source_ref,),
    ).fetchone()
    ledger = _cell(blocked, "revoked_through_generation", 0)
    if ledger is not None and int(ledger) >= generation:
        raise PortalRejected("revoked", int(ledger))
    higher = conn.execute(
        """SELECT MAX(portal_generation) AS g
             FROM notes
            WHERE portal_source_ref = ?
              AND retracted_at IS NULL
              AND portal_generation > ?""",
        (source_ref, generation),
    ).fetchone()
    current = _cell(higher, "g", 0)
    if current is not None:
        raise PortalRejected("superseded", int(current))


def live_same_generation(
    conn: sqlite3.Connection, source_ref: str, generation: int
) -> Optional[str]:
    row = conn.execute(
        """SELECT id FROM notes
            WHERE portal_source_ref = ?
              AND portal_generation = ?
              AND retracted_at IS NULL
            LIMIT 1""",
        (source_ref, generation),
    ).fetchone()
    if row is None:
        return None
    return _cell(row, "id", 0)


def tombstone_note(conn: sqlite3.Connection, note_id: str, now: str, reason: str) -> None:
    """Hide one note. A second call keeps the original timestamp and reason."""
    conn.execute(
        """UPDATE notes
              SET retracted_at = COALESCE(retracted_at, ?),
                  retract_reason = COALESCE(retract_reason, ?)
            WHERE id = ?""",
        (now, reason, note_id),
    )
    try:
        conn.execute(
            "UPDATE notes SET publication_state = 'vetoed' WHERE id = ?",
            (note_id,),
        )
    except sqlite3.OperationalError as exc:
        if "no such column" not in str(exc).lower():
            raise
    conn.execute("DELETE FROM chunks WHERE note_id = ?", (note_id,))
    try:
        conn.execute("DELETE FROM vec_chunks_v2 WHERE note_id = ?", (note_id,))
    except sqlite3.OperationalError:
        pass


def tombstone_older(
    conn: sqlite3.Connection, source_ref: str, generation: int, now: str
) -> list:
    """Tombstone live notes of this source_ref whose generation is lower."""
    rows = conn.execute(
        """SELECT id FROM notes
            WHERE portal_source_ref = ?
              AND portal_generation < ?
              AND retracted_at IS NULL""",
        (source_ref, generation),
    ).fetchall()
    ids = [_cell(row, "id", 0) for row in rows]
    for note_id in ids:
        tombstone_note(conn, note_id, now, "supersede")
    return ids


def record_revocation(
    conn: sqlite3.Connection, source_ref: str, generation: int, now: str
) -> int:
    """Upsert the ledger. The stored generation is the max."""
    conn.execute(
        """INSERT INTO portal_revocations
             (portal_source_ref, revoked_through_generation, updated_at)
           VALUES (?, ?, ?)
           ON CONFLICT(portal_source_ref) DO UPDATE SET
             updated_at = CASE
               WHEN excluded.revoked_through_generation
                    > portal_revocations.revoked_through_generation
               THEN excluded.updated_at
               ELSE portal_revocations.updated_at
             END,
             revoked_through_generation = MAX(
               portal_revocations.revoked_through_generation,
               excluded.revoked_through_generation
             )""",
        (source_ref, generation, now),
    )
    row = conn.execute(
        """SELECT revoked_through_generation
             FROM portal_revocations
            WHERE portal_source_ref = ?""",
        (source_ref,),
    ).fetchone()
    return int(_cell(row, "revoked_through_generation", 0))


def tombstone_through(
    conn: sqlite3.Connection,
    source_ref: str,
    generation: int,
    now: str,
    reason: str,
) -> list:
    """Tombstone every note of this source_ref with portal_generation <= generation.

    Notes with a higher generation are left alone. Already-tombstoned rows
    stay in the returned list so a repeat call reports the same count.
    """
    rows = conn.execute(
        """SELECT id FROM notes
            WHERE portal_source_ref = ?
              AND portal_generation IS NOT NULL
              AND portal_generation <= ?""",
        (source_ref, generation),
    ).fetchall()
    ids = [_cell(row, "id", 0) for row in rows]
    for note_id in ids:
        tombstone_note(conn, note_id, now, reason)
    return ids


_SENSITIVITIES = ("unknown", "public", "internal", "restricted", "confidential")
_RIGHTS = ("staff_work", "licensed_citation", "supplier_internal", "unknown")
_ACCESS_COLUMNS = (
    ("sensitivity", "TEXT NOT NULL DEFAULT 'unknown'"),
    ("publication_state", "TEXT NOT NULL DEFAULT 'quarantine'"),
    ("project_ids", "TEXT NOT NULL DEFAULT '[]'"),
    ("division", "TEXT"),
    ("reader_grants", "TEXT NOT NULL DEFAULT '[]'"),
    ("rights", "TEXT CHECK (rights IN ('staff_work','licensed_citation','supplier_internal','unknown'))"),
    ("owner", "TEXT"),
    ("approved_by", "TEXT"),
    ("approval_digest", "TEXT"),
    ("superseded_by", "TEXT"),
)


def _note_columns(conn: sqlite3.Connection) -> set:
    return {row[1] for row in conn.execute("PRAGMA table_info(notes)").fetchall()}


def ensure_access_columns(conn: sqlite3.Connection) -> None:
    """Add the read-rule columns. Idempotent. CHECK lives on fresh databases."""
    cols = _note_columns(conn)
    if not cols:
        return
    for name, ddl in _ACCESS_COLUMNS:
        if name in cols:
            continue
        try:
            conn.execute(f"ALTER TABLE notes ADD COLUMN {name} {ddl}")
        except sqlite3.OperationalError:
            bare = ddl.split(" CHECK")[0]
            conn.execute(f"ALTER TABLE notes ADD COLUMN {name} {bare}")
        cols.add(name)
    profiles = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='agent_profiles'"
    ).fetchone()
    if profiles:
        pcols = {row[1] for row in conn.execute("PRAGMA table_info(agent_profiles)").fetchall()}
        if "service" not in pcols:
            conn.execute(
                "ALTER TABLE agent_profiles ADD COLUMN service INTEGER NOT NULL DEFAULT 0"
            )


def backfill_access_columns(conn: sqlite3.Connection) -> dict:
    """Publish portal notes, veto retracted ones, and leave every other note.

    A portal note copies sensitivity: and project: tags. A second run does
    not reopen a note that already left quarantine.
    """
    ensure_access_columns(conn)
    cols = _note_columns(conn)
    if "publication_state" not in cols:
        return {"published": 0, "vetoed": 0}
    published = 0
    rows = conn.execute(
        """SELECT id, tags FROM notes
            WHERE portal_source_ref IS NOT NULL
              AND retracted_at IS NULL
              AND publication_state = 'quarantine'"""
    ).fetchall()
    for row in rows:
        note_id = row["id"] if isinstance(row, sqlite3.Row) else row[0]
        tags = tag_list(row["tags"] if isinstance(row, sqlite3.Row) else row[1])
        sensitivity = "unknown"
        projects = []
        for tag in tags:
            if tag.startswith("sensitivity:"):
                value = tag.split(":", 1)[1].strip()
                if value in _SENSITIVITIES:
                    sensitivity = value
            elif tag.startswith("project:"):
                value = tag.split(":", 1)[1].strip()
                if value and value not in projects:
                    projects.append(value)
        conn.execute(
            """UPDATE notes
                  SET publication_state = 'published',
                      sensitivity = ?,
                      project_ids = ?
                WHERE id = ? AND publication_state = 'quarantine'""",
            (sensitivity, json.dumps(projects), note_id),
        )
        published += 1
    vetoed = conn.execute(
        """UPDATE notes
              SET publication_state = 'vetoed'
            WHERE retracted_at IS NOT NULL
              AND publication_state = 'quarantine'"""
    ).rowcount
    return {"published": published, "vetoed": int(vetoed or 0)}


def apply_portal_access(
    conn: sqlite3.Connection,
    note_id: str,
    *,
    sensitivity: str,
    project_ids: list,
    division: Optional[str],
    reader_grants: list,
    rights: str,
    owner: str,
    approved_by: str,
    approval_digest: str,
) -> None:
    """Mark an accepted portal ingest published, with the caller's labels."""
    if sensitivity not in _SENSITIVITIES:
        raise ValueError("invalid sensitivity")
    if rights not in _RIGHTS:
        raise ValueError("invalid rights")
    conn.execute(
        """UPDATE notes
              SET sensitivity = ?,
                  publication_state = 'published',
                  project_ids = ?,
                  division = ?,
                  reader_grants = ?,
                  rights = ?,
                  owner = ?,
                  approved_by = ?,
                  approval_digest = ?
            WHERE id = ?""",
        (
            sensitivity,
            json.dumps(list(project_ids)),
            division or None,
            json.dumps(list(reader_grants)),
            rights,
            owner,
            approved_by,
            approval_digest,
            note_id,
        ),
    )


def mark_portal_published(conn: sqlite3.Connection, note_id: str) -> None:
    """Legacy portal writes have no access object. They are still published."""
    try:
        conn.execute(
            "UPDATE notes SET publication_state = 'published' WHERE id = ?",
            (note_id,),
        )
    except sqlite3.OperationalError as exc:
        if "no such column" not in str(exc).lower():
            raise


def supersede_note(conn: sqlite3.Connection, note_id: str, source_ref: str) -> int:
    """Hide a native note behind a portal replacement. Same transaction as the insert."""
    cursor = conn.execute(
        """UPDATE notes
              SET publication_state = 'superseded',
                  superseded_by = ?
            WHERE id = ?""",
        (source_ref, note_id),
    )
    return int(cursor.rowcount or 0)


def tag_list(raw) -> list:
    if isinstance(raw, list):
        return raw
    try:
        parsed = json.loads(raw or "[]")
    except (json.JSONDecodeError, TypeError):
        return []
    return parsed if isinstance(parsed, list) else []
