"""Build and verify an offline candidate for exact-title lint recovery.

The command never promotes a database.  It reads explicit source paths and,
for a pending recovery, creates a safety snapshot plus a separately mutated
candidate snapshot.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


SCHEMA_VERSION = 2
TABLES = ("notes", "chunks", "links", "links_archive", "vec_chunks_v2")
REQUIRED_COLUMNS = {
    "notes": {"id", "title"},
    "chunks": {"note_id"},
    "links": {"id", "source_id", "target_id", "relation"},
    "links_archive": {"id", "source_id", "target_id", "relation"},
    "vec_chunks_v2": {"note_id", "embedding"},
}
FAULT_POINTS = {"notes", "chunks", "vectors", "links"}
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
FileIdentity = tuple[int, int]


class RecoveryError(RuntimeError):
    """A stable, content-free recovery failure."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class SourceSnapshot:
    schemas: dict[str, list[tuple[str, str, int, int]]]
    candidate_pairs: list[tuple[str, str]]
    note_rows: dict[str, tuple[Any, ...]]
    chunk_rows: dict[str, list[tuple[Any, ...]]]
    vector_rows: dict[str, list[tuple[Any, ...]]]
    link_original: dict[int, tuple[Any, ...]]
    link_simulated: dict[int, tuple[Any, ...] | None]

    @property
    def candidate_ids(self) -> list[str]:
        return [candidate_id for candidate_id, _ in self.candidate_pairs]


def _quote_identifier(value: str) -> str:
    if not value or "\x00" in value:
        raise RecoveryError("E_SCHEMA")
    return '"' + value.replace('"', '""') + '"'


def _physical_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while block := handle.read(1024 * 1024):
                digest.update(block)
    except OSError:
        raise RecoveryError("E_SOURCE_IO") from None
    return digest.hexdigest()


def _typed_value(value: Any) -> bytes:
    if value is None:
        tag, payload = b"N", b""
    elif isinstance(value, str):
        tag, payload = b"T", value.encode("utf-8", "surrogatepass")
    elif isinstance(value, (bytes, bytearray, memoryview)):
        tag, payload = b"B", bytes(value)
    elif isinstance(value, bool):
        tag, payload = b"I", (b"1" if value else b"0")
    elif isinstance(value, int):
        tag, payload = b"I", str(value).encode("ascii")
    elif isinstance(value, float):
        tag, payload = b"F", struct.pack(">d", value)
    else:
        raise RecoveryError("E_UNSUPPORTED_VALUE")
    return tag + len(payload).to_bytes(8, "big") + payload


def _encoded_row(columns: Sequence[str], row: Sequence[Any]) -> bytes:
    if len(columns) != len(row):
        raise RecoveryError("E_SCHEMA")
    encoded = bytearray(b"R" + len(columns).to_bytes(4, "big"))
    for column, value in zip(columns, row):
        encoded.extend(_typed_value(column))
        encoded.extend(_typed_value(value))
    return bytes(encoded)


def _rows_digest(columns: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    encoded_rows = sorted(_encoded_row(columns, row) for row in rows)
    digest = hashlib.sha256()
    digest.update(b"M" + len(encoded_rows).to_bytes(8, "big"))
    for row in encoded_rows:
        digest.update(len(row).to_bytes(8, "big"))
        digest.update(row)
    return digest.hexdigest()


def _row_digest(columns: Sequence[str], row: Sequence[Any]) -> str:
    return _rows_digest(columns, [row])


def _path_exists(path: Path) -> bool:
    return os.path.lexists(os.fspath(path))


def _require_source_file(path: Path) -> None:
    try:
        mode = path.stat().st_mode
    except OSError:
        raise RecoveryError("E_SOURCE_PATH") from None
    if not stat.S_ISREG(mode):
        raise RecoveryError("E_SOURCE_PATH")


def _require_distinct_files(first: Path, second: Path) -> None:
    """Require two independently addressable source files.

    Resolved-path and inode checks cover direct aliases, symlinks, and hard
    links without requiring corroborating backups to have different bytes.
    """

    _require_source_file(first)
    _require_source_file(second)
    try:
        first_stat = first.stat()
        second_stat = second.stat()
        same_path = first.resolve(strict=True) == second.resolve(strict=True)
        same_inode = (first_stat.st_dev, first_stat.st_ino) == (
            second_stat.st_dev,
            second_stat.st_ino,
        )
    except OSError:
        raise RecoveryError("E_SOURCE_PATH") from None
    if same_path or same_inode:
        raise RecoveryError("E_BACKUP_IDENTITY")


def _database_uses_vec0(connection: sqlite3.Connection) -> bool:
    row = connection.execute(
        "SELECT sql FROM sqlite_master WHERE name = 'vec_chunks_v2'"
    ).fetchone()
    return bool(row and row[0] and "using vec0" in row[0].lower())


def _load_sqlite_vec(connection: sqlite3.Connection) -> None:
    if not _database_uses_vec0(connection):
        return
    try:
        connection.enable_load_extension(True)
        import sqlite_vec

        sqlite_vec.load(connection)
        connection.enable_load_extension(False)
    except Exception:
        try:
            connection.enable_load_extension(False)
        except Exception:
            pass
        raise RecoveryError("E_VEC_UNAVAILABLE") from None


def _connect_readonly(path: Path) -> sqlite3.Connection:
    _require_source_file(path)
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(
            path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30
        )
        connection.row_factory = sqlite3.Row
        _load_sqlite_vec(connection)
        return connection
    except RecoveryError:
        try:
            if connection is not None:
                connection.close()
        except Exception:
            pass
        raise
    except Exception:
        try:
            if connection is not None:
                connection.close()
        except Exception:
            pass
        raise RecoveryError("E_DB_OPEN") from None


def _connect_writable(path: Path) -> sqlite3.Connection:
    _require_source_file(path)
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(
            path.resolve().as_uri() + "?mode=rw", uri=True, timeout=30
        )
        connection.row_factory = sqlite3.Row
        _load_sqlite_vec(connection)
        connection.execute("PRAGMA busy_timeout=30000")
        return connection
    except RecoveryError:
        try:
            if connection is not None:
                connection.close()
        except Exception:
            pass
        raise
    except Exception:
        try:
            if connection is not None:
                connection.close()
        except Exception:
            pass
        raise RecoveryError("E_DB_OPEN") from None


def _require_check(connection: sqlite3.Connection, pragma: str, code: str) -> None:
    try:
        rows = connection.execute(f"PRAGMA {pragma}").fetchall()
    except sqlite3.Error:
        raise RecoveryError(code) from None
    if len(rows) != 1 or rows[0][0] != "ok":
        raise RecoveryError(code)


def _raw_table_schema(
    connection: sqlite3.Connection, table: str
) -> list[tuple[str, str, int, int]]:
    quoted = _quote_identifier(table)
    try:
        rows = connection.execute(f"PRAGMA table_info({quoted})").fetchall()
    except sqlite3.Error:
        raise RecoveryError("E_SCHEMA") from None
    schema = [(str(row[1]), str(row[2]).upper(), int(row[3]), int(row[5])) for row in rows]
    if not schema:
        raise RecoveryError("E_SCHEMA")
    return schema


def _table_schema(
    connection: sqlite3.Connection, table: str
) -> list[tuple[str, str, int, int]]:
    schema = _raw_table_schema(connection, table)
    names = {column[0] for column in schema}
    if not REQUIRED_COLUMNS[table].issubset(names):
        raise RecoveryError("E_SCHEMA")
    return schema


def _logical_schemas(
    connection: sqlite3.Connection,
) -> dict[str, list[tuple[str, str, int, int]]]:
    return {table: _table_schema(connection, table) for table in TABLES}


def _application_table_names(connection: sqlite3.Connection) -> list[str]:
    """Return logical application tables, excluding SQLite/module internals."""

    if sqlite3.sqlite_version_info < (3, 37, 0):
        raise RecoveryError("E_SQLITE_VERSION")
    try:
        rows = connection.execute("PRAGMA table_list").fetchall()
    except sqlite3.Error:
        raise RecoveryError("E_SCHEMA") from None
    if not rows:
        raise RecoveryError("E_SCHEMA")
    try:
        vec0_names = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND lower(sql) LIKE '%using vec0%'"
            ).fetchall()
        }
        fts5_names = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND lower(sql) LIKE '%using fts5%'"
            ).fetchall()
        }
    except sqlite3.Error:
        raise RecoveryError("E_SCHEMA") from None
    names: set[str] = set()
    for row in rows:
        schema_name, table_name, table_type = row[0], str(row[1]), row[2]
        if schema_name != "main" or table_type not in {"table", "virtual"}:
            continue
        if table_name.startswith("sqlite_"):
            continue
        if any(
            table_name in {f"{vec0_name}_chunks", f"{vec0_name}_rowids"}
            or re.fullmatch(
                re.escape(vec0_name) + r"_vector_chunks[0-9]+", table_name
            )
            for vec0_name in vec0_names
        ):
            continue
        if any(
            table_name
            in {
                f"{fts5_name}_data",
                f"{fts5_name}_idx",
                f"{fts5_name}_content",
                f"{fts5_name}_docsize",
                f"{fts5_name}_config",
            }
            for fts5_name in fts5_names
        ):
            continue
        names.add(table_name)
    return sorted(names)


def _database_behavior_state(connection: sqlite3.Connection) -> bytes:
    """Encode behavior-bearing schema and application version pragmas."""

    try:
        application_id = connection.execute("PRAGMA application_id").fetchone()[0]
        user_version = connection.execute("PRAGMA user_version").fetchone()[0]
        schema_rows = [
            tuple(row)
            for row in connection.execute(
                "SELECT type, name, tbl_name, sql FROM sqlite_master "
                "ORDER BY type, name, tbl_name"
            ).fetchall()
        ]
    except sqlite3.Error:
        raise RecoveryError("E_SCHEMA") from None
    return b"".join(
        (
            _typed_value(int(application_id)),
            _typed_value(int(user_version)),
            bytes.fromhex(
                _rows_digest(("type", "name", "tbl_name", "sql"), schema_rows)
            ),
        )
    )


def _database_behavior_digest(connection: sqlite3.Connection) -> str:
    digest = hashlib.sha256()
    digest.update(b"lint-recovery-behavior-v1")
    digest.update(_database_behavior_state(connection))
    return digest.hexdigest()


def _database_logical_digest(connection: sqlite3.Connection) -> str:
    """Hash application data plus behavior-bearing database schema state."""

    digest = hashlib.sha256()
    digest.update(b"lint-recovery-live-v2")
    digest.update(_database_behavior_state(connection))
    for table in _application_table_names(connection):
        schema = _raw_table_schema(connection, table)
        columns = _column_names(schema)
        digest.update(_typed_value(table))
        digest.update(_typed_value(json.dumps(schema, separators=(",", ":"))))
        digest.update(
            bytes.fromhex(
                _rows_digest(columns, _select_rows(connection, table, columns))
            )
        )
    return digest.hexdigest()


def _column_names(schema: Sequence[tuple[str, str, int, int]]) -> list[str]:
    return [column[0] for column in schema]


def _select_rows(
    connection: sqlite3.Connection,
    table: str,
    columns: Sequence[str],
    *,
    where: str = "",
    params: Sequence[Any] = (),
    order_by: str = "",
) -> list[tuple[Any, ...]]:
    column_sql = ", ".join(_quote_identifier(column) for column in columns)
    sql = f"SELECT {column_sql} FROM {_quote_identifier(table)}"
    if where:
        sql += " WHERE " + where
    if order_by:
        sql += " ORDER BY " + order_by
    try:
        return [tuple(row) for row in connection.execute(sql, tuple(params)).fetchall()]
    except sqlite3.Error:
        raise RecoveryError("E_READ") from None


def _candidate_pairs(
    connection: sqlite3.Connection,
    note_columns: Sequence[str],
) -> tuple[list[tuple[str, str]], dict[str, tuple[Any, ...]]]:
    rows = _select_rows(
        connection,
        "notes",
        note_columns,
        order_by=_quote_identifier("id"),
    )
    id_index = note_columns.index("id")
    title_index = note_columns.index("title")
    seen: dict[str, str] = {}
    pairs: list[tuple[str, str]] = []
    note_rows: dict[str, tuple[Any, ...]] = {}
    for row in rows:
        note_id = row[id_index]
        title = row[title_index]
        if not isinstance(note_id, str) or not isinstance(title, str):
            raise RecoveryError("E_SCHEMA")
        note_rows[note_id] = row
        duplicate_key = title.lower().strip()
        if not duplicate_key:
            continue
        survivor = seen.get(duplicate_key)
        if survivor is None:
            seen[duplicate_key] = note_id
        else:
            pairs.append((note_id, survivor))
    return pairs, note_rows


def _rows_grouped_by_note_id(
    connection: sqlite3.Connection,
    table: str,
    columns: Sequence[str],
    candidate_ids: Sequence[str],
) -> dict[str, list[tuple[Any, ...]]]:
    grouped = {note_id: [] for note_id in candidate_ids}
    if not candidate_ids:
        return grouped
    placeholders = ",".join("?" for _ in candidate_ids)
    rows = _select_rows(
        connection,
        table,
        columns,
        where=f'{_quote_identifier("note_id")} IN ({placeholders})',
        params=candidate_ids,
    )
    note_index = columns.index("note_id")
    for row in rows:
        note_id = row[note_index]
        if note_id in grouped:
            grouped[note_id].append(row)
    return grouped


def _simulate_old_link_merge(
    rows: Sequence[tuple[Any, ...]],
    columns: Sequence[str],
    candidate_pairs: Sequence[tuple[str, str]],
) -> dict[int, tuple[Any, ...]]:
    id_index = columns.index("id")
    source_index = columns.index("source_id")
    target_index = columns.index("target_id")
    relation_index = columns.index("relation")
    current: dict[int, list[Any]] = {}
    for row in rows:
        link_id = row[id_index]
        if not isinstance(link_id, int) or link_id in current:
            raise RecoveryError("E_SCHEMA")
        current[link_id] = list(row)

    for candidate_id, survivor_id in candidate_pairs:
        direct_ids = [
            link_id
            for link_id, row in current.items()
            if (row[source_index] == candidate_id and row[target_index] == survivor_id)
            or (row[source_index] == survivor_id and row[target_index] == candidate_id)
        ]
        for link_id in direct_ids:
            del current[link_id]

        survivor_outgoing = {
            (row[target_index], row[relation_index])
            for row in current.values()
            if row[source_index] == survivor_id
        }
        source_collision_ids = [
            link_id
            for link_id, row in current.items()
            if row[source_index] == candidate_id
            and (row[target_index], row[relation_index]) in survivor_outgoing
        ]
        for link_id in source_collision_ids:
            del current[link_id]
        for row in current.values():
            if row[source_index] == candidate_id:
                row[source_index] = survivor_id

        survivor_incoming = {
            (row[source_index], row[relation_index])
            for row in current.values()
            if row[target_index] == survivor_id
        }
        target_collision_ids = [
            link_id
            for link_id, row in current.items()
            if row[target_index] == candidate_id
            and (row[source_index], row[relation_index]) in survivor_incoming
        ]
        for link_id in target_collision_ids:
            del current[link_id]
        for row in current.values():
            if row[target_index] == candidate_id:
                row[target_index] = survivor_id

    return {link_id: tuple(row) for link_id, row in current.items()}


def _collect_source_snapshot(connection: sqlite3.Connection) -> SourceSnapshot:
    schemas = _logical_schemas(connection)
    note_columns = _column_names(schemas["notes"])
    chunk_columns = _column_names(schemas["chunks"])
    vector_columns = _column_names(schemas["vec_chunks_v2"])
    link_columns = _column_names(schemas["links"])
    pairs, all_note_rows = _candidate_pairs(connection, note_columns)
    candidate_ids = [candidate_id for candidate_id, _ in pairs]
    note_rows = {candidate_id: all_note_rows[candidate_id] for candidate_id in candidate_ids}
    chunk_rows = _rows_grouped_by_note_id(
        connection, "chunks", chunk_columns, candidate_ids
    )
    vector_rows = _rows_grouped_by_note_id(
        connection, "vec_chunks_v2", vector_columns, candidate_ids
    )
    if any(len(vector_rows[candidate_id]) != 1 for candidate_id in candidate_ids):
        raise RecoveryError("E_VECTOR_SOURCE_CARDINALITY")

    all_links = _select_rows(
        connection,
        "links",
        link_columns,
        order_by=_quote_identifier("id"),
    )
    id_index = link_columns.index("id")
    source_index = link_columns.index("source_id")
    target_index = link_columns.index("target_id")
    candidate_set = set(candidate_ids)
    original = {
        int(row[id_index]): row
        for row in all_links
        if row[source_index] in candidate_set or row[target_index] in candidate_set
    }
    simulated_all = _simulate_old_link_merge(all_links, link_columns, pairs)
    simulated = {link_id: simulated_all.get(link_id) for link_id in original}
    return SourceSnapshot(
        schemas=schemas,
        candidate_pairs=pairs,
        note_rows=note_rows,
        chunk_rows=chunk_rows,
        vector_rows=vector_rows,
        link_original=original,
        link_simulated=simulated,
    )


def _json_schemas(
    schemas: Mapping[str, Sequence[tuple[str, str, int, int]]]
) -> dict[str, list[list[Any]]]:
    return {table: [list(column) for column in schemas[table]] for table in TABLES}


def _candidate_manifest_entries(snapshot: SourceSnapshot) -> list[dict[str, Any]]:
    note_columns = _column_names(snapshot.schemas["notes"])
    chunk_columns = _column_names(snapshot.schemas["chunks"])
    vector_columns = _column_names(snapshot.schemas["vec_chunks_v2"])
    return [
        {
            "id": candidate_id,
            "survivor_id": survivor_id,
            "note_sha256": _row_digest(note_columns, snapshot.note_rows[candidate_id]),
            "chunks_sha256": _rows_digest(
                chunk_columns, snapshot.chunk_rows[candidate_id]
            ),
            "vector_sha256": _rows_digest(
                vector_columns, snapshot.vector_rows[candidate_id]
            ),
        }
        for candidate_id, survivor_id in snapshot.candidate_pairs
    ]


def _link_manifest_entries(snapshot: SourceSnapshot) -> list[dict[str, Any]]:
    link_columns = _column_names(snapshot.schemas["links"])
    entries: list[dict[str, Any]] = []
    for link_id in sorted(snapshot.link_original):
        simulated = snapshot.link_simulated[link_id]
        entries.append(
            {
                "id": link_id,
                "original_sha256": _row_digest(
                    link_columns, snapshot.link_original[link_id]
                ),
                "simulated_sha256": (
                    None if simulated is None else _row_digest(link_columns, simulated)
                ),
            }
        )
    return entries


def _require_backup_agreement(
    primary: SourceSnapshot, corroborating: SourceSnapshot
) -> None:
    if primary.schemas != corroborating.schemas:
        raise RecoveryError("E_SCHEMA_MISMATCH")
    if primary.candidate_pairs != corroborating.candidate_pairs:
        raise RecoveryError("E_BACKUP_DISAGREEMENT")
    if _candidate_manifest_entries(primary) != _candidate_manifest_entries(corroborating):
        raise RecoveryError("E_BACKUP_DISAGREEMENT")
    if _link_manifest_entries(primary) != _link_manifest_entries(corroborating):
        raise RecoveryError("E_BACKUP_DISAGREEMENT")


def _manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    ).encode("utf-8")


def _ensure_private_parent(path: Path) -> Path:
    parent = path.parent
    if not parent.exists():
        try:
            parent.mkdir(parents=True, mode=0o700)
            os.chmod(parent, 0o700)
        except OSError:
            raise RecoveryError("E_MANIFEST_PARENT") from None
    try:
        parent_mode = stat.S_IMODE(parent.stat().st_mode)
    except OSError:
        raise RecoveryError("E_MANIFEST_PARENT") from None
    if not parent.is_dir() or parent.is_symlink() or parent_mode & 0o077:
        raise RecoveryError("E_MANIFEST_PARENT_MODE")
    return parent


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(os.fspath(path), os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError:
        raise RecoveryError("E_FSYNC") from None


def _write_manifest_atomic(path: Path, data: bytes) -> None:
    if _path_exists(path):
        raise RecoveryError("E_PATH_EXISTS")
    parent = _ensure_private_parent(path)
    descriptor = -1
    temporary: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(prefix=".lint-recovery-", dir=parent)
        temporary = Path(temporary_name)
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            raise RecoveryError("E_PATH_EXISTS") from None
        os.chmod(path, 0o600)
        _fsync_directory(parent)
    except RecoveryError:
        raise
    except OSError:
        raise RecoveryError("E_MANIFEST_WRITE") from None
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if temporary is not None:
            try:
                temporary.unlink()
                _fsync_directory(parent)
            except (OSError, RecoveryError):
                pass


def _validate_expected_count(expected_count: int) -> None:
    if isinstance(expected_count, bool) or not isinstance(expected_count, int) or expected_count < 0:
        raise RecoveryError("E_EXPECTED_COUNT")


def _manifest_for_sources(
    live_db: Path,
    backup_db: Path,
    corroborating_backup: Path,
    expected_count: int,
) -> dict[str, Any]:
    _validate_expected_count(expected_count)
    _require_distinct_files(backup_db, corroborating_backup)
    backup_hash_before = _physical_sha256(backup_db)
    corroborating_hash_before = _physical_sha256(corroborating_backup)
    if backup_hash_before == corroborating_hash_before:
        raise RecoveryError("E_BACKUP_IDENTITY")
    live = _connect_readonly(live_db)
    backup = _connect_readonly(backup_db)
    corroborating = _connect_readonly(corroborating_backup)
    try:
        live.execute("BEGIN")
        _require_check(live, "quick_check", "E_LIVE_QUICK_CHECK")
        _require_check(backup, "quick_check", "E_BACKUP_QUICK_CHECK")
        _require_check(
            corroborating, "quick_check", "E_CORROBORATING_QUICK_CHECK"
        )
        primary_snapshot = _collect_source_snapshot(backup)
        corroborating_snapshot = _collect_source_snapshot(corroborating)
        live_schemas = _logical_schemas(live)
        if live_schemas != primary_snapshot.schemas:
            raise RecoveryError("E_SCHEMA_MISMATCH")
        _require_backup_agreement(primary_snapshot, corroborating_snapshot)

        if len(primary_snapshot.candidate_pairs) != expected_count:
            raise RecoveryError("E_EXPECTED_COUNT")
        note_columns = _column_names(live_schemas["notes"])
        live_note_rows = _select_rows(live, "notes", note_columns)
        live_id_index = note_columns.index("id")
        live_ids = {row[live_id_index] for row in live_note_rows}
        candidate_ids = set(primary_snapshot.candidate_ids)
        missing_candidates = candidate_ids - live_ids
        if missing_candidates != candidate_ids:
            raise RecoveryError("E_REMOVAL_SET")
        if any(
            survivor_id not in live_ids
            for _, survivor_id in primary_snapshot.candidate_pairs
        ):
            raise RecoveryError("E_SURVIVOR_MISSING")
        live_logical_sha256 = _database_logical_digest(live)
    finally:
        corroborating.close()
        backup.close()
        live.close()

    if _physical_sha256(backup_db) != backup_hash_before:
        raise RecoveryError("E_SOURCE_CHANGED")
    if _physical_sha256(corroborating_backup) != corroborating_hash_before:
        raise RecoveryError("E_SOURCE_CHANGED")

    candidate_entries = _candidate_manifest_entries(primary_snapshot)
    link_entries = _link_manifest_entries(primary_snapshot)
    return {
        "schema_version": SCHEMA_VERSION,
        "expected_count": expected_count,
        "candidate_count": len(candidate_entries),
        "affected_link_count": len(link_entries),
        "source_database_sha256": {
            "backup": backup_hash_before,
            "corroborating_backup": corroborating_hash_before,
        },
        "live_database_logical_sha256": live_logical_sha256,
        "logical_schemas": _json_schemas(primary_snapshot.schemas),
        "candidates": candidate_entries,
        "affected_links": link_entries,
    }


def plan_recovery(
    *,
    live_db: Path | str,
    backup_db: Path | str,
    corroborating_backup: Path | str,
    expected_count: int,
    manifest_out: Path | str,
) -> dict[str, Any]:
    """Create a source-bound recovery manifest without writing a database."""

    live_path = Path(live_db)
    backup_path = Path(backup_db)
    corroborating_path = Path(corroborating_backup)
    manifest_path = Path(manifest_out)
    if _path_exists(manifest_path):
        raise RecoveryError("E_PATH_EXISTS")
    try:
        manifest = _manifest_for_sources(
            live_path,
            backup_path,
            corroborating_path,
            expected_count,
        )
        data = _manifest_bytes(manifest)
        _write_manifest_atomic(manifest_path, data)
        return {
            "status": "planned",
            "expected_count": expected_count,
            "candidate_count": manifest["candidate_count"],
            "affected_link_count": manifest["affected_link_count"],
            "manifest_sha256": hashlib.sha256(data).hexdigest(),
        }
    except RecoveryError:
        raise
    except Exception:
        raise RecoveryError("E_INTERNAL") from None


def _valid_digest(value: Any) -> bool:
    return isinstance(value, str) and bool(_DIGEST_RE.fullmatch(value))


def _load_manifest(path: Path, expected_count: int) -> tuple[dict[str, Any], str]:
    _validate_expected_count(expected_count)
    try:
        raw = path.read_bytes()
        manifest = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise RecoveryError("E_MANIFEST") from None
    if not isinstance(manifest, dict):
        raise RecoveryError("E_MANIFEST")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise RecoveryError("E_MANIFEST_VERSION")
    if manifest.get("expected_count") != expected_count:
        raise RecoveryError("E_EXPECTED_COUNT")
    candidates = manifest.get("candidates")
    links = manifest.get("affected_links")
    source_hashes = manifest.get("source_database_sha256")
    if (
        not isinstance(candidates, list)
        or not isinstance(links, list)
        or not isinstance(source_hashes, dict)
        or not _valid_digest(manifest.get("live_database_logical_sha256"))
        or manifest.get("candidate_count") != len(candidates)
        or manifest.get("affected_link_count") != len(links)
        or len(candidates) != expected_count
    ):
        raise RecoveryError("E_MANIFEST")
    candidate_ids: set[str] = set()
    for entry in candidates:
        if not isinstance(entry, dict):
            raise RecoveryError("E_MANIFEST")
        candidate_id = entry.get("id")
        if (
            not isinstance(candidate_id, str)
            or not isinstance(entry.get("survivor_id"), str)
            or candidate_id in candidate_ids
            or not _valid_digest(entry.get("note_sha256"))
            or not _valid_digest(entry.get("chunks_sha256"))
            or not _valid_digest(entry.get("vector_sha256"))
        ):
            raise RecoveryError("E_MANIFEST")
        candidate_ids.add(candidate_id)
    link_ids: set[int] = set()
    for entry in links:
        if not isinstance(entry, dict):
            raise RecoveryError("E_MANIFEST")
        link_id = entry.get("id")
        simulated = entry.get("simulated_sha256")
        if (
            isinstance(link_id, bool)
            or not isinstance(link_id, int)
            or link_id in link_ids
            or not _valid_digest(entry.get("original_sha256"))
            or (simulated is not None and not _valid_digest(simulated))
        ):
            raise RecoveryError("E_MANIFEST")
        link_ids.add(link_id)
    for source_name in ("backup", "corroborating_backup"):
        if not _valid_digest(source_hashes.get(source_name)):
            raise RecoveryError("E_MANIFEST")
    return manifest, hashlib.sha256(raw).hexdigest()


def _revalidate_manifest_sources(
    manifest_path: Path,
    backup_db: Path,
    corroborating_backup: Path,
    expected_count: int,
) -> tuple[dict[str, Any], str, SourceSnapshot]:
    manifest, manifest_sha256 = _load_manifest(manifest_path, expected_count)
    _require_distinct_files(backup_db, corroborating_backup)
    source_hashes = manifest["source_database_sha256"]
    backup_hash_before = _physical_sha256(backup_db)
    corroborating_hash_before = _physical_sha256(corroborating_backup)
    if backup_hash_before == corroborating_hash_before:
        raise RecoveryError("E_BACKUP_IDENTITY")
    if (
        backup_hash_before != source_hashes["backup"]
        or corroborating_hash_before != source_hashes["corroborating_backup"]
    ):
        raise RecoveryError("E_SOURCE_CHANGED")

    backup = _connect_readonly(backup_db)
    corroborating = _connect_readonly(corroborating_backup)
    try:
        _require_check(backup, "quick_check", "E_BACKUP_QUICK_CHECK")
        _require_check(
            corroborating, "quick_check", "E_CORROBORATING_QUICK_CHECK"
        )
        primary_snapshot = _collect_source_snapshot(backup)
        corroborating_snapshot = _collect_source_snapshot(corroborating)
        _require_backup_agreement(primary_snapshot, corroborating_snapshot)
    finally:
        corroborating.close()
        backup.close()

    if (
        _physical_sha256(backup_db) != backup_hash_before
        or _physical_sha256(corroborating_backup) != corroborating_hash_before
    ):
        raise RecoveryError("E_SOURCE_CHANGED")
    if (
        manifest.get("logical_schemas") != _json_schemas(primary_snapshot.schemas)
        or manifest.get("candidates") != _candidate_manifest_entries(primary_snapshot)
        or manifest.get("affected_links") != _link_manifest_entries(primary_snapshot)
    ):
        raise RecoveryError("E_MANIFEST_SOURCE_MISMATCH")
    return manifest, manifest_sha256, primary_snapshot


def _rows_by_ids(
    connection: sqlite3.Connection,
    table: str,
    columns: Sequence[str],
    id_column: str,
    ids: Sequence[Any],
) -> dict[Any, tuple[Any, ...]]:
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    rows = _select_rows(
        connection,
        table,
        columns,
        where=f'{_quote_identifier(id_column)} IN ({placeholders})',
        params=ids,
    )
    id_index = columns.index(id_column)
    result: dict[Any, tuple[Any, ...]] = {}
    for row in rows:
        row_id = row[id_index]
        if row_id in result:
            raise RecoveryError("E_ID_CONFLICT")
        result[row_id] = row
    return result


def _require_exact_or_empty(
    current_rows: Sequence[tuple[Any, ...]],
    backup_rows: Sequence[tuple[Any, ...]],
    columns: Sequence[str],
    code: str,
) -> None:
    if current_rows and _rows_digest(columns, current_rows) != _rows_digest(columns, backup_rows):
        raise RecoveryError(code)


def _preflight_state(
    connection: sqlite3.Connection,
    snapshot: SourceSnapshot,
) -> str:
    current_schemas = _logical_schemas(connection)
    if current_schemas != snapshot.schemas:
        raise RecoveryError("E_SCHEMA_MISMATCH")
    note_columns = _column_names(snapshot.schemas["notes"])
    chunk_columns = _column_names(snapshot.schemas["chunks"])
    vector_columns = _column_names(snapshot.schemas["vec_chunks_v2"])
    link_columns = _column_names(snapshot.schemas["links"])
    candidate_ids = snapshot.candidate_ids
    current_notes = _rows_by_ids(
        connection, "notes", note_columns, "id", candidate_ids
    )
    if not current_notes:
        state = "pending"
    elif len(current_notes) == len(candidate_ids) and all(
        _row_digest(note_columns, current_notes[candidate_id])
        == _row_digest(note_columns, snapshot.note_rows[candidate_id])
        for candidate_id in candidate_ids
    ):
        state = "already"
    else:
        raise RecoveryError("E_ID_CONFLICT")

    current_chunks = _rows_grouped_by_note_id(
        connection, "chunks", chunk_columns, candidate_ids
    )
    current_vectors = _rows_grouped_by_note_id(
        connection, "vec_chunks_v2", vector_columns, candidate_ids
    )
    for candidate_id in candidate_ids:
        if state == "already":
            if _rows_digest(chunk_columns, current_chunks[candidate_id]) != _rows_digest(
                chunk_columns, snapshot.chunk_rows[candidate_id]
            ):
                raise RecoveryError("E_CHUNK_DIVERGENCE")
            if _rows_digest(vector_columns, current_vectors[candidate_id]) != _rows_digest(
                vector_columns, snapshot.vector_rows[candidate_id]
            ):
                raise RecoveryError("E_VECTOR_DIVERGENCE")
        else:
            _require_exact_or_empty(
                current_chunks[candidate_id],
                snapshot.chunk_rows[candidate_id],
                chunk_columns,
                "E_CHUNK_DIVERGENCE",
            )
            _require_exact_or_empty(
                current_vectors[candidate_id],
                snapshot.vector_rows[candidate_id],
                vector_columns,
                "E_VECTOR_DIVERGENCE",
            )

    affected_ids = sorted(snapshot.link_original)
    current_links = _rows_by_ids(
        connection, "links", link_columns, "id", affected_ids
    )
    for link_id in affected_ids:
        current = current_links.get(link_id)
        expected = (
            snapshot.link_original[link_id]
            if state == "already"
            else snapshot.link_simulated[link_id]
        )
        if (current is None) != (expected is None) or (
            current is not None
            and expected is not None
            and _row_digest(link_columns, current)
            != _row_digest(link_columns, expected)
        ):
            raise RecoveryError("E_LINK_DRIFT")

    if state == "pending" and candidate_ids:
        placeholders = ",".join("?" for _ in candidate_ids)
        endpoint_rows = _select_rows(
            connection,
            "links",
            link_columns,
            where=(
                f'{_quote_identifier("source_id")} IN ({placeholders}) OR '
                f'{_quote_identifier("target_id")} IN ({placeholders})'
            ),
            params=[*candidate_ids, *candidate_ids],
        )
        if endpoint_rows:
            raise RecoveryError("E_LINK_DRIFT")

    if state == "pending":
        id_index = link_columns.index("id")
        source_index = link_columns.index("source_id")
        target_index = link_columns.index("target_id")
        relation_index = link_columns.index("relation")
        affected_set = set(affected_ids)
        for original in snapshot.link_original.values():
            tuple_rows = _select_rows(
                connection,
                "links",
                link_columns,
                where=(
                    f'{_quote_identifier("source_id")} = ? AND '
                    f'{_quote_identifier("target_id")} = ? AND '
                    f'{_quote_identifier("relation")} = ?'
                ),
                params=(
                    original[source_index],
                    original[target_index],
                    original[relation_index],
                ),
            )
            if any(row[id_index] not in affected_set for row in tuple_rows):
                raise RecoveryError("E_TUPLE_COLLISION")
    return state


def _require_output_paths(candidate_db: Path, safety_backup: Path) -> None:
    if candidate_db.resolve(strict=False) == safety_backup.resolve(strict=False):
        raise RecoveryError("E_OUTPUT_PATH")
    if _path_exists(candidate_db) or _path_exists(safety_backup):
        raise RecoveryError("E_PATH_EXISTS")
    if not candidate_db.parent.is_dir() or not safety_backup.parent.is_dir():
        raise RecoveryError("E_OUTPUT_PARENT")
    for parent in {candidate_db.parent, safety_backup.parent}:
        try:
            mode = stat.S_IMODE(parent.stat().st_mode)
        except OSError:
            raise RecoveryError("E_OUTPUT_PARENT") from None
        if parent.is_symlink() or mode & 0o077:
            raise RecoveryError("E_OUTPUT_PARENT_MODE")


def _acquire_output_locks(paths: Sequence[Path]) -> list[int]:
    """Serialize cooperating builds that target the same output names."""

    descriptors: list[int] = []
    try:
        for path in sorted(paths, key=lambda item: os.fspath(item.resolve(strict=False))):
            lock_path = path.with_name(f".{path.name}.lint-recovery.lock")
            flags = os.O_RDWR | os.O_CREAT
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            descriptor = -1
            try:
                descriptor = os.open(os.fspath(lock_path), flags, 0o600)
                os.fchmod(descriptor, 0o600)
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (BlockingIOError, OSError):
                if descriptor >= 0:
                    try:
                        os.close(descriptor)
                    except OSError:
                        pass
                raise RecoveryError("E_OUTPUT_LOCKED") from None
            descriptors.append(descriptor)
        return descriptors
    except BaseException:
        for descriptor in reversed(descriptors):
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
                os.close(descriptor)
            except OSError:
                pass
        raise


def _release_output_locks(descriptors: Sequence[int]) -> None:
    for descriptor in reversed(descriptors):
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)
        except OSError:
            pass


def _fsync_file(path: Path) -> None:
    try:
        descriptor = os.open(os.fspath(path), os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError:
        raise RecoveryError("E_FSYNC") from None


def _matches_identity(path: Path, identity: FileIdentity) -> bool:
    try:
        path_stat = path.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        raise RecoveryError("E_QUARANTINE") from None
    return stat.S_ISREG(path_stat.st_mode) and (
        path_stat.st_dev,
        path_stat.st_ino,
    ) == identity


def _unlink_owned_output(path: Path, identity: FileIdentity) -> None:
    if not _path_exists(path):
        return
    if not _matches_identity(path, identity):
        raise RecoveryError("E_QUARANTINE")
    try:
        path.unlink()
        _fsync_directory(path.parent)
    except (OSError, RecoveryError):
        raise RecoveryError("E_QUARANTINE") from None


def _quarantine_owned_output(
    path: Path,
    identity: FileIdentity,
    manifest_sha256: str,
) -> None:
    """Remove one owned output from its normal path, preserving it if possible."""

    if not _path_exists(path):
        return
    if not _matches_identity(path, identity):
        raise RecoveryError("E_QUARANTINE")
    suffix = manifest_sha256[:12] if _valid_digest(manifest_sha256) else "unknown"
    target: Path | None = None
    try:
        for attempt in range(100):
            extra = "" if attempt == 0 else f"-{attempt}"
            candidate = path.with_name(path.name + f".invalid-{suffix}{extra}")
            try:
                os.link(path, candidate, follow_symlinks=False)
            except FileExistsError:
                continue
            target = candidate
            break
        if target is None:
            raise RecoveryError("E_QUARANTINE")
        path.unlink()
        os.chmod(target, 0o600)
        _fsync_file(target)
        _fsync_directory(target.parent)
        return
    except BaseException:
        # If evidence preservation fails or is interrupted, deleting only the
        # inode claimed by this invocation is safer than leaving a normal-path
        # candidate/baseline that an operator could mistake for success.
        try:
            _unlink_owned_output(path, identity)
        except RecoveryError:
            raise RecoveryError("E_QUARANTINE") from None
        if target is not None and _path_exists(target):
            try:
                os.chmod(target, 0o600)
                _fsync_file(target)
                _fsync_directory(target.parent)
            except (OSError, RecoveryError):
                raise RecoveryError("E_QUARANTINE") from None


def _quarantine_owned_outputs(
    owned_outputs: Mapping[Path, FileIdentity], manifest_sha256: str
) -> None:
    failed = False
    for path, identity in reversed(list(owned_outputs.items())):
        try:
            _quarantine_owned_output(path, identity, manifest_sha256)
        except RecoveryError:
            failed = True
    if failed:
        raise RecoveryError("E_QUARANTINE")


def _online_backup_connection(
    source: sqlite3.Connection,
    destination_path: Path,
    owned_outputs: dict[Path, FileIdentity],
) -> None:
    descriptor = -1
    try:
        descriptor = os.open(
            os.fspath(destination_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
        )
        descriptor_stat = os.fstat(descriptor)
        owned_outputs[destination_path] = (
            descriptor_stat.st_dev,
            descriptor_stat.st_ino,
        )
        os.close(descriptor)
        descriptor = -1
    except FileExistsError:
        raise RecoveryError("E_PATH_EXISTS") from None
    except OSError:
        raise RecoveryError("E_BACKUP_CREATE") from None
    except BaseException:
        if descriptor >= 0:
            try:
                descriptor_stat = os.fstat(descriptor)
                owned_outputs[destination_path] = (
                    descriptor_stat.st_dev,
                    descriptor_stat.st_ino,
                )
            except OSError:
                pass
        raise
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    try:
        destination = sqlite3.connect(os.fspath(destination_path), timeout=30)
        try:
            source.backup(destination)
            destination.execute("PRAGMA journal_mode=DELETE").fetchone()
            destination.commit()
        finally:
            destination.close()
    except sqlite3.Error:
        raise RecoveryError("E_BACKUP_CREATE") from None
    try:
        os.chmod(destination_path, 0o600)
    except OSError:
        raise RecoveryError("E_BACKUP_MODE") from None
    _fsync_file(destination_path)
    _fsync_directory(destination_path.parent)


def _online_backup(
    source_path: Path,
    destination_path: Path,
    owned_outputs: dict[Path, FileIdentity],
) -> None:
    source = _connect_readonly(source_path)
    try:
        source.execute("BEGIN")
        _online_backup_connection(source, destination_path, owned_outputs)
    finally:
        source.close()


def _insert_rows(
    connection: sqlite3.Connection,
    table: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> int:
    if not rows:
        return 0
    columns_sql = ", ".join(_quote_identifier(column) for column in columns)
    placeholders = ",".join("?" for _ in columns)
    sql = f"INSERT INTO {_quote_identifier(table)} ({columns_sql}) VALUES ({placeholders})"
    try:
        connection.executemany(sql, [tuple(row) for row in rows])
    except sqlite3.Error:
        raise RecoveryError("E_RECONCILE_WRITE") from None
    return len(rows)


def _raise_fault(point: str, fault_after: str | None) -> None:
    if fault_after == point:
        raise RecoveryError("E_FAULT_INJECTED")


def _reconcile_candidate(
    candidate_db: Path | str,
    snapshot: SourceSnapshot,
    manifest: Mapping[str, Any],
    *,
    fault_after: str | None = None,
) -> int:
    """Reconcile one already-created candidate inside one transaction.

    ``fault_after`` is solely for rollback testing and accepts one of the four
    domain names in ``FAULT_POINTS``.
    """

    if fault_after is not None and fault_after not in FAULT_POINTS:
        raise RecoveryError("E_FAULT_POINT")
    if (
        manifest.get("candidates") != _candidate_manifest_entries(snapshot)
        or manifest.get("affected_links") != _link_manifest_entries(snapshot)
    ):
        raise RecoveryError("E_MANIFEST_SOURCE_MISMATCH")

    connection = _connect_writable(Path(candidate_db))
    writes = 0
    try:
        connection.execute("BEGIN IMMEDIATE")
        try:
            if _preflight_state(connection, snapshot) == "already":
                connection.rollback()
                return 0
        except BaseException:
            connection.rollback()
            raise
        note_columns = _column_names(snapshot.schemas["notes"])
        chunk_columns = _column_names(snapshot.schemas["chunks"])
        vector_columns = _column_names(snapshot.schemas["vec_chunks_v2"])
        link_columns = _column_names(snapshot.schemas["links"])
        candidate_ids = snapshot.candidate_ids
        try:
            writes += _insert_rows(
                connection,
                "notes",
                note_columns,
                [snapshot.note_rows[candidate_id] for candidate_id in candidate_ids],
            )
            _raise_fault("notes", fault_after)

            current_chunks = _rows_grouped_by_note_id(
                connection, "chunks", chunk_columns, candidate_ids
            )
            for candidate_id in candidate_ids:
                if not current_chunks[candidate_id]:
                    writes += _insert_rows(
                        connection,
                        "chunks",
                        chunk_columns,
                        snapshot.chunk_rows[candidate_id],
                    )
            _raise_fault("chunks", fault_after)

            current_vectors = _rows_grouped_by_note_id(
                connection, "vec_chunks_v2", vector_columns, candidate_ids
            )
            for candidate_id in candidate_ids:
                if not current_vectors[candidate_id]:
                    writes += _insert_rows(
                        connection,
                        "vec_chunks_v2",
                        vector_columns,
                        snapshot.vector_rows[candidate_id],
                    )
            _raise_fault("vectors", fault_after)

            affected_ids = sorted(snapshot.link_original)
            if affected_ids:
                placeholders = ",".join("?" for _ in affected_ids)
                deleted = connection.execute(
                    f'DELETE FROM {_quote_identifier("links")} '
                    f'WHERE {_quote_identifier("id")} IN ({placeholders})',
                    affected_ids,
                ).rowcount
                writes += max(deleted, 0)
                writes += _insert_rows(
                    connection,
                    "links",
                    link_columns,
                    [snapshot.link_original[link_id] for link_id in affected_ids],
                )
            _raise_fault("links", fault_after)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
    finally:
        connection.close()
    return writes


def _table_digest_excluding(
    connection: sqlite3.Connection,
    table: str,
    columns: Sequence[str],
    id_column: str | None = None,
    excluded_ids: Sequence[Any] = (),
) -> str:
    where = ""
    params: Sequence[Any] = ()
    if id_column and excluded_ids:
        placeholders = ",".join("?" for _ in excluded_ids)
        where = f'{_quote_identifier(id_column)} NOT IN ({placeholders})'
        params = excluded_ids
    return _rows_digest(
        columns,
        _select_rows(connection, table, columns, where=where, params=params),
    )


def _require_other_tables_unchanged(
    database: sqlite3.Connection, baseline: sqlite3.Connection
) -> None:
    database_tables = set(_application_table_names(database)) - set(TABLES)
    baseline_tables = set(_application_table_names(baseline)) - set(TABLES)
    if database_tables != baseline_tables:
        raise RecoveryError("E_VERIFY_UNRELATED_DRIFT")
    for table in sorted(database_tables):
        database_schema = _raw_table_schema(database, table)
        baseline_schema = _raw_table_schema(baseline, table)
        if database_schema != baseline_schema:
            raise RecoveryError("E_VERIFY_UNRELATED_DRIFT")
        columns = _column_names(database_schema)
        if _rows_digest(
            columns, _select_rows(database, table, columns)
        ) != _rows_digest(columns, _select_rows(baseline, table, columns)):
            raise RecoveryError("E_VERIFY_UNRELATED_DRIFT")


def _dangling_link_ids(
    connection: sqlite3.Connection, table: str
) -> set[int]:
    quoted_table = _quote_identifier(table)
    try:
        rows = connection.execute(
            f"""SELECT edge.id FROM {quoted_table} edge
                LEFT JOIN notes source_note ON source_note.id = edge.source_id
                LEFT JOIN notes target_note ON target_note.id = edge.target_id
                WHERE source_note.id IS NULL OR target_note.id IS NULL"""
        ).fetchall()
    except sqlite3.Error:
        raise RecoveryError("E_VERIFY_DANGLING") from None
    try:
        return {int(row[0]) for row in rows}
    except (TypeError, ValueError):
        raise RecoveryError("E_VERIFY_DANGLING")


def _require_no_new_dangling(
    database: sqlite3.Connection,
    baseline: sqlite3.Connection,
    table: str,
) -> None:
    if _dangling_link_ids(database, table) - _dangling_link_ids(baseline, table):
        raise RecoveryError("E_VERIFY_DANGLING")


def _candidate_vector_knn_rows(
    connection: sqlite3.Connection,
    embedding: Any,
    candidate_id: str,
    *,
    k: int,
) -> list[sqlite3.Row]:
    if k not in (1, 2):
        raise RecoveryError("E_VERIFY_VECTOR_KNN")
    return connection.execute(
        "SELECT note_id, distance FROM vec_chunks_v2 "
        f"WHERE embedding MATCH ? AND k = {k} AND note_id = ?",
        (embedding, candidate_id),
    ).fetchall()


def _has_exact_candidate_vector_hit(
    rows: Sequence[Sequence[Any]], candidate_id: str
) -> bool:
    if len(rows) != 1:
        return False
    try:
        row = rows[0]
        if len(row) != 2:
            return False
        note_id, distance = row
    except (IndexError, TypeError, ValueError):
        return False
    if note_id != candidate_id or type(distance) not in (int, float):
        return False
    return math.isfinite(distance) and 0.0 <= distance <= 1e-6


def _require_candidate_vector_knn_hit(
    connection: sqlite3.Connection,
    embedding: Any,
    candidate_id: str,
) -> None:
    for k in (1, 2):
        try:
            rows = _candidate_vector_knn_rows(
                connection,
                embedding,
                candidate_id,
                k=k,
            )
        except sqlite3.Error:
            rows = []
        if _has_exact_candidate_vector_hit(rows, candidate_id):
            return
    raise RecoveryError("E_VERIFY_VECTOR_KNN")


def _exercise_candidate_reads(
    connection: sqlite3.Connection,
    snapshot: SourceSnapshot,
) -> None:
    chunk_columns = _column_names(snapshot.schemas["chunks"])
    vector_columns = _column_names(snapshot.schemas["vec_chunks_v2"])
    embedding_index = vector_columns.index("embedding")
    indexed_chunk_indexes = [
        chunk_columns.index(column)
        for column in ("title", "body", "tags")
        if column in chunk_columns
    ]
    exercised_fts = False
    for candidate_id in snapshot.candidate_ids:
        probe: str | None = None
        for row in snapshot.chunk_rows[candidate_id]:
            for index in indexed_chunk_indexes:
                value = row[index]
                if isinstance(value, str):
                    match = re.search(r"[^\W_]{3,}", value, flags=re.UNICODE)
                    if match:
                        probe = match.group(0)
                        break
            if probe:
                break
        if probe is not None:
            try:
                fts_rows = connection.execute(
                    "SELECT note_id FROM chunks "
                    "WHERE chunks MATCH ? AND note_id = ? LIMIT 1",
                    ('"' + probe.replace('"', '""') + '"', candidate_id),
                ).fetchall()
            except sqlite3.Error:
                raise RecoveryError("E_VERIFY_FTS") from None
            if not any(row[0] == candidate_id for row in fts_rows):
                raise RecoveryError("E_VERIFY_FTS")
            exercised_fts = True

        expected_vector_rows = snapshot.vector_rows[candidate_id]
        current_vector_rows = _rows_grouped_by_note_id(
            connection,
            "vec_chunks_v2",
            vector_columns,
            [candidate_id],
        )[candidate_id]
        if (
            len(current_vector_rows) != 1
            or _rows_digest(vector_columns, current_vector_rows)
            != _rows_digest(vector_columns, expected_vector_rows)
        ):
            raise RecoveryError("E_VERIFY_VECTOR_KNN")
        vector_row = expected_vector_rows[0]
        _require_candidate_vector_knn_hit(
            connection,
            vector_row[embedding_index],
            candidate_id,
        )
    if not exercised_fts:
        try:
            connection.execute(
                "SELECT COUNT(*) FROM chunks WHERE chunks MATCH ?",
                ('"vaultrecoveryprobexxxx"',),
            ).fetchone()
        except sqlite3.Error:
            raise RecoveryError("E_VERIFY_FTS") from None


def _verify_open_connections(
    database: sqlite3.Connection,
    baseline: sqlite3.Connection,
    snapshot: SourceSnapshot,
) -> dict[str, int]:
    _require_check(database, "integrity_check", "E_VERIFY_INTEGRITY")
    if _database_behavior_digest(database) != _database_behavior_digest(baseline):
        raise RecoveryError("E_VERIFY_SCHEMA_DRIFT")
    try:
        database_fk = {
            tuple(row) for row in database.execute("PRAGMA foreign_key_check").fetchall()
        }
        baseline_fk = {
            tuple(row) for row in baseline.execute("PRAGMA foreign_key_check").fetchall()
        }
    except sqlite3.Error:
        raise RecoveryError("E_VERIFY_FOREIGN_KEY") from None
    if database_fk - baseline_fk:
        raise RecoveryError("E_VERIFY_FOREIGN_KEY")
    if _logical_schemas(database) != snapshot.schemas or _logical_schemas(
        baseline
    ) != snapshot.schemas:
        raise RecoveryError("E_SCHEMA_MISMATCH")
    if _preflight_state(database, snapshot) != "already":
        raise RecoveryError("E_VERIFY_RESTORE")
    _require_no_new_dangling(database, baseline, "links")
    _require_no_new_dangling(database, baseline, "links_archive")
    _exercise_candidate_reads(database, snapshot)

    candidate_ids = snapshot.candidate_ids
    affected_ids = sorted(snapshot.link_original)
    domains = (
        ("notes", "id", candidate_ids),
        ("chunks", "note_id", candidate_ids),
        ("vec_chunks_v2", "note_id", candidate_ids),
        ("links", "id", affected_ids),
        ("links_archive", None, ()),
    )
    for table, id_column, excluded_ids in domains:
        columns = _column_names(snapshot.schemas[table])
        database_digest = _table_digest_excluding(
            database, table, columns, id_column, excluded_ids
        )
        baseline_digest = _table_digest_excluding(
            baseline, table, columns, id_column, excluded_ids
        )
        if database_digest != baseline_digest:
            raise RecoveryError("E_VERIFY_UNRELATED_DRIFT")
    _require_other_tables_unchanged(database, baseline)

    deltas: dict[str, int] = {}
    for table in TABLES:
        database_count = database.execute(
            f"SELECT COUNT(*) FROM {_quote_identifier(table)}"
        ).fetchone()[0]
        baseline_count = baseline.execute(
            f"SELECT COUNT(*) FROM {_quote_identifier(table)}"
        ).fetchone()[0]
        deltas[table] = int(database_count - baseline_count)
    return deltas


def verify_database(
    *,
    db: Path | str,
    baseline_db: Path | str,
    backup_db: Path | str,
    corroborating_backup: Path | str,
    expected_count: int,
    manifest: Path | str,
) -> dict[str, Any]:
    """Verify restored domains and unrelated-row invariance."""

    try:
        manifest_data, manifest_sha256, snapshot = _revalidate_manifest_sources(
            Path(manifest),
            Path(backup_db),
            Path(corroborating_backup),
            expected_count,
        )
        database = _connect_readonly(Path(db))
        baseline = _connect_readonly(Path(baseline_db))
        try:
            database.execute("BEGIN")
            baseline.execute("BEGIN")
            if (
                _database_logical_digest(baseline)
                != manifest_data["live_database_logical_sha256"]
            ):
                raise RecoveryError("E_BASELINE_MISMATCH")
            deltas = _verify_open_connections(database, baseline, snapshot)
        finally:
            baseline.close()
            database.close()
        return {
            "status": "verified",
            "expected_count": expected_count,
            "candidate_count": manifest_data["candidate_count"],
            "affected_link_count": manifest_data["affected_link_count"],
            "manifest_sha256": manifest_sha256,
            "deltas": deltas,
        }
    except RecoveryError:
        raise
    except Exception:
        raise RecoveryError("E_INTERNAL") from None


def _require_live_digest(path: Path, expected_sha256: str) -> None:
    connection = _connect_readonly(path)
    try:
        connection.execute("BEGIN")
        _require_check(connection, "quick_check", "E_LIVE_QUICK_CHECK")
        if _database_logical_digest(connection) != expected_sha256:
            raise RecoveryError("E_LIVE_CHANGED")
    finally:
        connection.close()


def build_candidate(
    *,
    live_db: Path | str,
    backup_db: Path | str,
    corroborating_backup: Path | str,
    expected_count: int,
    manifest: Path | str,
    candidate_db: Path | str,
    safety_backup: Path | str,
    fault_after: str | None = None,
) -> dict[str, Any]:
    """Create and reconcile an offline candidate, or report exact replay."""

    live_path = Path(live_db)
    backup_path = Path(backup_db)
    corroborating_path = Path(corroborating_backup)
    manifest_path = Path(manifest)
    candidate_path = Path(candidate_db)
    safety_path = Path(safety_backup)
    owned_outputs: dict[Path, FileIdentity] = {}
    output_locks: list[int] = []
    manifest_sha256 = ""
    try:
        _require_output_paths(candidate_path, safety_path)
        output_locks = _acquire_output_locks((candidate_path, safety_path))
        # Close the check-to-use window for every cooperating invocation.
        _require_output_paths(candidate_path, safety_path)
        manifest_data, manifest_sha256, snapshot = _revalidate_manifest_sources(
            manifest_path,
            backup_path,
            corroborating_path,
            expected_count,
        )
        live = _connect_readonly(live_path)
        try:
            live.execute("BEGIN")
            _require_check(live, "quick_check", "E_LIVE_QUICK_CHECK")
            state = _preflight_state(live, snapshot)
            if state == "already":
                return {
                    "status": "already_restored",
                    "expected_count": expected_count,
                    "candidate_count": manifest_data["candidate_count"],
                    "affected_link_count": manifest_data["affected_link_count"],
                    "manifest_sha256": manifest_sha256,
                    "writes": 0,
                }
            if (
                _database_logical_digest(live)
                != manifest_data["live_database_logical_sha256"]
            ):
                raise RecoveryError("E_LIVE_CHANGED")
            _online_backup_connection(live, safety_path, owned_outputs)
        finally:
            live.close()

        # Detect a WAL writer that committed after the held snapshot began.
        # This remains read-only; production runbooks stop writers before plan
        # and keep them stopped through candidate promotion.
        _require_live_digest(
            live_path, manifest_data["live_database_logical_sha256"]
        )

        safety_preflight = _connect_readonly(safety_path)
        try:
            safety_preflight.execute("BEGIN")
            _require_check(
                safety_preflight, "quick_check", "E_SAFETY_QUICK_CHECK"
            )
            if (
                _database_logical_digest(safety_preflight)
                != manifest_data["live_database_logical_sha256"]
                or _preflight_state(safety_preflight, snapshot) != "pending"
            ):
                raise RecoveryError("E_SNAPSHOT_MISMATCH")
        finally:
            safety_preflight.close()

        _online_backup(safety_path, candidate_path, owned_outputs)
        candidate_preflight = _connect_readonly(candidate_path)
        try:
            if _preflight_state(candidate_preflight, snapshot) != "pending":
                raise RecoveryError("E_STATE_CHANGED")
        finally:
            candidate_preflight.close()

        writes = _reconcile_candidate(
            candidate_path,
            snapshot,
            manifest_data,
            fault_after=fault_after,
        )
        verification = verify_database(
            db=candidate_path,
            baseline_db=safety_path,
            backup_db=backup_path,
            corroborating_backup=corroborating_path,
            expected_count=expected_count,
            manifest=manifest_path,
        )
        _require_live_digest(
            live_path, manifest_data["live_database_logical_sha256"]
        )
        return {
            "status": "candidate_built",
            "expected_count": expected_count,
            "candidate_count": manifest_data["candidate_count"],
            "affected_link_count": manifest_data["affected_link_count"],
            "manifest_sha256": manifest_sha256,
            "writes": writes,
            "deltas": verification["deltas"],
        }
    except BaseException as error:
        _quarantine_owned_outputs(owned_outputs, manifest_sha256)
        if isinstance(error, RecoveryError):
            raise
        if isinstance(error, Exception):
            raise RecoveryError("E_INTERNAL") from None
        # Operator/process-control exits still require candidate cleanup, but
        # callers must retain their original KeyboardInterrupt/SystemExit
        # semantics after the promotion path has been made safe.
        raise
    finally:
        _release_output_locks(output_locks)


def _aggregate(result: Mapping[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": result["status"],
        "expected_count": int(result["expected_count"]),
        "candidate_count": int(result["candidate_count"]),
        "affected_link_count": int(result["affected_link_count"]),
        "manifest_sha256": str(result["manifest_sha256"]),
    }
    if "writes" in result:
        writes = result["writes"]
        if isinstance(writes, bool) or not isinstance(writes, int) or writes < 0:
            raise RecoveryError("E_OUTPUT")
        payload["writes"] = writes
    if "deltas" in result:
        deltas = result["deltas"]
        if not isinstance(deltas, Mapping) or set(deltas) != set(TABLES):
            raise RecoveryError("E_OUTPUT")
        normalized: dict[str, int] = {}
        for table in TABLES:
            value = deltas[table]
            if isinstance(value, bool) or not isinstance(value, int):
                raise RecoveryError("E_OUTPUT")
            normalized[table] = value
        payload["deltas"] = normalized
    return payload


def _emit(result: Mapping[str, Any], *, error: bool = False) -> None:
    stream = sys.stderr if error else sys.stdout
    stream.write(json.dumps(_aggregate(result), sort_keys=True, separators=(",", ":")) + "\n")


def _error_result(args: argparse.Namespace, code: str) -> dict[str, Any]:
    expected_count = max(int(getattr(args, "expected_count", 0)), 0)
    result: dict[str, Any] = {
        "status": "error:" + code,
        "expected_count": expected_count,
        "candidate_count": 0,
        "affected_link_count": 0,
        "manifest_sha256": "",
    }
    manifest_path = getattr(args, "manifest", None)
    if not isinstance(manifest_path, Path) or not manifest_path.is_file():
        return result
    try:
        parsed, manifest_sha256 = _load_manifest(manifest_path, expected_count)
    except RecoveryError:
        return result
    result["manifest_sha256"] = manifest_sha256
    result["candidate_count"] = parsed["candidate_count"]
    result["affected_link_count"] = parsed["affected_link_count"]
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan, build-candidate, verify an offline lint recovery."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="write a source-bound manifest")
    plan.add_argument("--live-db", type=Path, required=True)
    plan.add_argument("--backup-db", type=Path, required=True)
    plan.add_argument("--corroborating-backup", type=Path, required=True)
    plan.add_argument("--expected-count", type=int, required=True)
    plan.add_argument("--manifest-out", type=Path, required=True)

    build = commands.add_parser("build-candidate", help="build an offline candidate")
    build.add_argument("--live-db", type=Path, required=True)
    build.add_argument("--backup-db", type=Path, required=True)
    build.add_argument("--corroborating-backup", type=Path, required=True)
    build.add_argument("--expected-count", type=int, required=True)
    build.add_argument("--manifest", type=Path, required=True)
    build.add_argument("--candidate-db", type=Path, required=True)
    build.add_argument("--safety-backup", type=Path, required=True)

    verify = commands.add_parser("verify", help="verify candidate against baseline")
    verify.add_argument("--db", type=Path, required=True)
    verify.add_argument("--baseline-db", type=Path, required=True)
    verify.add_argument("--backup-db", type=Path, required=True)
    verify.add_argument("--corroborating-backup", type=Path, required=True)
    verify.add_argument("--expected-count", type=int, required=True)
    verify.add_argument("--manifest", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "plan":
            result = plan_recovery(
                live_db=args.live_db,
                backup_db=args.backup_db,
                corroborating_backup=args.corroborating_backup,
                expected_count=args.expected_count,
                manifest_out=args.manifest_out,
            )
        elif args.command == "build-candidate":
            result = build_candidate(
                live_db=args.live_db,
                backup_db=args.backup_db,
                corroborating_backup=args.corroborating_backup,
                expected_count=args.expected_count,
                manifest=args.manifest,
                candidate_db=args.candidate_db,
                safety_backup=args.safety_backup,
            )
        else:
            result = verify_database(
                db=args.db,
                baseline_db=args.baseline_db,
                backup_db=args.backup_db,
                corroborating_backup=args.corroborating_backup,
                expected_count=args.expected_count,
                manifest=args.manifest,
            )
        _emit(result)
        return 0
    except RecoveryError as error:
        _emit(_error_result(args, error.code), error=True)
        drift_codes = {
            "E_BASELINE_MISMATCH",
            "E_ID_CONFLICT",
            "E_LINK_DRIFT",
            "E_LIVE_CHANGED",
            "E_MANIFEST_SOURCE_MISMATCH",
            "E_SNAPSHOT_MISMATCH",
            "E_SOURCE_CHANGED",
            "E_TUPLE_COLLISION",
        }
        if error.code == "E_QUARANTINE":
            return 4
        return 3 if error.code in drift_codes else 2
    except Exception:
        _emit(_error_result(args, "E_INTERNAL"), error=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
