"""Offline, metadata-safe recovery tests for destructive exact-title lint."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import stat
from pathlib import Path

import pytest

from brain.ops import recover_lint_variants as recovery_ops
from brain.ops.recover_lint_variants import (
    RecoveryError,
    build_candidate,
    main,
    plan_recovery,
    verify_database,
)


SCHEMA = """
CREATE TABLE notes (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'general',
    body TEXT NOT NULL,
    tags TEXT,
    strength REAL,
    is_cluster INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    provenance TEXT,
    source_url TEXT,
    valid_until TEXT
);
CREATE VIRTUAL TABLE chunks USING fts5(
    note_id UNINDEXED,
    title,
    body,
    tags,
    tokenize='unicode61 remove_diacritics 2'
);
CREATE TABLE links (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    base_strength REAL NOT NULL,
    reinforcement REAL NOT NULL,
    effective_strength REAL NOT NULL,
    decay_factor REAL NOT NULL,
    traversal_count INTEGER NOT NULL,
    last_traversed TEXT,
    created_at TEXT NOT NULL,
    provenance TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    created_by_run_id TEXT,
    UNIQUE(source_id, target_id, relation)
);
CREATE TABLE links_archive (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    base_strength REAL NOT NULL,
    reinforcement REAL NOT NULL,
    effective_strength REAL NOT NULL,
    decay_factor REAL NOT NULL,
    traversal_count INTEGER NOT NULL,
    last_traversed TEXT,
    created_at TEXT NOT NULL,
    provenance TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    created_by_run_id TEXT,
    archived_at TEXT NOT NULL,
    archive_reason TEXT NOT NULL,
    UNIQUE(source_id, target_id, relation)
);
CREATE TABLE paths (
    id TEXT PRIMARY KEY,
    note_ids TEXT NOT NULL
);
CREATE TABLE artifacts (
    id TEXT PRIMARY KEY,
    note_id TEXT REFERENCES notes(id)
);
"""

NOTE_COLUMNS = (
    "id",
    "title",
    "category",
    "body",
    "tags",
    "strength",
    "is_cluster",
    "created_at",
    "updated_at",
    "provenance",
    "source_url",
    "valid_until",
)
LINK_COLUMNS = (
    "id",
    "source_id",
    "target_id",
    "relation",
    "base_strength",
    "reinforcement",
    "effective_strength",
    "decay_factor",
    "traversal_count",
    "last_traversed",
    "created_at",
    "provenance",
    "evidence_json",
    "created_by_run_id",
)
PRIVATE_MARKERS = {
    "Alpha survivor",
    "alpha candidate payload",
    "private-tag-a",
    "https://private.invalid/source",
    "a1",
    "z0",
    "embedding-canary",
}


def _assert_no_private_text(output: str, payload: dict[str, object]) -> None:
    """Ignore the opaque manifest digest, whose hex can match short IDs."""

    digest = payload.get("manifest_sha256")
    inspected = output.replace(digest, "") if isinstance(digest, str) and digest else output
    assert not any(marker in inspected for marker in PRIVATE_MARKERS)


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.enable_load_extension(True)
    import sqlite_vec

    sqlite_vec.load(connection)
    connection.enable_load_extension(False)
    return connection


def _rebuild_vectors(
    connection: sqlite3.Connection, rows: list[tuple[object, object]]
) -> None:
    connection.execute("DROP TABLE vec_chunks_v2")
    connection.execute(
        "CREATE VIRTUAL TABLE vec_chunks_v2 USING vec0("
        "note_id TEXT primary key, embedding FLOAT[4])"
    )
    connection.executemany(
        "INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)", rows
    )


def _note(
    note_id: str,
    title: str,
    body: str,
    tags: str | None,
    *,
    provenance: str | None = "codex",
    source_url: str | None = None,
    valid_until: str | None = None,
) -> tuple[object, ...]:
    return (
        note_id,
        title,
        "test",
        body,
        tags,
        3.25,
        0,
        "2026-08-01T00:00:00Z",
        "2026-08-02T00:00:00Z",
        provenance,
        source_url,
        valid_until,
    )


def _link(
    link_id: int,
    source_id: str,
    target_id: str,
    relation: str,
    *,
    reinforcement: float = 0.2,
) -> tuple[object, ...]:
    return (
        link_id,
        source_id,
        target_id,
        relation,
        0.5,
        reinforcement,
        0.7,
        0.95,
        4,
        None,
        "2026-08-03T00:00:00Z",
        "lint",
        '{"fixture":true}',
        "fixture-run",
    )


def _seed_backup(path: Path) -> None:
    connection = _connect(path)
    connection.executescript(SCHEMA)
    connection.execute(
        "CREATE VIRTUAL TABLE vec_chunks_v2 USING vec0("
        "note_id TEXT primary key, embedding FLOAT[4])"
    )
    notes = [
        _note("a0", "Alpha survivor", "alpha survivor payload", "[]"),
        _note(
            "a1",
            " alpha survivor ",
            "alpha candidate payload",
            '["private-tag-a"]',
            source_url="https://private.invalid/source",
            valid_until="2026-12-31",
        ),
        _note("b0", "Beta", "beta survivor payload", "[]", provenance=None),
        _note("b1", "BETA", "beta candidate payload", None, provenance="human"),
        _note("c0", "Gamma", "gamma survivor payload", "[]"),
        _note("c1", "gamma ", "gamma candidate payload", '["nullable"]'),
        _note("z0", "Unrelated", "unrelated note payload", '["stable"]'),
    ]
    placeholders = ",".join("?" for _ in NOTE_COLUMNS)
    connection.executemany(
        f"INSERT INTO notes ({','.join(NOTE_COLUMNS)}) VALUES ({placeholders})",
        notes,
    )
    connection.executemany(
        "INSERT INTO chunks (note_id,title,body,tags) VALUES (?,?,?,?)",
        [
            ("a0", "Alpha survivor", "alpha survivor payload", "[]"),
            ("a1", "alpha", "first candidate chunk", '["private-tag-a"]'),
            ("a1", "alpha", "first candidate chunk", '["private-tag-a"]'),
            ("a1", "alpha", "second candidate chunk", None),
            ("b0", "Beta", "beta survivor payload", "[]"),
            ("b1", "Beta", "beta candidate chunk", None),
            ("c0", "Gamma", "gamma survivor payload", "[]"),
            ("c1", "Gamma", "gamma candidate chunk", '["nullable"]'),
            ("z0", "Unrelated", "unrelated chunk", '["stable"]'),
        ],
    )
    connection.execute(
        "INSERT INTO paths (id, note_ids) VALUES (?, ?)",
        ("stable-path", '["a1","z0"]'),
    )
    connection.execute(
        "INSERT INTO artifacts (id, note_id) VALUES (?, ?)",
        ("inherited-orphan", "historically-deleted"),
    )
    connection.executemany(
        "INSERT INTO vec_chunks_v2 (note_id,embedding) VALUES (?,?)",
        [
            ("a0", "[1,0,0,0]"),
            ("a1", "[0,1,0,0]"),
            ("b0", "[0,0,1,0]"),
            ("b1", "[0,0,0,1]"),
            ("c0", "[1,1,0,0]"),
            ("c1", "[0,1,1,0]"),
            ("z0", "[0,0,1,1]"),
        ],
    )
    links = [
        _link(1, "a1", "a0", "related_to"),
        _link(2, "a0", "a1", "supports"),
        _link(3, "a0", "z0", "related_to", reinforcement=0.8),
        _link(4, "a1", "z0", "related_to", reinforcement=0.1),
        _link(5, "a1", "z0", "cites"),
        _link(6, "z0", "a0", "supports", reinforcement=0.9),
        _link(7, "z0", "a1", "supports", reinforcement=0.05),
        _link(8, "z0", "a1", "derives_from"),
        _link(9, "a1", "b1", "precedes"),
        _link(10, "c1", "z0", "co_occurs"),
        _link(11, "z0", "a0", "contradicts", reinforcement=0.77),
    ]
    link_placeholders = ",".join("?" for _ in LINK_COLUMNS)
    connection.executemany(
        f"INSERT INTO links ({','.join(LINK_COLUMNS)}) VALUES ({link_placeholders})",
        links,
    )
    archive_columns = (*LINK_COLUMNS, "archived_at", "archive_reason")
    archive_placeholders = ",".join("?" for _ in archive_columns)
    connection.executemany(
        f"INSERT INTO links_archive ({','.join(archive_columns)}) "
        f"VALUES ({archive_placeholders})",
        [
            (*_link(101, "a1", "z0", "similar_to"), "2026-08-04", "cold"),
            (*_link(102, "z0", "a0", "co_occurs"), "2026-08-04", "cold"),
        ],
    )
    connection.commit()
    connection.close()


def _copy_database(source: Path, destination: Path) -> None:
    source_connection = _connect(source)
    destination_connection = _connect(destination)
    source_connection.backup(destination_connection)
    destination_connection.close()
    source_connection.close()


def _simulate_old_lint(path: Path) -> None:
    connection = _connect(path)
    retained_vectors = connection.execute(
        "SELECT note_id, embedding FROM vec_chunks_v2 "
        "WHERE note_id NOT IN ('b1', 'c1')"
    ).fetchall()
    for survivor_id, candidate_id in (("a0", "a1"), ("b0", "b1"), ("c0", "c1")):
        connection.execute(
            "DELETE FROM links WHERE (source_id = ? AND target_id = ?) "
            "OR (source_id = ? AND target_id = ?)",
            (candidate_id, survivor_id, survivor_id, candidate_id),
        )
        connection.execute(
            """DELETE FROM links WHERE source_id = ? AND EXISTS (
                   SELECT 1 FROM links keep_l
                   WHERE keep_l.source_id = ?
                     AND keep_l.target_id = links.target_id
                     AND keep_l.relation = links.relation
               )""",
            (candidate_id, survivor_id),
        )
        connection.execute(
            "UPDATE links SET source_id = ? WHERE source_id = ?",
            (survivor_id, candidate_id),
        )
        connection.execute(
            """DELETE FROM links WHERE target_id = ? AND EXISTS (
                   SELECT 1 FROM links keep_l
                   WHERE keep_l.target_id = ?
                     AND keep_l.source_id = links.source_id
                     AND keep_l.relation = links.relation
               )""",
            (candidate_id, survivor_id),
        )
        connection.execute(
            "UPDATE links SET target_id = ? WHERE target_id = ?",
            (survivor_id, candidate_id),
        )
        connection.execute("DELETE FROM notes WHERE id = ?", (candidate_id,))
        connection.execute("DELETE FROM chunks WHERE note_id = ?", (candidate_id,))
    # The incident retained one exact tombstone and deleted two vectors.
    _rebuild_vectors(connection, retained_vectors)
    connection.commit()
    connection.close()


@pytest.fixture()
def databases(tmp_path: Path) -> dict[str, Path]:
    os.chmod(tmp_path, 0o700)
    backup = tmp_path / "backup.db"
    corroborating = tmp_path / "corroborating.db"
    live = tmp_path / "live.db"
    _seed_backup(backup)
    _copy_database(backup, corroborating)
    corroborating_connection = _connect(corroborating)
    corroborating_connection.execute("PRAGMA user_version=1")
    corroborating_connection.commit()
    corroborating_connection.close()
    _copy_database(backup, live)
    _simulate_old_lint(live)
    return {
        "root": tmp_path,
        "backup": backup,
        "corroborating": corroborating,
        "live": live,
        "manifest": tmp_path / "manifest.json",
        "candidate": tmp_path / "candidate.db",
        "safety": tmp_path / "safety.db",
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _plan(paths: dict[str, Path]) -> dict[str, object]:
    return plan_recovery(
        live_db=paths["live"],
        backup_db=paths["backup"],
        corroborating_backup=paths["corroborating"],
        expected_count=3,
        manifest_out=paths["manifest"],
    )


def _build(paths: dict[str, Path], **kwargs: object) -> dict[str, object]:
    return build_candidate(
        live_db=paths["live"],
        backup_db=paths["backup"],
        corroborating_backup=paths["corroborating"],
        expected_count=3,
        manifest=paths["manifest"],
        candidate_db=paths["candidate"],
        safety_backup=paths["safety"],
        **kwargs,
    )


def _quarantined_candidates(paths: dict[str, Path]) -> list[Path]:
    return sorted(
        paths["root"].glob(paths["candidate"].name + ".invalid-*")
    )


def _quarantined_safety_backups(paths: dict[str, Path]) -> list[Path]:
    return sorted(paths["root"].glob(paths["safety"].name + ".invalid-*"))


def _rows(path: Path, table: str, where: str = "", params: tuple = ()) -> list[tuple]:
    connection = _connect(path)
    sql = f"SELECT * FROM {table}"
    if where:
        sql += " WHERE " + where
    rows = connection.execute(sql, params).fetchall()
    connection.close()
    return sorted(rows, key=repr)


def _assert_tables_equal(left: Path, right: Path) -> None:
    for table in (
        "notes",
        "chunks",
        "vec_chunks_v2",
        "links",
        "links_archive",
        "paths",
        "artifacts",
    ):
        assert _rows(left, table) == _rows(right, table)


def test_plan_count_two_backup_agreement_non_mutating_and_private_manifest(
    databases: dict[str, Path],
) -> None:
    before = {name: _sha256(databases[name]) for name in ("live", "backup", "corroborating")}
    result = _plan(databases)
    after = {name: _sha256(databases[name]) for name in ("live", "backup", "corroborating")}

    assert result["status"] == "planned"
    assert result["candidate_count"] == 3
    assert result["affected_link_count"] == 8
    assert before == after
    assert stat.S_IMODE(databases["manifest"].stat().st_mode) == 0o600
    manifest = json.loads(databases["manifest"].read_text())
    assert manifest["candidate_count"] == 3
    assert {entry["id"] for entry in manifest["candidates"]} == {"a1", "b1", "c1"}
    assert manifest["schema_version"] == 2


def test_plan_blocks_backup_disagreement(databases: dict[str, Path]) -> None:
    connection = _connect(databases["corroborating"])
    connection.execute("UPDATE notes SET body = 'corroboration drift' WHERE id = 'a1'")
    connection.commit()
    connection.close()

    with pytest.raises(RecoveryError, match="E_BACKUP_DISAGREEMENT"):
        _plan(databases)
    assert not databases["manifest"].exists()


def test_plan_blocks_affected_link_disagreement(databases: dict[str, Path]) -> None:
    connection = _connect(databases["corroborating"])
    connection.execute("UPDATE links SET reinforcement = 9.0 WHERE id = 5")
    connection.commit()
    connection.close()

    with pytest.raises(RecoveryError, match="E_BACKUP_DISAGREEMENT"):
        _plan(databases)
    assert not databases["manifest"].exists()


def test_sqlite_without_table_list_support_fails_closed(
    databases: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(recovery_ops.sqlite3, "sqlite_version_info", (3, 36, 0))

    with pytest.raises(RecoveryError, match="E_SQLITE_VERSION"):
        _plan(databases)
    assert not databases["manifest"].exists()


def test_fts5_shadow_names_are_excluded_even_if_reported_as_tables(
    databases: dict[str, Path],
) -> None:
    connection = recovery_ops._connect_readonly(databases["live"])

    class Rows:
        def __init__(self, rows: list[tuple[object, ...]]) -> None:
            self._rows = rows

        def fetchall(self) -> list[tuple[object, ...]]:
            return self._rows

    class ShadowTypeProxy:
        def execute(self, sql: str, params: tuple[object, ...] = ()) -> object:
            cursor = connection.execute(sql, params)
            if sql != "PRAGMA table_list":
                return cursor
            rows = []
            for raw in cursor.fetchall():
                row = list(raw)
                if str(row[1]).startswith("chunks_"):
                    row[2] = "table"
                rows.append(tuple(row))
            return Rows(rows)

    names = recovery_ops._application_table_names(ShadowTypeProxy())  # type: ignore[arg-type]
    connection.close()

    assert "chunks" in names
    assert not any(
        shadow in names
        for shadow in (
            "chunks_data",
            "chunks_idx",
            "chunks_content",
            "chunks_docsize",
            "chunks_config",
        )
    )


def test_plan_rejects_same_backup_as_corroboration(
    databases: dict[str, Path],
) -> None:
    with pytest.raises(RecoveryError, match="E_BACKUP_IDENTITY"):
        plan_recovery(
            live_db=databases["live"],
            backup_db=databases["backup"],
            corroborating_backup=databases["backup"],
            expected_count=3,
            manifest_out=databases["manifest"],
        )
    assert not databases["manifest"].exists()


def test_plan_rejects_byte_identical_backup_copy(
    databases: dict[str, Path],
) -> None:
    duplicate_copy = databases["root"] / "duplicate-copy.db"
    shutil.copyfile(databases["backup"], duplicate_copy)

    with pytest.raises(RecoveryError, match="E_BACKUP_IDENTITY"):
        plan_recovery(
            live_db=databases["live"],
            backup_db=databases["backup"],
            corroborating_backup=duplicate_copy,
            expected_count=3,
            manifest_out=databases["manifest"],
        )
    assert not databases["manifest"].exists()


def test_plan_requires_exactly_one_source_vector_per_candidate(
    databases: dict[str, Path],
) -> None:
    for source in ("backup", "corroborating"):
        connection = _connect(databases[source])
        rows = connection.execute(
            "SELECT note_id, embedding FROM vec_chunks_v2 WHERE note_id != 'c1'"
        ).fetchall()
        _rebuild_vectors(connection, rows)
        connection.commit()
        connection.close()

    with pytest.raises(RecoveryError, match="E_VECTOR_SOURCE_CARDINALITY"):
        _plan(databases)
    assert not databases["manifest"].exists()


def test_plan_rejects_multiple_vectors_in_compatible_non_pk_schema(
    databases: dict[str, Path],
) -> None:
    for source in ("backup", "corroborating"):
        connection = _connect(databases[source])
        rows = connection.execute(
            "SELECT note_id, embedding FROM vec_chunks_v2"
        ).fetchall()
        connection.execute("DROP TABLE vec_chunks_v2")
        connection.execute(
            "CREATE TABLE vec_chunks_v2 (note_id TEXT, embedding BLOB)"
        )
        connection.executemany(
            "INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)", rows
        )
        connection.execute(
            "INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES ('c1', ?)",
            (rows[0][1],),
        )
        connection.commit()
        connection.close()

    with pytest.raises(RecoveryError, match="E_VECTOR_SOURCE_CARDINALITY"):
        _plan(databases)
    assert not databases["manifest"].exists()


def test_candidate_restore_link_inversion_vectors_and_unrelated_invariance(
    databases: dict[str, Path],
) -> None:
    _plan(databases)
    live_sha256_before = _sha256(databases["live"])
    result = _build(databases)

    assert result["status"] == "candidate_built"
    assert _sha256(databases["live"]) == live_sha256_before
    assert stat.S_IMODE(databases["candidate"].stat().st_mode) == 0o600
    assert stat.S_IMODE(databases["safety"].stat().st_mode) == 0o600
    for output in ("candidate", "safety"):
        connection = _connect(databases[output])
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        connection.close()
    _assert_tables_equal(databases["candidate"], databases["backup"])
    assert _rows(databases["candidate"], "links", "id = ?", (9,)) == _rows(
        databases["backup"], "links", "id = ?", (9,)
    )
    assert _rows(databases["candidate"], "links_archive") == _rows(
        databases["safety"], "links_archive"
    )
    for table, column, value in (
        ("notes", "id", "z0"),
        ("chunks", "note_id", "z0"),
        ("vec_chunks_v2", "note_id", "z0"),
        ("links", "id", 11),
        ("links_archive", "id", 102),
    ):
        assert _rows(databases["candidate"], table, f"{column} = ?", (value,)) == _rows(
            databases["safety"], table, f"{column} = ?", (value,)
        )
    assert _rows(databases["candidate"], "vec_chunks_v2", "note_id = 'a1'")
    assert _rows(databases["candidate"], "vec_chunks_v2", "note_id = 'b1'")
    assert _rows(databases["candidate"], "vec_chunks_v2", "note_id = 'c1'")

    verified = verify_database(
        db=databases["candidate"],
        baseline_db=databases["safety"],
        backup_db=databases["backup"],
        corroborating_backup=databases["corroborating"],
        expected_count=3,
        manifest=databases["manifest"],
    )
    assert verified["status"] == "verified"


def test_verify_rejects_baseline_not_bound_to_manifest(
    databases: dict[str, Path],
) -> None:
    _plan(databases)
    _build(databases)

    with pytest.raises(RecoveryError, match="E_BASELINE_MISMATCH"):
        verify_database(
            db=databases["candidate"],
            baseline_db=databases["backup"],
            backup_db=databases["backup"],
            corroborating_backup=databases["corroborating"],
            expected_count=3,
            manifest=databases["manifest"],
        )


@pytest.mark.parametrize(
    ("before_plan", "candidate_mutation"),
    [
        (None, "PRAGMA user_version=77"),
        (
            "CREATE INDEX stable_paths_note_ids_idx ON paths(note_ids)",
            "DROP INDEX stable_paths_note_ids_idx",
        ),
    ],
)
def test_verify_rejects_candidate_behavior_schema_drift(
    databases: dict[str, Path],
    before_plan: str | None,
    candidate_mutation: str,
) -> None:
    if before_plan is not None:
        connection = _connect(databases["live"])
        connection.execute(before_plan)
        connection.commit()
        connection.close()

    _plan(databases)
    _build(databases)
    assert len(_rows(databases["candidate"], "notes")) - len(
        _rows(databases["safety"], "notes")
    ) == 3

    connection = _connect(databases["candidate"])
    connection.execute(candidate_mutation)
    connection.commit()
    connection.close()

    with pytest.raises(RecoveryError, match="E_VERIFY_SCHEMA_DRIFT"):
        verify_database(
            db=databases["candidate"],
            baseline_db=databases["safety"],
            backup_db=databases["backup"],
            corroborating_backup=databases["corroborating"],
            expected_count=3,
            manifest=databases["manifest"],
        )


def test_preexisting_archive_dangling_edge_does_not_block_recovery(
    databases: dict[str, Path],
) -> None:
    connection = _connect(databases["live"])
    archive_columns = (*LINK_COLUMNS, "archived_at", "archive_reason")
    placeholders = ",".join("?" for _ in archive_columns)
    connection.execute(
        f"INSERT INTO links_archive ({','.join(archive_columns)}) "
        f"VALUES ({placeholders})",
        (*_link(103, "historically-deleted", "z0", "cites"), "2026-08-04", "cold"),
    )
    connection.commit()
    connection.close()

    _plan(databases)
    result = _build(databases)

    assert result["status"] == "candidate_built"
    assert _rows(databases["candidate"], "links_archive", "id = 103") == _rows(
        databases["safety"], "links_archive", "id = 103"
    )


def test_candidates_without_source_chunks_still_get_functional_fts_check(
    databases: dict[str, Path],
) -> None:
    for source in ("backup", "corroborating"):
        connection = _connect(databases[source])
        connection.execute(
            "DELETE FROM chunks WHERE note_id IN ('a1', 'b1', 'c1')"
        )
        connection.commit()
        connection.close()

    _plan(databases)
    result = _build(databases)

    assert result["status"] == "candidate_built"
    for candidate_id in ("a1", "b1", "c1"):
        assert not _rows(
            databases["candidate"], "chunks", "note_id = ?", (candidate_id,)
        )


def test_divergent_vector_blocks_before_outputs(databases: dict[str, Path]) -> None:
    _plan(databases)
    connection = _connect(databases["live"])
    rows = connection.execute(
        "SELECT note_id, embedding FROM vec_chunks_v2"
    ).fetchall()
    rows.append(("b1", "[9,9,9,9]"))
    _rebuild_vectors(connection, rows)
    connection.commit()
    connection.close()

    with pytest.raises(RecoveryError, match="E_VECTOR_DIVERGENCE"):
        _build(databases)
    assert not databases["candidate"].exists()
    assert not databases["safety"].exists()


def test_link_drift_blocks_before_outputs(databases: dict[str, Path]) -> None:
    _plan(databases)
    connection = _connect(databases["live"])
    connection.execute("UPDATE links SET reinforcement = 9.0 WHERE id = 5")
    connection.commit()
    connection.close()

    with pytest.raises(RecoveryError, match="E_LINK_DRIFT"):
        _build(databases)
    assert not databases["candidate"].exists()
    assert not databases["safety"].exists()


def test_post_plan_wal_drift_blocks_before_outputs(
    databases: dict[str, Path],
) -> None:
    _plan(databases)
    connection = _connect(databases["live"])
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute(
        "UPDATE notes SET body = 'unrelated post-plan drift' WHERE id = 'z0'"
    )
    connection.commit()
    connection.close()

    with pytest.raises(RecoveryError, match="E_LIVE_CHANGED"):
        _build(databases)
    assert not databases["candidate"].exists()
    assert not databases["safety"].exists()


def test_post_plan_drift_in_non_recovery_table_blocks_before_outputs(
    databases: dict[str, Path],
) -> None:
    _plan(databases)
    connection = _connect(databases["live"])
    connection.execute(
        "UPDATE paths SET note_ids = ? WHERE id = 'stable-path'",
        ('["z0"]',),
    )
    connection.commit()
    connection.close()

    with pytest.raises(RecoveryError, match="E_LIVE_CHANGED"):
        _build(databases)
    assert not databases["candidate"].exists()
    assert not databases["safety"].exists()


@pytest.mark.parametrize(
    "schema_change",
    [
        "CREATE INDEX late_paths_idx ON paths(note_ids)",
        "CREATE TRIGGER late_paths_trigger AFTER UPDATE ON paths BEGIN SELECT 1; END",
        "PRAGMA user_version=77",
    ],
)
def test_post_plan_schema_drift_blocks_before_outputs(
    databases: dict[str, Path], schema_change: str
) -> None:
    _plan(databases)
    connection = _connect(databases["live"])
    connection.execute(schema_change)
    connection.commit()
    connection.close()

    with pytest.raises(RecoveryError, match="E_LIVE_CHANGED"):
        _build(databases)
    assert not databases["candidate"].exists()
    assert not databases["safety"].exists()


def test_build_detects_wal_writer_during_snapshot_without_blocking_it(
    databases: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    connection = _connect(databases["live"])
    assert connection.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    connection.close()
    _plan(databases)

    original_backup = recovery_ops._online_backup_connection
    writer_committed = False

    def backup_with_writer_probe(
        source: sqlite3.Connection,
        destination: Path,
        owned_outputs: dict[Path, recovery_ops.FileIdentity],
    ) -> None:
        nonlocal writer_committed
        if destination == databases["safety"]:
            writer = _connect(databases["live"])
            writer.execute(
                "UPDATE notes SET body = 'racing writer' WHERE id = 'z0'"
            )
            writer.commit()
            writer.close()
            writer_committed = True
        original_backup(source, destination, owned_outputs)

    monkeypatch.setattr(
        recovery_ops, "_online_backup_connection", backup_with_writer_probe
    )
    with pytest.raises(RecoveryError, match="E_LIVE_CHANGED"):
        _build(databases)

    assert writer_committed is True
    assert not databases["safety"].exists()
    assert not databases["candidate"].exists()
    quarantined_safety = _quarantined_safety_backups(databases)
    assert len(quarantined_safety) == 1
    assert _rows(databases["live"], "notes", "id = 'z0'") != _rows(
        quarantined_safety[0], "notes", "id = 'z0'"
    )


def test_output_race_never_quarantines_another_invocations_file(
    databases: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _plan(databases)
    original_backup = recovery_ops._online_backup_connection
    other_output = b"owned-by-another-invocation"

    def backup_with_competitor(
        source: sqlite3.Connection,
        destination: Path,
        owned_outputs: dict[Path, recovery_ops.FileIdentity],
    ) -> None:
        if destination == databases["candidate"]:
            destination.write_bytes(other_output)
            os.chmod(destination, 0o600)
        original_backup(source, destination, owned_outputs)

    monkeypatch.setattr(
        recovery_ops, "_online_backup_connection", backup_with_competitor
    )
    with pytest.raises(RecoveryError, match="E_PATH_EXISTS"):
        _build(databases)

    assert databases["candidate"].read_bytes() == other_output
    assert not _quarantined_candidates(databases)
    assert not databases["safety"].exists()
    assert len(_quarantined_safety_backups(databases)) == 1


def test_output_locks_serialize_cooperating_builds(
    databases: dict[str, Path]
) -> None:
    _plan(databases)
    locks = recovery_ops._acquire_output_locks(
        (databases["candidate"], databases["safety"])
    )
    try:
        with pytest.raises(RecoveryError, match="E_OUTPUT_LOCKED"):
            _build(databases)
    finally:
        recovery_ops._release_output_locks(locks)

    assert not databases["candidate"].exists()
    assert not databases["safety"].exists()


def test_build_rechecks_live_after_candidate_verification(
    databases: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _plan(databases)
    original_reconcile = recovery_ops._reconcile_candidate

    def reconcile_with_late_live_write(*args: object, **kwargs: object) -> int:
        writes = original_reconcile(*args, **kwargs)
        writer = _connect(databases["live"])
        writer.execute(
            "UPDATE paths SET note_ids = ? WHERE id = 'stable-path'",
            ('["late-write"]',),
        )
        writer.commit()
        writer.close()
        return writes

    monkeypatch.setattr(
        recovery_ops, "_reconcile_candidate", reconcile_with_late_live_write
    )
    with pytest.raises(RecoveryError, match="E_LIVE_CHANGED"):
        _build(databases)

    assert not databases["safety"].exists()
    assert not databases["candidate"].exists()
    quarantined = _quarantined_candidates(databases)
    assert len(quarantined) == 1
    assert stat.S_IMODE(quarantined[0].stat().st_mode) == 0o600
    quarantined_safety = _quarantined_safety_backups(databases)
    assert len(quarantined_safety) == 1
    assert stat.S_IMODE(quarantined_safety[0].stat().st_mode) == 0o600


@pytest.mark.parametrize("interrupt_type", [KeyboardInterrupt, SystemExit])
def test_process_control_exit_after_candidate_commit_is_quarantined(
    databases: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    interrupt_type: type[BaseException],
) -> None:
    _plan(databases)
    original_reconcile = recovery_ops._reconcile_candidate

    def reconcile_then_interrupt(*args: object, **kwargs: object) -> int:
        original_reconcile(*args, **kwargs)
        raise interrupt_type()

    monkeypatch.setattr(recovery_ops, "_reconcile_candidate", reconcile_then_interrupt)
    with pytest.raises(interrupt_type):
        _build(databases)

    assert not databases["safety"].exists()
    assert not databases["candidate"].exists()
    quarantined = _quarantined_candidates(databases)
    assert len(quarantined) == 1
    assert stat.S_IMODE(quarantined[0].stat().st_mode) == 0o600
    quarantined_safety = _quarantined_safety_backups(databases)
    assert len(quarantined_safety) == 1
    assert stat.S_IMODE(quarantined_safety[0].stat().st_mode) == 0o600


def test_quarantine_failure_overrides_process_control_exit(
    databases: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _plan(databases)
    original_reconcile = recovery_ops._reconcile_candidate

    def reconcile_then_interrupt(*args: object, **kwargs: object) -> int:
        original_reconcile(*args, **kwargs)
        raise KeyboardInterrupt()

    def fail_quarantine(*args: object, **kwargs: object) -> None:
        raise RecoveryError("E_QUARANTINE")

    monkeypatch.setattr(recovery_ops, "_reconcile_candidate", reconcile_then_interrupt)
    monkeypatch.setattr(recovery_ops, "_quarantine_owned_output", fail_quarantine)
    with pytest.raises(RecoveryError, match="E_QUARANTINE"):
        _build(databases)


def test_build_never_creates_a_missing_live_database(
    databases: dict[str, Path],
) -> None:
    _plan(databases)
    missing_live = databases["root"] / "mistyped-live.db"

    with pytest.raises(RecoveryError, match="E_SOURCE_PATH"):
        build_candidate(
            live_db=missing_live,
            backup_db=databases["backup"],
            corroborating_backup=databases["corroborating"],
            expected_count=3,
            manifest=databases["manifest"],
            candidate_db=databases["candidate"],
            safety_backup=databases["safety"],
        )

    assert not missing_live.exists()
    assert not databases["candidate"].exists()
    assert not databases["safety"].exists()


def test_candidate_vector_knn_real_k1_fast_path_uses_production_verifier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "vec-filter.db"
    connection = _connect(database)
    connection.execute(
        "CREATE VIRTUAL TABLE vec_chunks_v2 USING vec0("
        "note_id TEXT primary key, embedding FLOAT[4])"
    )
    connection.executemany(
        "INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)",
        [
            ("candidate", "[1,2,3,4]"),
            ("survivor", "[4,3,2,1]"),
        ],
    )
    query_embedding = connection.execute(
        "SELECT embedding FROM vec_chunks_v2 WHERE note_id = 'candidate'"
    ).fetchone()[0]
    real_query = recovery_ops._candidate_vector_knn_rows
    attempts: list[int] = []

    def record_real_query(
        query_connection: sqlite3.Connection,
        embedding: object,
        candidate_id: str,
        *,
        k: int,
    ) -> list[sqlite3.Row]:
        attempts.append(k)
        return real_query(
            query_connection,
            embedding,
            candidate_id,
            k=k,
        )

    monkeypatch.setattr(
        recovery_ops,
        "_candidate_vector_knn_rows",
        record_real_query,
    )
    recovery_ops._require_candidate_vector_knn_hit(
        connection,
        query_embedding,
        "candidate",
    )
    connection.close()

    assert attempts == [1]


def test_candidate_vector_knn_retries_k2_after_k1_miss_with_real_query(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "vec-filter-fallback.db"
    connection = _connect(database)
    connection.execute(
        "CREATE VIRTUAL TABLE vec_chunks_v2 USING vec0("
        "note_id TEXT primary key, embedding FLOAT[4])"
    )
    connection.executemany(
        "INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)",
        [
            ("candidate", "[1,2,3,4]"),
            ("survivor", "[1,2,3,4]"),
        ],
    )
    query_embedding = connection.execute(
        "SELECT embedding FROM vec_chunks_v2 WHERE note_id = 'candidate'"
    ).fetchone()[0]
    real_query = recovery_ops._candidate_vector_knn_rows
    attempts: list[int] = []

    def miss_k1_then_query_real_vec0(
        query_connection: sqlite3.Connection,
        embedding: object,
        candidate_id: str,
        *,
        k: int,
    ) -> list[sqlite3.Row]:
        attempts.append(k)
        if k == 1:
            return []
        return real_query(
            query_connection,
            embedding,
            candidate_id,
            k=k,
        )

    monkeypatch.setattr(
        recovery_ops,
        "_candidate_vector_knn_rows",
        miss_k1_then_query_real_vec0,
    )
    recovery_ops._require_candidate_vector_knn_hit(
        connection,
        query_embedding,
        "candidate",
    )
    connection.close()

    assert attempts == [1, 2]


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([], id="empty"),
        pytest.param([("other", 0.0)], id="wrong-id"),
        pytest.param(
            [("candidate", 0.0), ("candidate", 0.0)],
            id="multiple",
        ),
        pytest.param([("candidate",)], id="short-row"),
        pytest.param([("candidate", 0.0, "extra")], id="long-row"),
        pytest.param([("candidate", float("nan"))], id="nan"),
        pytest.param([("candidate", float("inf"))], id="infinity"),
        pytest.param([("candidate", -1e-12)], id="negative"),
        pytest.param([("candidate", 1.000001e-6)], id="above-tolerance"),
        pytest.param([("candidate", "0")], id="text"),
        pytest.param([("candidate", b"0")], id="blob"),
        pytest.param([("candidate", False)], id="bool"),
    ],
)
def test_exact_candidate_vector_hit_rejects_malformed_or_inexact_rows(
    rows: list[tuple[object, ...]],
) -> None:
    assert not recovery_ops._has_exact_candidate_vector_hit(rows, "candidate")


@pytest.mark.parametrize("distance", [0, 0.0, 5e-7, 1e-6])
def test_exact_candidate_vector_hit_accepts_native_numeric_bounds(
    distance: int | float,
) -> None:
    assert recovery_ops._has_exact_candidate_vector_hit(
        [("candidate", distance)],
        "candidate",
    )


def test_candidate_vector_knn_two_misses_fail_closed_and_quarantine_build(
    databases: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _plan(databases)
    attempts: list[int] = []

    def miss_both_queries(
        connection: sqlite3.Connection,
        embedding: object,
        candidate_id: str,
        *,
        k: int,
    ) -> list[sqlite3.Row]:
        attempts.append(k)
        return []

    monkeypatch.setattr(
        recovery_ops,
        "_candidate_vector_knn_rows",
        miss_both_queries,
    )
    with pytest.raises(RecoveryError, match="E_VERIFY_VECTOR_KNN"):
        _build(databases)

    assert attempts == [1, 2]
    assert not databases["candidate"].exists()
    assert not databases["safety"].exists()
    assert len(_quarantined_candidates(databases)) == 1
    assert len(_quarantined_safety_backups(databases)) == 1


def test_candidate_note_id_conflict_blocks_before_outputs(databases: dict[str, Path]) -> None:
    _plan(databases)
    connection = _connect(databases["live"])
    placeholders = ",".join("?" for _ in NOTE_COLUMNS)
    connection.execute(
        f"INSERT INTO notes ({','.join(NOTE_COLUMNS)}) VALUES ({placeholders})",
        _note("a1", "reused", "divergent", "[]"),
    )
    connection.commit()
    connection.close()

    with pytest.raises(RecoveryError, match="E_ID_CONFLICT"):
        _build(databases)
    assert not databases["candidate"].exists()
    assert not databases["safety"].exists()


@pytest.mark.parametrize("fault_after", ["notes", "chunks", "vectors", "links"])
def test_all_fault_injections_rollback_candidate_domain_writes(
    databases: dict[str, Path], fault_after: str
) -> None:
    _plan(databases)
    with pytest.raises(RecoveryError, match="E_FAULT_INJECTED"):
        _build(databases, fault_after=fault_after)

    assert not databases["candidate"].exists()
    quarantined = _quarantined_candidates(databases)
    assert len(quarantined) == 1
    assert not databases["safety"].exists()
    quarantined_safety = _quarantined_safety_backups(databases)
    assert len(quarantined_safety) == 1
    _assert_tables_equal(quarantined[0], quarantined_safety[0])
    connection = _connect(quarantined[0])
    assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    connection.close()


def test_cli_stdout_and_stderr_are_aggregate_metadata_only(
    databases: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = main(
        [
            "plan",
            "--live-db",
            str(databases["live"]),
            "--backup-db",
            str(databases["backup"]),
            "--corroborating-backup",
            str(databases["corroborating"]),
            "--expected-count",
            "3",
            "--manifest-out",
            str(databases["manifest"]),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert set(payload) == {
        "status",
        "expected_count",
        "candidate_count",
        "affected_link_count",
        "manifest_sha256",
    }
    _assert_no_private_text(captured.out, payload)

    exit_code = main(
        [
            "build-candidate",
            "--live-db",
            str(databases["live"]),
            "--backup-db",
            str(databases["backup"]),
            "--corroborating-backup",
            str(databases["corroborating"]),
            "--expected-count",
            "3",
            "--manifest",
            str(databases["manifest"]),
            "--candidate-db",
            str(databases["candidate"]),
            "--safety-backup",
            str(databases["safety"]),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert set(payload) == {
        "status",
        "expected_count",
        "candidate_count",
        "affected_link_count",
        "manifest_sha256",
        "writes",
        "deltas",
    }
    assert payload["writes"] > 0
    assert set(payload["deltas"]) == {
        "notes",
        "chunks",
        "links",
        "links_archive",
        "vec_chunks_v2",
    }
    _assert_no_private_text(captured.out, payload)

    exit_code = main(
        [
            "verify",
            "--db",
            str(databases["candidate"]),
            "--baseline-db",
            str(databases["safety"]),
            "--backup-db",
            str(databases["backup"]),
            "--corroborating-backup",
            str(databases["corroborating"]),
            "--expected-count",
            "3",
            "--manifest",
            str(databases["manifest"]),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert set(payload) == {
        "status",
        "expected_count",
        "candidate_count",
        "affected_link_count",
        "manifest_sha256",
        "deltas",
    }
    _assert_no_private_text(captured.out, payload)

    second_manifest = databases["root"] / "second-manifest.json"
    exit_code = main(
        [
            "plan",
            "--live-db",
            str(databases["live"]),
            "--backup-db",
            str(databases["backup"]),
            "--corroborating-backup",
            str(databases["corroborating"]),
            "--expected-count",
            "99",
            "--manifest-out",
            str(second_manifest),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == ""
    error_payload = json.loads(captured.err)
    assert error_payload["status"] == "error:E_EXPECTED_COUNT"
    _assert_no_private_text(captured.err, error_payload)


def test_cli_quarantine_failure_has_distinct_exit_code(
    databases: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _plan(databases)

    def fail_build(**kwargs: object) -> dict[str, object]:
        raise RecoveryError("E_QUARANTINE")

    monkeypatch.setattr(recovery_ops, "build_candidate", fail_build)
    exit_code = main(
        [
            "build-candidate",
            "--live-db",
            str(databases["live"]),
            "--backup-db",
            str(databases["backup"]),
            "--corroborating-backup",
            str(databases["corroborating"]),
            "--expected-count",
            "3",
            "--manifest",
            str(databases["manifest"]),
            "--candidate-db",
            str(databases["candidate"]),
            "--safety-backup",
            str(databases["safety"]),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 4
    assert captured.out == ""
    assert json.loads(captured.err)["status"] == "error:E_QUARANTINE"


def test_cli_error_metadata_rejects_tampered_manifest_counts(
    databases: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _plan(databases)
    manifest = json.loads(databases["manifest"].read_text())
    manifest["candidate_count"] = 999
    databases["manifest"].write_text(json.dumps(manifest))

    def fail_build(**kwargs: object) -> dict[str, object]:
        raise RecoveryError("E_INTERNAL")

    monkeypatch.setattr(recovery_ops, "build_candidate", fail_build)
    exit_code = main(
        [
            "build-candidate",
            "--live-db",
            str(databases["live"]),
            "--backup-db",
            str(databases["backup"]),
            "--corroborating-backup",
            str(databases["corroborating"]),
            "--expected-count",
            "3",
            "--manifest",
            str(databases["manifest"]),
            "--candidate-db",
            str(databases["candidate"]),
            "--safety-backup",
            str(databases["safety"]),
        ]
    )
    captured = capsys.readouterr()
    error_payload = json.loads(captured.err)

    assert exit_code == 2
    assert captured.out == ""
    assert error_payload["candidate_count"] == 0
    assert error_payload["affected_link_count"] == 0
    assert error_payload["manifest_sha256"] == ""


def test_already_restored_replay_is_zero_write_and_creates_no_outputs(
    databases: dict[str, Path]
) -> None:
    _plan(databases)
    _build(databases)
    replay_candidate = databases["root"] / "replay-candidate.db"
    replay_safety = databases["root"] / "replay-safety.db"

    result = build_candidate(
        live_db=databases["candidate"],
        backup_db=databases["backup"],
        corroborating_backup=databases["corroborating"],
        expected_count=3,
        manifest=databases["manifest"],
        candidate_db=replay_candidate,
        safety_backup=replay_safety,
    )

    assert result["status"] == "already_restored"
    assert result["writes"] == 0
    assert not replay_candidate.exists()
    assert not replay_safety.exists()
