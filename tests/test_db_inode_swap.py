# tests/test_db_inode_swap.py
"""Regression: a swapped brain.db must not strand a long-running process.

Renaming the file leaves existing handles on the old inode. The worker
must close that handle and open the current database before its next query.

Exercises `_reconnect_if_swapped` directly rather than `get_connection`: the
latter calls `enable_load_extension`, which the macOS system python's sqlite3
is built without.
"""
from __future__ import annotations

import pytest
import sqlite3

import brain.database as db


def _seed(tmp_path, monkeypatch, value: str):
    """Point brain.database at a fresh DB and prime the thread-local cache."""
    db_path = tmp_path / "brain.db"
    con = sqlite3.connect(str(db_path))
    con.execute("CREATE TABLE t (v TEXT)")
    con.execute("INSERT INTO t (v) VALUES (?)", (value,))
    con.commit()
    con.close()

    monkeypatch.setattr(db, "DB_PATH", db_path, raising=False)
    monkeypatch.setattr(db, "_INODE_CHECK_INTERVAL_SECONDS", 0.0, raising=False)

    db._local.conn = sqlite3.connect(str(db_path))
    db._local.conn_inode = db._current_inode()
    db._local.inode_checked_at = 0.0
    return db_path


def test_drops_handle_after_db_file_swapped(tmp_path, monkeypatch):
    db_path = _seed(tmp_path, monkeypatch, "old")
    held_before = db._local.conn
    ino_before = db._local.conn_inode

    # Simulate the veclean swap: rename the live DB aside, put a different
    # file at the SAME path.
    db_path.rename(tmp_path / "brain.db.bak-pre-veclean")
    new = sqlite3.connect(str(db_path))
    new.execute("CREATE TABLE t (v TEXT)")
    new.execute("INSERT INTO t (v) VALUES ('new')")
    new.commit()
    new.close()
    assert db._current_inode() != ino_before, "test setup: inode must change"

    db._reconnect_if_swapped()

    assert db._local.conn is None, (
        "The connection still points to the renamed database"
    )
    # And the live file is what a reopen would now read.
    assert [r[0] for r in sqlite3.connect(str(db_path)).execute("SELECT v FROM t")] == ["new"]
    held_before.close()


def test_keeps_handle_when_file_unchanged(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, "same")
    held = db._local.conn
    db._reconnect_if_swapped()
    assert db._local.conn is held, "must not churn connections needlessly"
    held.close()


def test_keeps_handle_when_path_missing_mid_swap(tmp_path, monkeypatch):
    """Between the two `mv`s the path briefly does not exist. Dropping the
    handle then would be pointless churn; hold it until a real file appears."""
    db_path = _seed(tmp_path, monkeypatch, "x")
    held = db._local.conn
    db_path.unlink()

    db._reconnect_if_swapped()

    assert db._local.conn is held
    held.close()


def test_identity_includes_device_not_just_inode(tmp_path, monkeypatch):
    """Round-2 finding #7/#10: inode numbers are unique only WITHIN a device.
    Identity must be (st_dev, st_ino) or a cross-filesystem retarget with a
    colliding inode number reads as 'unchanged'."""
    db_path = tmp_path / "brain.db"
    sqlite3.connect(str(db_path)).close()
    monkeypatch.setattr(db, "DB_PATH", db_path, raising=False)
    ident = db._current_inode()
    assert isinstance(ident, tuple) and len(ident) == 2, (
        f"identity must be (st_dev, st_ino), got {ident!r}"
    )


def test_transaction_refuses_to_commit_to_a_swapped_file(tmp_path, monkeypatch):
    """Round-2 finding #3: `mv` mid-transaction leaves the handle bound to the
    renamed inode. A plain commit would SUCCEED against the wrong file, so the
    writes vanish from the live DB with no error anywhere."""
    db_path = _seed(tmp_path, monkeypatch, "old")

    with pytest.raises(db.DatabaseSwappedError):
        with db.transaction() as conn:
            conn.execute("INSERT INTO t (v) VALUES ('written-mid-swap')")
            # The swap lands while the transaction is open.
            db_path.rename(tmp_path / "brain.db.bak-mid-txn")
            new = sqlite3.connect(str(db_path))
            new.execute("CREATE TABLE t (v TEXT)")
            new.commit()
            new.close()

    # The live DB must not contain the write, and must not have been corrupted.
    live = sqlite3.connect(str(db_path))
    assert [r[0] for r in live.execute("SELECT v FROM t")] == []
    live.close()


def test_ingest_queue_has_event_timestamp_columns(tmp_path, monkeypatch):
    """processing_started_at / failed_at must exist after schema init.

    ingest_queue.created_at is the ENQUEUE time and cannot date a state
    transition: a replayed row (created_at months old) claimed seconds ago by
    a healthy worker read as stuck for 1973h, and a failure occurring today on
    an old row fell outside every recent-failures window.
    """
    import sqlite3 as s3
    from pathlib import Path

    schema = (Path(__file__).resolve().parent.parent / "brain" / "schema.sql").read_text()
    con = s3.connect(":memory:")
    con.executescript(schema)
    cols = {r[1] for r in con.execute("PRAGMA table_info(ingest_queue)")}
    assert "processing_started_at" in cols
    assert "failed_at" in cols
    con.close()
