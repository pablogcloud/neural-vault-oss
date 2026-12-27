"""Toolbox pack/repos/when_task columns: additive, idempotent, lookup-safe."""
from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

from brain.migrate import _ensure_toolbox_pack_columns


REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA = (REPO_ROOT / "brain" / "schema.sql").read_text()

_OLD_TOOLBOX_DDL = """
CREATE TABLE toolbox (
    id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    name TEXT NOT NULL,
    description TEXT,
    usage_pattern TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    notes TEXT
);
"""


def _toolbox_cols(con) -> set:
    return {r[1] for r in con.execute("PRAGMA table_info(toolbox)")}


def test_schema_sql_declares_pack_columns():
    con = sqlite3.connect(":memory:")
    con.executescript(SCHEMA)
    cols = _toolbox_cols(con)
    assert {"pack", "repos", "when_task"} <= cols
    row = con.execute(
        "INSERT INTO toolbox (id, category, name) VALUES ('t1', 'skill', 'x')"
    )
    del row
    got = con.execute("SELECT pack, repos, when_task FROM toolbox WHERE id='t1'").fetchone()
    assert got == (None, None, None)
    count_before = con.execute("SELECT COUNT(*) FROM toolbox").fetchone()[0]
    # Re-running schema.sql must not drop or rebuild.
    con.executescript(SCHEMA)
    assert con.execute("SELECT COUNT(*) FROM toolbox").fetchone()[0] == count_before
    con.close()


def test_ensure_toolbox_pack_columns_idempotent_on_legacy_table():
    con = sqlite3.connect(":memory:")
    con.executescript(_OLD_TOOLBOX_DDL)
    con.execute(
        "INSERT INTO toolbox (id, category, name, description) VALUES ('mcp_server:local-agents', 'mcp_server', 'local-agents', 'keep me')"
    )
    con.commit()
    assert "pack" not in _toolbox_cols(con)

    _ensure_toolbox_pack_columns(con)
    _ensure_toolbox_pack_columns(con)
    cols = _toolbox_cols(con)
    assert {"pack", "repos", "when_task"} <= cols
    row = con.execute(
        "SELECT description, pack, repos, when_task FROM toolbox WHERE id=?",
        ("mcp_server:local-agents",),
    ).fetchone()
    assert row[0] == "keep me"
    assert row[1] is None and row[2] is None and row[3] is None
    assert con.execute("SELECT COUNT(*) FROM toolbox").fetchone()[0] == 1
    con.close()


def test_lookup_survives_null_pack_columns(monkeypatch):
    from brain.api import toolbox as tb

    rows = [
        {
            "id": "skill:x",
            "name": "alpha",
            "category": "skill",
            "status": "active",
            "description": None,
            "usage_pattern": None,
            "notes": None,
            "pack": None,
            "repos": None,
            "when_task": None,
        }
    ]

    monkeypatch.setattr(tb, "read_query", lambda *a, **k: rows)
    monkeypatch.setattr(tb, "embed", lambda text: [1.0, 0.0])
    monkeypatch.setattr(tb, "cosine_similarity", lambda a, b: 1.0)

    out = asyncio.run(tb.toolbox_lookup("alpha", limit=5))
    assert out[0]["id"] == "skill:x"
    assert out[0]["pack"] is None


def test_scanner_sets_pack_on_toolbox_only(monkeypatch):
    from brain.workers import toolbox_scanner as scanner

    writes = []

    def fake_write(sql, params=()):
        writes.append((" ".join(sql.split()), params))
        return 1

    monkeypatch.setattr(scanner, "write_query", fake_write)
    scanner._set_toolbox_pack("skill:impeccable", "skill")
    assert writes
    sql, params = writes[0]
    assert "UPDATE toolbox" in sql
    assert "notes" not in sql.lower() or "UPDATE notes" not in sql
    assert "UPDATE notes" not in sql
    assert params[0] == "skill"
    assert params[1] == "skill:impeccable"
