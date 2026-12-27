"""Regression guards for the unattended duplicate-lint data-loss path."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest

import brain.api.lint as lint_mod
import brain.workers._state_helper as state_helper
import brain.workers.lint_worker as lint_worker


@pytest.mark.parametrize("scope", ["full", "deep"])
def test_duplicate_lint_is_report_only(monkeypatch, scope: str) -> None:
    candidates = [
        {"keep": "note-a", "remove": "note-b"},
        {"keep": "note-a", "remove": "note-c"},
    ]
    monkeypatch.setattr(lint_mod, "_find_orphans", lambda: [])
    monkeypatch.setattr(lint_mod, "_find_stale", lambda: [])
    monkeypatch.setattr(lint_mod, "_count_tombstoned_vectors", lambda: 0)
    monkeypatch.setattr(lint_mod, "_count_tombstoned_chunks", lambda: 0)
    monkeypatch.setattr(lint_mod, "_find_duplicates", lambda: candidates)
    monkeypatch.setattr(lint_mod, "_find_missing_links", lambda: [])

    watermarks: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        state_helper,
        "save_watermark",
        lambda name, payload: watermarks.append((name, payload)),
    )

    result = asyncio.run(lint_mod.run_lint(lint_mod.LintRequest(scope=scope)))

    assert result["duplicates"] == 2
    assert result["fixed"] == 0
    assert result["duplicate_action"] == "report_only"
    assert watermarks == [(f"lint:{scope}", result)]


def test_runtime_has_no_destructive_note_delete_primitive() -> None:
    source = Path(lint_mod.__file__).read_text(encoding="utf-8")

    assert "_merge_duplicate" not in source
    assert "DELETE FROM notes" not in source
    assert "DELETE FROM chunks" not in source
    assert "DELETE FROM vec_chunks_v2" not in source
    assert not hasattr(lint_mod, "write_query")

    runtime_sources = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted(Path("brain").rglob("*.py"))
    )
    assert "DELETE FROM NOTES" not in runtime_sources.upper()


def test_overdue_worker_runs_full_and_deep_through_report_only_api(monkeypatch) -> None:
    class StopAfterOneTick(RuntimeError):
        pass

    scopes: list[str] = []

    async def fake_run(req: lint_mod.LintRequest) -> dict[str, object]:
        scopes.append(req.scope)
        return {
            "scope": req.scope,
            "fixed": 0,
            "duplicates": 2,
            "duplicate_action": "report_only",
        }

    async def stop_sleep(_seconds: float) -> None:
        raise StopAfterOneTick

    monkeypatch.setattr(lint_worker, "get_watermark", lambda _name: object())
    monkeypatch.setattr(
        lint_worker,
        "_seconds_since",
        lambda name: 0.0 if name == "lint:quick" else float("inf"),
    )
    monkeypatch.setattr(lint_worker, "save_watermark", lambda *args, **kwargs: None)
    monkeypatch.setattr(lint_mod, "run_lint", fake_run)
    monkeypatch.setenv("WORKER_STARTUP_GRACE_SEC", "0")
    monkeypatch.setattr(lint_worker.asyncio, "sleep", stop_sleep)

    with pytest.raises(StopAfterOneTick):
        asyncio.run(lint_worker.lint_loop())

    assert scopes == ["full", "deep"]


@pytest.mark.parametrize("scope", ["full", "deep"])
def test_full_and_deep_lint_preserve_divergent_same_title_rows(
    monkeypatch, tmp_path, scope: str
) -> None:
    db_path = tmp_path / "brain.db"
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(Path("brain/schema.sql").read_text(encoding="utf-8"))
    conn.execute(
        "CREATE TABLE vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding BLOB)"
    )
    rows = [
        (
            "note-a",
            "Same title",
            "general",
            "first payload",
            '["subject:first"]',
            4.0,
            0,
            "2026-08-31T00:00:00+00:00",
            "2026-08-31T00:00:00+00:00",
            "codex",
            None,
            None,
        ),
        (
            "note-b",
            " same TITLE ",
            "general",
            "second payload",
            '["subject:second"]',
            5.0,
            0,
            "2026-08-31T00:01:00+00:00",
            "2026-08-31T00:01:00+00:00",
            "claude",
            "https://example.invalid/source",
            "2026-12-31",
        ),
        (
            "hub",
            "Hub",
            "hubs",
            "anchor",
            "[]",
            10.0,
            0,
            "2026-08-31T00:00:00+00:00",
            "2026-08-31T00:00:00+00:00",
            "human",
            None,
            None,
        ),
    ]
    conn.executemany(
        """INSERT INTO notes
             (id, title, category, body, tags, strength, is_cluster,
              created_at, updated_at, provenance, source_url, valid_until)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    conn.executemany(
        "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
        [(r[0], r[1], r[3], r[4]) for r in rows],
    )
    conn.executemany(
        "INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)",
        [(r[0], f"vector:{r[0]}".encode()) for r in rows],
    )
    conn.executemany(
        """INSERT INTO links
             (source_id, target_id, relation, created_at, provenance)
           VALUES (?, 'hub', 'related_to', '2026-08-31T00:00:00+00:00', 'manual')""",
        [("note-a",), ("note-b",)],
    )
    conn.commit()

    def snapshot() -> dict[str, list[tuple]]:
        return {
            "notes": conn.execute("SELECT * FROM notes ORDER BY id").fetchall(),
            "chunks": conn.execute(
                "SELECT note_id, title, body, tags FROM chunks ORDER BY note_id"
            ).fetchall(),
            "vectors": conn.execute(
                "SELECT note_id, embedding FROM vec_chunks_v2 ORDER BY note_id"
            ).fetchall(),
            "links": conn.execute("SELECT * FROM links ORDER BY id").fetchall(),
        }

    before = snapshot()

    def local_read(sql: str, params: tuple = ()) -> list[dict[str, object]]:
        return [dict(row) for row in conn.execute(sql, params).fetchall()]

    def local_write(sql: str, params: tuple = ()) -> int:
        cursor = conn.execute(sql, params)
        conn.commit()
        return cursor.lastrowid

    monkeypatch.setattr(lint_mod, "read_query", local_read)
    monkeypatch.setattr(state_helper, "write_query", local_write)
    try:
        result = asyncio.run(lint_mod.run_lint(lint_mod.LintRequest(scope=scope)))
        after = snapshot()
    finally:
        conn.close()

    assert result["duplicates"] == 1
    assert result["duplicate_action"] == "report_only"
    assert result["fixed"] == 0
    assert after == before
