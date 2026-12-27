# tests/test_vec_knn_shared.py
"""Shared sqlite-vec KNN ladder — used by search, link_worker, and anchor."""
from __future__ import annotations

import sqlite3
import sys

import pytest

from brain.utils import vec_knn as vec_knn_mod
from brain.utils.vec_knn import vec_health, vec_knn
from brain.api import search as search_mod
from brain.api.search import _vec_knn, vec_health as search_vec_health


class _FakeCursor:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeConn:
    """Mimics sqlite-vec 0.1.1: raises OperationalError for k >= fail_at."""

    def __init__(self, fail_at_k, stored=None):
        self.fail_at_k = fail_at_k
        self.attempts = []
        self.stored = stored or {}

    def execute(self, sql, params=()):
        s = " ".join(sql.split()).lower()
        if "from vec_chunks_v2 where note_id" in s:
            note_id = params[0]
            emb = self.stored.get(note_id)
            if emb is None:
                return _FakeCursor([])
            return _FakeCursor([(emb,)])
        # KNN path: (emb, k)
        _emb, k = params
        self.attempts.append(k)
        if k >= self.fail_at_k:
            raise sqlite3.OperationalError("unknown error")
        # Return (note_id, distance) including a self-hit when source is known
        rows = [(f"note_{i}", 0.1 * i) for i in range(k)]
        return _FakeCursor(rows)


def _reset():
    vec_knn_mod._VEC_HEALTH.update(
        {"ok": True, "degraded_events": 0, "hard_failures": 0, "last_error": None}
    )


def test_search_reexports_same_health_and_helper():
    """lint.py reads vec_health from search; must share process state."""
    _reset()
    assert search_mod._VEC_HEALTH is vec_knn_mod._VEC_HEALTH
    conn = _FakeConn(fail_at_k=7)
    rows = _vec_knn(conn, [0.0] * 4, 16)
    assert len(rows) == 6
    assert search_vec_health()["degraded_events"] == 1
    assert vec_health()["degraded_events"] == 1


def test_ladder_degrades_and_counts():
    _reset()
    conn = _FakeConn(fail_at_k=7)
    rows = vec_knn(conn, [0.1] * 4, 16)
    assert conn.attempts == [16, 8, 6]
    assert len(rows) == 6
    assert rows[0] == ("note_0", 0.0)
    h = vec_health()
    assert h["degraded_events"] == 1
    assert h["ok"] is True
    assert h["hard_failures"] == 0


def test_ladder_hard_failure():
    _reset()
    conn = _FakeConn(fail_at_k=0)
    rows = vec_knn(conn, [0.0] * 4, 16)
    assert rows == []
    h = vec_health()
    assert h["ok"] is False
    assert h["hard_failures"] == 1
    assert "OperationalError" in (h["last_error"] or "")


def test_accepts_json_string_embedding():
    """link_worker passes a pre-serialized JSON list string."""
    _reset()
    conn = _FakeConn(fail_at_k=999)
    rows = vec_knn(conn, "[0.1, 0.2, 0.3]", 4)
    assert len(rows) == 4
    assert conn.attempts == [4]


def test_link_worker_shape_filters_self(monkeypatch):
    """_vec_knn_candidates returns [(id, dist)] without the source note."""
    from brain.workers import link_worker as lw

    _reset()
    emb = "[0.0, 0.1]"
    # k+1 request; fail at large k so ladder serves k=8 then filter self
    conn = _FakeConn(fail_at_k=20, stored={"src": emb})

    # Inject rows that include self as first hit when KNN succeeds
    class _SelfConn(_FakeConn):
        def execute(self, sql, params=()):
            s = " ".join(sql.split()).lower()
            if "from vec_chunks_v2 where note_id" in s:
                return _FakeCursor([(emb,)])
            _emb, k = params
            self.attempts.append(k)
            if k >= self.fail_at_k:
                raise sqlite3.OperationalError("unknown error")
            # first row is self
            rows = [("src", 0.0)] + [(f"other_{i}", 0.05 * (i + 1)) for i in range(k - 1)]
            return _FakeCursor(rows)

    self_conn = _SelfConn(fail_at_k=20)
    monkeypatch.setattr(lw, "get_connection", lambda: self_conn)

    out = lw._vec_knn_candidates("src", k=5)
    assert all(isinstance(t, tuple) and len(t) == 2 for t in out)
    assert all(t[0] != "src" for t in out)
    assert len(out) <= 5
    # Ladder was engaged path still works when first k succeeds
    assert self_conn.attempts == [6]  # k+1


def test_link_worker_ladder_on_operational_error(monkeypatch):
    from brain.workers import link_worker as lw

    _reset()
    emb = "[0.0, 0.1]"

    class _DegradeConn(_FakeConn):
        def execute(self, sql, params=()):
            s = " ".join(sql.split()).lower()
            if "from vec_chunks_v2 where note_id" in s:
                return _FakeCursor([(emb,)])
            _emb, k = params
            self.attempts.append(k)
            if k >= 10:
                raise sqlite3.OperationalError("unknown error")
            rows = [("src", 0.0)] + [(f"c{i}", 0.1 * (i + 1)) for i in range(k - 1)]
            return _FakeCursor(rows)

    conn = _DegradeConn(fail_at_k=10)
    monkeypatch.setattr(lw, "get_connection", lambda: conn)
    out = lw._vec_knn_candidates("src", k=30)
    # requested k+1=31, ladder: 31 then fallbacks < 31: 16,8,... first ok is 8
    assert conn.attempts[0] == 31
    assert 8 in conn.attempts or any(a < 10 for a in conn.attempts)
    assert all(cid != "src" for cid, _ in out)
    assert vec_health()["degraded_events"] >= 1


def test_anchor_shape_filters_self_and_ladder():
    from brain.utils.anchor import _knn_candidates

    _reset()

    class _DegradeConn(_FakeConn):
        def execute(self, sql, params=()):
            _emb, k = params
            self.attempts.append(k)
            # Fail for k>=10 so requested kk=31 falls down the ladder.
            if k >= 10:
                raise sqlite3.OperationalError("unknown error")
            rows = [("self", 0.0)] + [(f"n{i}", 0.2 * (i + 1)) for i in range(k - 1)]
            return _FakeCursor(rows)

    conn = _DegradeConn(fail_at_k=10)
    out = _knn_candidates(conn, [0.0] * 4, note_id="self", k=30)
    assert all(isinstance(t, tuple) and len(t) == 2 for t in out)
    assert all(t[0] != "self" for t in out)
    assert len(out) <= 30
    assert all(isinstance(d, float) for _, d in out)
    assert conn.attempts[0] == 31  # k+1 for self slot
    assert vec_health()["degraded_events"] >= 1


@pytest.mark.skipif(
    sys.version_info < (3, 10),
    reason="brain.api.links uses PEP 604 'str | None' annotations; "
           "production runs 3.12, but a local 3.9 cannot import the module",
)
def test_decay_degrades_bad_timestamp_instead_of_failing_pass():
    """A malformed or naive last_traversed must not stop decay for every link.

    link_worker runs apply_decay every 15 min over the whole graph; the
    pre-batching implementation caught parse errors per-row and fell back to
    the never-traversed default. Regression guard for that behaviour.
    """
    import asyncio
    from datetime import datetime, timezone
    from unittest.mock import patch

    from brain.api import links as L

    rows = [
        # good, aware
        {"id": 1, "last_traversed": datetime.now(timezone.utc).isoformat(),
         "decay_factor": 1.0, "base_strength": 0.5, "reinforcement": 0.0},
        # malformed
        {"id": 2, "last_traversed": "not-a-timestamp",
         "decay_factor": 1.0, "base_strength": 0.5, "reinforcement": 0.0},
        # naive (no offset) -> aware/naive subtraction would TypeError
        {"id": 3, "last_traversed": "2026-07-26T05:00:00",
         "decay_factor": 1.0, "base_strength": 0.5, "reinforcement": 0.0},
    ]

    captured = {}

    class _Conn:
        def executemany(self, sql, params):
            captured["params"] = list(params)

    class _Txn:
        def __enter__(self):
            return _Conn()

        def __exit__(self, *a):
            return False

    with patch.object(L, "read_query", return_value=rows), \
         patch("brain.database.transaction", lambda: _Txn()):
        result = asyncio.run(L.apply_decay())

    assert result["updated"] == 3, "all rows must be updated, none skipped"
    assert len(captured["params"]) == 3
