"""Unit tests for scripts/reembed_all.py.

Local Python may be 3.9; production is 3.12. These tests avoid ONNX and
sqlite-vec (neither is required for the pure helpers under test).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import reembed_all as R  # noqa: E402
from brain.utils.embeddings import build_embed_text  # noqa: E402


# ---------------------------------------------------------------------------
# build_embed_text is the embed input (not a hand-rolled truncation)
# ---------------------------------------------------------------------------


def test_script_exports_same_build_embed_text():
    """Script must use the shared helper, not a private copy."""
    assert R.build_embed_text is build_embed_text
    assert R.OLD_BODY_WINDOW == 500
    assert R.EMBED_TEXT_MAX_CHARS >= 1100 or R.EMBED_TEXT_MAX_CHARS > 0


def test_embed_note_row_uses_build_embed_text_for_input():
    """The string passed to embed() must be build_embed_text(title, body)."""
    seen: List[str] = []

    def fake_build(title, body, **kwargs):
        out = f"BUILT::{title}::{body}"
        return out

    def fake_embed(text):
        seen.append(text)
        return [0.1] * 384

    note_id, payload = R.embed_note_row(
        "n1",
        "Hello",
        "world body",
        embed_fn=fake_embed,
        build_fn=fake_build,
    )
    assert note_id == "n1"
    assert seen == ["BUILT::Hello::world body"]
    assert json.loads(payload) == [0.1] * 384


def test_embed_note_row_default_build_matches_canonical_window():
    """Default build_fn is the real build_embed_text (windowed title+body)."""
    captured: List[str] = []

    def fake_embed(text):
        captured.append(text)
        return [0.0] * 384

    long_body = "x" * 5000
    R.embed_note_row("n2", "Title", long_body, embed_fn=fake_embed)
    assert len(captured) == 1
    expected = build_embed_text("Title", long_body)
    assert captured[0] == expected
    assert len(captured[0]) <= R.EMBED_TEXT_MAX_CHARS


# ---------------------------------------------------------------------------
# corpus coverage (BEFORE 500 vs AFTER window)
# ---------------------------------------------------------------------------


def test_corpus_coverage_old_vs_new_window():
    bodies = ["a" * 100, "b" * 800, "c" * 2000]  # 100+800+2000 = 2900
    before_pct, before_cov, total = R.corpus_coverage(bodies, R.OLD_BODY_WINDOW)
    after_pct, after_cov, total2 = R.corpus_coverage(bodies, 1100)
    assert total == total2 == 2900
    # min(100,500)+min(800,500)+min(2000,500) = 100+500+500 = 1100
    assert before_cov == 1100
    # min(100,1100)+min(800,1100)+min(2000,1100) = 100+800+1100 = 2000
    assert after_cov == 2000
    assert after_pct > before_pct
    assert abs(before_pct - 100.0 * 1100 / 2900) < 1e-9


def test_corpus_coverage_empty():
    assert R.corpus_coverage([], 500) == (0.0, 0, 0)
    assert R.corpus_coverage([None, ""], 500) == (0.0, 0, 0)


# ---------------------------------------------------------------------------
# verification rejects mismatched row counts
# ---------------------------------------------------------------------------


class _Cursor:
    def __init__(self, rows: Sequence[Any]):
        self._rows = list(rows)

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeVerifyConn:
    """Minimal stand-in for verify_reembed SQL surface."""

    def __init__(
        self,
        *,
        integrity: str = "ok",
        notes: int = 10,
        vec: int = 10,
        dangling: int = 0,
        sample: Optional[Tuple[str, str]] = ("note-1", "[0.0]"),
        knn_dists: Optional[Sequence[float]] = (0.0, 0.1, 0.2),
    ):
        self.integrity = integrity
        self.notes = notes
        self.vec = vec
        self.dangling = dangling
        self.sample = sample
        self.knn_dists = list(knn_dists) if knn_dists is not None else []

    def execute(self, sql, params=()):
        s = " ".join(sql.split()).lower()
        if "pragma integrity_check" in s:
            return _Cursor([(self.integrity,)])
        if "count(*) from notes" in s:
            return _Cursor([(self.notes,)])
        if "count(*) from vec_chunks_v2" in s and "left join" not in s:
            return _Cursor([(self.vec,)])
        if "left join notes" in s and "is null" in s:
            return _Cursor([(self.dangling,)])
        if "select note_id, embedding from vec_chunks_v2 limit 1" in s:
            return _Cursor([self.sample] if self.sample else [])
        if "embedding match" in s:
            rows = [(f"n{i}", d) for i, d in enumerate(self.knn_dists)]
            return _Cursor(rows)
        raise AssertionError(f"unexpected SQL in fake conn: {sql!r}")


def test_verify_rejects_mismatched_row_count():
    con = _FakeVerifyConn(notes=10, vec=7)
    failures = R.verify_reembed(con, expected_vec_count=10)
    assert any("count" in f.lower() or "!=" in f for f in failures)
    assert any("7" in f and "10" in f for f in failures)


def test_verify_rejects_dangling_rows():
    con = _FakeVerifyConn(dangling=3)
    failures = R.verify_reembed(con, expected_vec_count=10)
    assert any("dangling" in f for f in failures)


def test_verify_rejects_non_ascending_knn():
    con = _FakeVerifyConn(knn_dists=(0.0, 0.5, 0.2))
    failures = R.verify_reembed(con, expected_vec_count=10)
    assert any("KNN" in f or "knn" in f.lower() for f in failures)


def test_verify_ok_when_counts_match_and_knn_ascending():
    con = _FakeVerifyConn(notes=5, vec=5, dangling=0, knn_dists=(0.0, 0.05, 0.1))
    failures = R.verify_reembed(con, expected_vec_count=5)
    assert failures == []


def test_verify_rejects_bad_integrity():
    con = _FakeVerifyConn(integrity="*** in database main ***")
    failures = R.verify_reembed(con, expected_vec_count=10)
    assert any("integrity" in f for f in failures)


# ---------------------------------------------------------------------------
# VEC DDL shape (384-dim, note_id primary key)
# ---------------------------------------------------------------------------


def test_vec_ddl_preserves_schema():
    ddl = " ".join(R.VEC_DDL.split())
    assert "vec0" in ddl
    assert "note_id TEXT primary key" in ddl
    assert "embedding FLOAT[384]" in ddl
