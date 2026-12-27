# tests/test_search_metadata_notes.py
"""Unit tests for task-8 server fixes: cold-start freshness, vec KNN retry
ladder + health, agent-metadata resolution, and the notes read fallback.

Pure-logic tests — no live server. The full ranking gate (smoke-test note in
top 10) is verified in-container against the live DB before deploy.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from brain.api import search as search_mod
from brain.api.search import _freshness, _vec_knn, vec_health
from brain.api.ingest import _resolve_agent_metadata, _tag_value, ClassifiedIngestRequest
from brain.api.notes import _coerce_tags
from brain.api.notes import _tag_value as notes_tag_value


NOW = datetime(2026, 7, 5, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Cold-start freshness
# ---------------------------------------------------------------------------

def test_freshness_new_note_is_full():
    created = (NOW - timedelta(hours=2)).isoformat()
    assert _freshness(created, NOW) > 0.98


def test_freshness_half_window():
    created = (NOW - timedelta(days=7)).isoformat()
    assert _freshness(created, NOW, window_days=14.0) == pytest.approx(0.5, abs=0.02)


def test_freshness_past_window_is_zero():
    created = (NOW - timedelta(days=40)).isoformat()
    assert _freshness(created, NOW) == 0.0


def test_freshness_handles_naive_and_bad_input():
    assert _freshness(None, NOW) == 0.0
    assert _freshness("not-a-date", NOW) == 0.0
    # tz-naive ISO string must not raise
    assert _freshness("2026-07-04T00:00:00", NOW) > 0.0


# ---------------------------------------------------------------------------
# Vec KNN retry ladder + health
# ---------------------------------------------------------------------------

class _FakeCursor:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows


class _FakeConn:
    """Mimics sqlite-vec 0.1.1: raises OperationalError for k >= fail_at."""
    def __init__(self, fail_at_k):
        self.fail_at_k = fail_at_k
        self.attempts = []

    def execute(self, sql, params):
        _emb, k = params
        self.attempts.append(k)
        if k >= self.fail_at_k:
            raise sqlite3.OperationalError("unknown error")
        return _FakeCursor([(f"note_{i}", 0.1 * i) for i in range(k)])


def _reset_vec_health():
    search_mod._VEC_HEALTH.update(
        {"ok": True, "degraded_events": 0, "hard_failures": 0, "last_error": None}
    )


def test_vec_knn_no_degradation_when_k_works():
    _reset_vec_health()
    conn = _FakeConn(fail_at_k=999)
    rows = _vec_knn(conn, [0.0] * 384, 16)
    assert len(rows) == 16
    assert conn.attempts == [16]
    assert vec_health()["degraded_events"] == 0
    assert vec_health()["ok"] is True


def test_vec_knn_retries_smaller_k_on_error():
    _reset_vec_health()
    conn = _FakeConn(fail_at_k=7)  # like the real query A (fails at k>=7)
    rows = _vec_knn(conn, [0.0] * 384, 16)
    # ladder is [16, 8, 6, 4, 2, 1]; first success is k=6
    assert conn.attempts == [16, 8, 6]
    assert len(rows) == 6
    assert vec_health()["degraded_events"] == 1
    assert vec_health()["ok"] is True


def test_vec_knn_hard_failure_marks_unhealthy():
    _reset_vec_health()
    conn = _FakeConn(fail_at_k=0)  # every k fails
    rows = _vec_knn(conn, [0.0] * 384, 16)
    assert rows == []
    assert vec_health()["ok"] is False
    assert vec_health()["hard_failures"] == 1
    assert "OperationalError" in (vec_health()["last_error"] or "")


# ---------------------------------------------------------------------------
# Agent-metadata resolution (precedence: metadata > field > tag)
# ---------------------------------------------------------------------------

def _req(**kw):
    base = dict(content_hash="abcdef0123456789", title="T", body="B",
               primary_tag="subject:x")
    base.update(kw)
    return ClassifiedIngestRequest(**base)


def test_metadata_from_explicit_metadata_dict():
    req = _req(metadata={"provenance": "codex", "source_url": "https://a",
                         "valid_until": "2026-12-31"})
    assert _resolve_agent_metadata(req) == ("codex", "https://a", "2026-12-31")


def test_metadata_from_request_field_and_tags():
    req = _req(source_url="https://field",
               secondary_tags=["provenance:claude", "valid_until:2026-08-01"])
    prov, src, valid = _resolve_agent_metadata(req)
    # from tag workaround, canonicalized at write time (claude -> claude-code,
    # 2026-07-18 provenance-integrity pass)
    assert prov == "claude-code"
    assert src == "https://field"    # from explicit field
    assert valid == "2026-08-01"     # from tag workaround


def test_metadata_precedence_dict_over_tag():
    req = _req(metadata={"provenance": "human"},
               secondary_tags=["provenance:codex"])
    assert _resolve_agent_metadata(req)[0] == "human"


def test_source_url_precedence_dict_over_field():
    # Documented precedence is metadata-dict > explicit field.
    req = _req(source_url="https://field", metadata={"source_url": "https://dict"})
    assert _resolve_agent_metadata(req)[1] == "https://dict"


def test_metadata_all_absent_stamps_unknown():
    """Anonymous /ingest/classified writes get the 'unknown' sentinel, never
    NULL — /lint/run's unattributed_notes count depends on this."""
    assert _resolve_agent_metadata(_req()) == ("unknown", None, None)


def test_tag_value_helper():
    assert _tag_value(["provenance:codex", "x:y"], "provenance") == "codex"
    assert _tag_value(["valid_until:2026-08-01"], "provenance") is None
    assert _tag_value([], "provenance") is None


def test_tag_value_is_case_insensitive():
    """A caller-supplied `Provenance:codex` must resolve as a declared
    identity — not be ignored and then contradicted by the server's
    'unknown' sentinel stamp."""
    assert _tag_value(["Provenance:codex"], "provenance") == "codex"
    assert _tag_value(["PROVENANCE:grok"], "provenance") == "grok"


def test_sync_provenance_tags_rewrites_mixed_case():
    """A mixed-case `Provenance:x` tag is rewritten to the canonical value,
    not left to survive alongside it."""
    from brain.api.ingest import _sync_provenance_tags

    out = _sync_provenance_tags(["Provenance:old", "kind:lesson"], "codex")
    assert out == ["provenance:codex", "kind:lesson"]


# ---------------------------------------------------------------------------
# Notes read helpers (backward-compat fallback)
# ---------------------------------------------------------------------------

def test_coerce_tags_variants():
    assert _coerce_tags('["a", "b"]') == ["a", "b"]
    assert _coerce_tags(["a", "b"]) == ["a", "b"]
    assert _coerce_tags(None) == []
    assert _coerce_tags("garbage") == []


def test_notes_tag_value_fallback():
    assert notes_tag_value(["provenance:cron"], "provenance") == "cron"
    assert notes_tag_value(["nope"], "provenance") is None


# ---------------------------------------------------------------------------
# Subtask 5: facet_id collision resistance + worker write-time junk filter
# ---------------------------------------------------------------------------

from brain.api.personality import _facet_id  # noqa: E402


def test_facet_id_disambiguates_colliding_keys():
    # These collapsed to the same id under the old lower()+space->_ scheme.
    a = _facet_id("priorities", "active_topic_nightly curation")
    b = _facet_id("priorities", "active_topic_nightly_curation")
    assert a != b


def test_facet_id_is_stable():
    assert _facet_id("priorities", "active_topic_hermes") == \
        _facet_id("priorities", "active_topic_hermes")


def test_worker_skips_junk_topics(monkeypatch):
    import asyncio
    from brain.workers import personality_worker as pw

    calls = []

    async def fake_update(update):
        calls.append(update.key)

    # extract_signals imports update_personality lazily from brain.api.personality
    import brain.api.personality as pmod
    monkeypatch.setattr(pmod, "update_personality", fake_update)

    # The worker only looks at topics[:3], so keep the sample within that window.
    session = {
        "id": "sess1",
        "topics": '["reason", "billing-app", "project-alpha-v2", "args_summary"]',
        "summary": "",
    }
    asyncio.run(pw.extract_signals(session))
    # "reason" is junk and filtered; the two real project topics survive.
    assert calls == ["active_topic_billing-app", "active_topic_project-alpha-v2"]
