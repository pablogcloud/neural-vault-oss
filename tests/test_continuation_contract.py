"""Strict continuation.v1 contract: bounds, health/gaps, access-log minimization."""
from __future__ import annotations

import ast
import asyncio
import inspect
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from brain.api import sessions as sessions_mod
from brain.api.sessions import continuation_query, continuation_status, router
from brain.models import (
    CALLER_SOURCE_UNKNOWN,
    CONTINUATION_ID_MAX_LEN,
    CONTINUATION_QUERY_SERIALIZED_CAP,
    CONTINUATION_SCHEMA_VERSION,
    CONTINUATION_SUMMARY_MAX_LEN,
    CONTINUATION_TIMESTAMP_MAX_LEN,
    CONTINUATION_TOPIC_MAX_LEN,
    CONTINUATION_TOPICS_MAX,
    ContinuationCounts,
    ContinuationQueryRequest,
    ContinuationQueryResponse,
    ContinuationSessionItem,
    ContinuationStatusResponse,
    normalize_caller_source,
)


def _iso(offset_seconds: int = 0) -> str:
    base = datetime(2026, 8, 28, 12, 0, 0, tzinfo=timezone.utc).timestamp()
    return datetime.fromtimestamp(base + offset_seconds, tz=timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Strict models
# ---------------------------------------------------------------------------


def test_query_request_rejects_extra_fields():
    with pytest.raises(ValidationError):
        ContinuationQueryRequest.model_validate(
            {
                "schema_version": CONTINUATION_SCHEMA_VERSION,
                "caller_source": "grok-laptop",
                "limit": 3,
                "search": "must-not-exist",
            }
        )


def test_query_request_limit_bounds():
    with pytest.raises(ValidationError):
        ContinuationQueryRequest(caller_source="x", limit=0)
    with pytest.raises(ValidationError):
        ContinuationQueryRequest(caller_source="x", limit=9)
    ok = ContinuationQueryRequest(caller_source="x", limit=8)
    assert ok.limit == 8
    assert ok.schema_version == CONTINUATION_SCHEMA_VERSION


def test_status_response_rejects_summary_leak():
    with pytest.raises(ValidationError):
        ContinuationStatusResponse.model_validate(
            {
                "schema_version": CONTINUATION_SCHEMA_VERSION,
                "health": "ready",
                "counts": {"closed": 1, "gaps": 0},
                "latest_closed_at": _iso(),
                "warnings": [],
                "summary": "secret",
            }
        )


def test_session_item_rejects_artifact_content():
    with pytest.raises(ValidationError):
        ContinuationSessionItem.model_validate(
            {
                "id": "abc",
                "source": "grok",
                "started_at": _iso(),
                "ended_at": _iso(1),
                "summary": "ok",
                "topics": ["a"],
                "artifact_count": 1,
                "completeness": "complete",
                "unknown_fields": [],
                "artifact_content": "leak",
            }
        )


def test_provider_harness_status_and_query_keys():
    """Exact keys consumed by provider-harness compile_shared_context."""
    status = ContinuationStatusResponse(
        health="ready",
        counts=ContinuationCounts(closed=3, gaps=0),
        latest_closed_at=_iso(),
        warnings=[],
    )
    status_dump = status.model_dump()
    assert set(status_dump.keys()) == {
        "schema_version",
        "health",
        "counts",
        "latest_closed_at",
        "warnings",
    }
    assert set(status_dump["counts"].keys()) == {"closed", "gaps"}
    assert "closed_session_count" not in status_dump
    assert "gap_count" not in status_dump

    item = ContinuationSessionItem(
        id="abc123",
        source="codex-laptop",
        started_at=_iso(-10),
        ended_at=_iso(),
        summary="Shipped continuation status endpoint",
        topics=["vault", "continuation"],
        artifact_count=2,
        completeness="complete",
        unknown_fields=[],
    )
    query = ContinuationQueryResponse(health="ready", items=[item], warnings=[])
    query_dump = query.model_dump()
    assert set(query_dump.keys()) == {
        "schema_version",
        "health",
        "items",
        "warnings",
    }
    assert "sessions" not in query_dump
    assert set(query_dump["items"][0].keys()) == {
        "id",
        "source",
        "started_at",
        "ended_at",
        "summary",
        "topics",
        "artifact_count",
        "completeness",
        "unknown_fields",
    }
    assert "session_id" not in query_dump["items"][0]
    # No artifact-body fields on the wire item.
    for forbidden in (
        "content",
        "artifact_content",
        "source_url",
        "metadata",
        "arguments",
        "results",
    ):
        assert forbidden not in query_dump["items"][0]


def test_continuation_routes_before_dynamic_session_id():
    paths = []
    for route in router.routes:
        path = getattr(route, "path", "") or ""
        methods = getattr(route, "methods", None) or set()
        paths.append((path, frozenset(methods)))
    status_i = next(
        i for i, (p, m) in enumerate(paths) if p.endswith("/continuation/status") and "GET" in m
    )
    query_i = next(
        i for i, (p, m) in enumerate(paths) if p.endswith("/continuation/query") and "POST" in m
    )
    dynamic_i = next(
        i for i, (p, m) in enumerate(paths) if p.rstrip("/").endswith("/{session_id}") and "GET" in m
    )
    assert status_i < dynamic_i
    assert query_i < dynamic_i


# ---------------------------------------------------------------------------
# Endpoint behaviour (DB monkeypatched)
# ---------------------------------------------------------------------------


class _FakeDB:
    def __init__(self, closed_rows=None, total_closed=None, artifact_counts=None):
        self.closed_rows = closed_rows or []
        self.total_closed = total_closed if total_closed is not None else len(self.closed_rows)
        self.artifact_counts = artifact_counts or {}
        self.writes = []

    def read(self, sql, params=()):
        s = " ".join(sql.split())
        if "COUNT(*) AS cnt FROM sessions WHERE ended_at IS NOT NULL" in s and "session_artifacts" not in s:
            return [{"cnt": self.total_closed}]
        if "FROM sessions" in s and "ended_at IS NOT NULL" in s and "COUNT(*)" not in s:
            limit = params[0] if params else len(self.closed_rows)
            rows = list(self.closed_rows)
            # Mirror production SQL: newest-first window selection.
            if "ORDER BY ended_at DESC" in s:
                rows = sorted(
                    rows, key=lambda r: r.get("ended_at") or "", reverse=True
                )
            return rows[:limit]
        if "FROM session_artifacts" in s and "COUNT(*)" in s:
            # Match SQL GROUP BY: omit ids with zero or missing counts.
            ids = list(params)
            out = []
            for sid in ids:
                cnt = self.artifact_counts.get(sid)
                if cnt is not None and cnt > 0:
                    out.append({"session_id": sid, "cnt": int(cnt)})
            return out
        return []

    def write(self, sql, params=()):
        self.writes.append((" ".join(sql.split()), params))
        return 1


@pytest.fixture
def fake_db(monkeypatch):
    db = _FakeDB()

    def _install(closed_rows, total_closed=None, artifact_counts=None):
        db.closed_rows = closed_rows
        db.total_closed = total_closed if total_closed is not None else len(closed_rows)
        db.artifact_counts = artifact_counts or {}
        db.writes.clear()
        monkeypatch.setattr(sessions_mod, "read_query", db.read)
        monkeypatch.setattr(sessions_mod, "write_query", db.write)
        return db

    return _install


def test_status_empty(fake_db):
    db = fake_db([])
    resp = asyncio.run(continuation_status(caller_source="grok-laptop"))
    assert isinstance(resp, ContinuationStatusResponse)
    assert resp.health == "empty"
    assert resp.counts.closed == 0
    assert resp.counts.gaps == 0
    assert resp.latest_closed_at is None
    assert "summary" not in resp.model_dump()
    assert db.writes and db.writes[0][1][2] == "grok-laptop"
    assert db.writes[0][1][1] == "status"


def test_status_ready_and_query_complete(fake_db):
    rows = [
        {
            "id": "s1",
            "source": "grok-laptop",
            "started_at": _iso(-100),
            "ended_at": _iso(-10),
            "topics": json.dumps(["vault", "continuation"]),
            "summary": "Shipped continuation contract",
        }
    ]
    db = fake_db(rows, artifact_counts={"s1": 2})
    status = asyncio.run(continuation_status(caller_source="cli"))
    assert status.health == "ready"
    assert status.counts.closed == 1
    assert status.counts.gaps == 0
    assert status.latest_closed_at == rows[0]["ended_at"]

    q = asyncio.run(
        continuation_query(
            ContinuationQueryRequest(caller_source="cli", limit=5)
        )
    )
    assert isinstance(q, ContinuationQueryResponse)
    assert q.health == "ready"
    assert len(q.items) == 1
    item = q.items[0]
    assert item.id == "s1"
    assert item.artifact_count == 2
    assert item.completeness == "complete"
    assert item.unknown_fields == []
    assert item.summary == "Shipped continuation contract"
    # Access log: metadata only (no summary/content in params)
    audit_params = db.writes[-1][1]
    blob = json.dumps(audit_params)
    assert "Shipped continuation" not in blob
    assert "vault" not in blob


def test_missing_summary_is_gaps_present(fake_db):
    rows = [
        {
            "id": "gap1",
            "source": "codex",
            "started_at": _iso(-50),
            "ended_at": _iso(-5),
            "topics": "[]",
            "summary": None,
        }
    ]
    fake_db(rows)
    status = asyncio.run(continuation_status(caller_source="codex"))
    assert status.health == "gaps_present"
    assert status.counts.gaps == 1

    q = asyncio.run(
        continuation_query(ContinuationQueryRequest(caller_source="codex", limit=3))
    )
    assert q.health == "gaps_present"
    assert q.items[0].completeness == "incomplete"
    assert "summary" in q.items[0].unknown_fields
    assert q.items[0].summary is None


def test_malformed_topics_are_unknown_not_invented(fake_db):
    rows = [
        {
            "id": "badtopics",
            "source": "cli",
            "started_at": _iso(-20),
            "ended_at": _iso(-1),
            "topics": "{not-json",
            "summary": "Has summary",
        }
    ]
    fake_db(rows)
    q = asyncio.run(
        continuation_query(ContinuationQueryRequest(caller_source="cli", limit=1))
    )
    assert q.health == "gaps_present"
    item = q.items[0]
    assert item.topics == []
    assert "topics" in item.unknown_fields


@pytest.mark.parametrize(
    "field,marker,max_len",
    [
        ("id", "id_truncated", CONTINUATION_ID_MAX_LEN),
        ("started_at", "started_at_truncated", CONTINUATION_TIMESTAMP_MAX_LEN),
        ("ended_at", "ended_at_truncated", CONTINUATION_TIMESTAMP_MAX_LEN),
    ],
)
def test_overlong_identity_or_timestamp_is_marked_incomplete(
    fake_db, field, marker, max_len
):
    """Overlong id/started_at/ended_at clip with explicit unknowns — never silent."""
    suffix = f"LEAK-{field}-SUFFIX-sk-live-example"
    overlong = ("A" * max_len) + suffix
    row = {
        "id": "ok-id",
        "source": "cli",
        "started_at": _iso(-20),
        "ended_at": _iso(-1),
        "topics": '["vault"]',
        "summary": "Bounded identity/time regression",
    }
    row[field] = overlong
    fake_db([row])

    q = asyncio.run(
        continuation_query(ContinuationQueryRequest(caller_source="cli", limit=1))
    )
    assert len(q.items) == 1
    item = q.items[0]
    bounded = getattr(item, field)
    assert len(bounded) == max_len
    assert bounded == overlong[:max_len]
    assert marker in item.unknown_fields
    assert item.completeness == "incomplete"
    assert q.health == "gaps_present"
    unknown_count = sum(1 for it in q.items if it.unknown_fields)
    assert unknown_count == 1
    assert any(
        f"{unknown_count} of {len(q.items)} returned sessions have unknown fields." in w
        for w in q.warnings
    )
    assert any("clipped to continuation bounds" in w for w in q.warnings)
    blob = json.dumps(q.model_dump(), ensure_ascii=False)
    assert suffix not in blob
    assert "sk-live-example" not in blob
    for w in q.warnings:
        assert suffix not in w
        assert "sk-live-example" not in w


def test_null_topics_are_unknown_not_known_empty(fake_db):
    """SQL NULL / empty / whitespace / JSON null → gap; persisted [] stays known."""
    null_row = {
        "id": "nulltopics",
        "source": "cli",
        "started_at": _iso(-50),
        "ended_at": _iso(-1),
        "topics": None,
        "summary": "Has summary but topics were never written",
    }
    empty_str_row = {
        "id": "emptystr",
        "source": "cli",
        "started_at": _iso(-60),
        "ended_at": _iso(-2),
        "topics": "",
        "summary": "Empty storage string topics",
    }
    whitespace_row = {
        "id": "whitespace",
        "source": "cli",
        "started_at": _iso(-70),
        "ended_at": _iso(-3),
        "topics": "   \t  ",
        "summary": "Whitespace-only topics storage",
    }
    json_null_row = {
        "id": "jsonnull",
        "source": "cli",
        "started_at": _iso(-80),
        "ended_at": _iso(-4),
        "topics": "null",
        "summary": "JSON null topics storage",
    }
    empty_row = {
        "id": "emptytopics",
        "source": "cli",
        "started_at": _iso(-90),
        "ended_at": _iso(-5),
        "topics": "[]",
        "summary": "Truly empty topics list",
    }
    fake_db([null_row, empty_str_row, whitespace_row, json_null_row, empty_row])

    for raw in (None, "", "   \t  ", "null"):
        topics, ok = sessions_mod._parse_session_topics(raw)
        assert topics == []
        assert ok is False
    topics_empty, ok_empty = sessions_mod._parse_session_topics("[]")
    assert topics_empty == []
    assert ok_empty is True

    status = asyncio.run(continuation_status(caller_source="cli"))
    assert status.health == "gaps_present"
    assert status.counts.closed == 5
    assert status.counts.gaps == 4

    q = asyncio.run(
        continuation_query(ContinuationQueryRequest(caller_source="cli", limit=8))
    )
    assert q.health == "gaps_present"
    by_id = {item.id: item for item in q.items}
    for gap_id in ("nulltopics", "emptystr", "whitespace", "jsonnull"):
        assert "topics" in by_id[gap_id].unknown_fields
        assert by_id[gap_id].topics == []
        assert by_id[gap_id].completeness == "incomplete"
    assert by_id["emptytopics"].unknown_fields == []
    assert by_id["emptytopics"].topics == []
    assert by_id["emptytopics"].completeness == "complete"
    # No invented topic values; status/query agree on absence.
    blob = json.dumps(q.model_dump())
    assert "nulltopics" in blob
    assert '"topics": []' in json.dumps(by_id["nulltopics"].model_dump())
    assert status.counts.gaps == sum(1 for it in q.items if it.unknown_fields)


def test_parse_session_topics_malformed_json_returns_gap():
    topics, ok = sessions_mod._parse_session_topics("{not-json")
    assert topics == []
    assert ok is False


def test_parse_session_topics_recursion_error_returns_gap(monkeypatch):
    def _boom(_s):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(sessions_mod.json, "loads", _boom)
    topics, ok = sessions_mod._parse_session_topics('["vault"]')
    assert topics == []
    assert ok is False


def test_parse_session_topics_memory_error_propagates(monkeypatch):
    def _boom(_s):
        raise MemoryError("simulated oom during topics parse")

    monkeypatch.setattr(sessions_mod.json, "loads", _boom)
    with pytest.raises(MemoryError):
        sessions_mod._parse_session_topics('["vault"]')


def test_query_limit_hard_bound(fake_db):
    rows = [
        {
            "id": f"s{i}",
            "source": "t",
            "started_at": _iso(-100 + i),
            "ended_at": _iso(i),
            "topics": "[]",
            "summary": f"summary {i}",
        }
        for i in range(12)
    ]
    # Fake returns sliced by LIMIT param from the handler.
    fake_db(rows, total_closed=12)
    q = asyncio.run(
        continuation_query(ContinuationQueryRequest(caller_source="t", limit=8))
    )
    assert len(q.items) <= 8


def test_query_applies_exact_requested_limit(fake_db):
    """Requested limit below the hard max must be applied to the SQL/fake slice."""
    rows = [
        {
            "id": f"lim{i}",
            "source": "cli",
            "started_at": _iso(-100 + i),
            "ended_at": _iso(10 - i),  # lim0 newest
            "topics": "[]",
            "summary": f"summary {i}",
        }
        for i in range(6)
    ]
    db = fake_db(rows, total_closed=6, artifact_counts={"lim0": 1, "lim1": 2})
    q = asyncio.run(
        continuation_query(ContinuationQueryRequest(caller_source="cli", limit=2))
    )
    assert len(q.items) == 2
    assert [it.id for it in q.items] == ["lim0", "lim1"]
    # Contiguous newest prefix of the supplied order — no holes, no reshuffle.
    assert q.items[0].ended_at == rows[0]["ended_at"]
    assert q.items[1].ended_at == rows[1]["ended_at"]
    audit = db.writes[-1][1]
    assert audit[1] == "query"
    assert audit[3] == 2  # requested_limit
    assert audit[4] == 2  # returned_count


def test_access_log_minimization_no_filter_values(fake_db):
    rows = [
        {
            "id": "s1",
            "source": "grok",
            "started_at": _iso(-10),
            "ended_at": _iso(),
            "topics": '["secret-topic"]',
            "summary": "secret-summary-text",
        }
    ]
    db = fake_db(rows)
    asyncio.run(
        continuation_query(
            ContinuationQueryRequest(caller_source="grok-laptop", limit=4)
        )
    )
    assert len(db.writes) == 1
    sql, params = db.writes[0]
    assert "continuation_access_log" in sql
    # params: accessed_at, operation, caller_source, requested_limit, returned_count, health
    assert params[1] == "query"
    assert params[2] == "grok-laptop"
    assert params[3] == 4
    assert params[4] == 1
    assert params[5] in ("ready", "gaps_present", "empty")
    for p in params:
        assert p != "secret-summary-text"
        assert p != "secret-topic"
    # Metadata-only audit row: no summary/topics/id content fields.
    assert len(params) == 6


def _audit_caller(params) -> str:
    # params: accessed_at, operation, caller_source, requested_limit, returned_count, health
    assert len(params) == 6
    return params[2]


def _assert_no_sentinel_in_audit(params, sentinel: str) -> None:
    if not sentinel:
        return
    for p in params:
        if isinstance(p, str):
            assert sentinel not in p


def test_caller_source_safe_identifiers_preserved(fake_db):
    """Valid provider-neutral identifiers are stored byte-for-byte on both endpoints."""
    db = fake_db([])
    for safe in ("codex-laptop", "agent-config"):
        db.writes.clear()
        asyncio.run(continuation_status(caller_source=safe))
        assert _audit_caller(db.writes[0][1]) == safe

        db.writes.clear()
        asyncio.run(
            continuation_query(ContinuationQueryRequest(caller_source=safe, limit=1))
        )
        assert _audit_caller(db.writes[0][1]) == safe


def test_caller_source_unsafe_maps_to_unknown(fake_db):
    """Unsafe attribution is rejected wholesale — never stripped or truncated into validity."""
    db = fake_db([])
    # Local inputs only; assert persisted value is the fixed unknown token.
    unsafe = [
        "/home/example/.secrets/token",
        "../rel/path",
        "foo/bar/baz",
        "rm -rf /tmp",
        " agent-config",
        "agent-config ",
        "embed ded",
        "A" * 65,
        "Bearer sk-example",
        "token=abc123",
        "",
    ]
    for raw in unsafe:
        db.writes.clear()
        asyncio.run(continuation_status(caller_source=raw))
        status_params = db.writes[0][1]
        assert status_params[1] == "status"
        assert _audit_caller(status_params) == "unknown"
        _assert_no_sentinel_in_audit(status_params, raw)

        db.writes.clear()
        asyncio.run(
            continuation_query(ContinuationQueryRequest(caller_source=raw, limit=1))
        )
        query_params = db.writes[0][1]
        assert query_params[1] == "query"
        assert _audit_caller(query_params) == "unknown"
        _assert_no_sentinel_in_audit(query_params, raw)


def test_status_counts_same_scope_when_more_than_eight_closed(fake_db):
    """counts.closed and counts.gaps share the newest-eight window — never global total."""
    # Genuine ended_at DESC order: i=11 newest … i=0 oldest. Gap at i=11 is inside
    # the newest-eight under real SQL ORDER BY ended_at DESC LIMIT 8 and the fake.
    rows = [
        {
            "id": f"s{i}",
            "source": "grok-laptop",
            "started_at": _iso(-200 + i),
            "ended_at": _iso(i),
            "topics": "{bad" if i == 11 else "[]",
            "summary": None if i == 11 else f"ok {i}",
        }
        for i in range(11, -1, -1)
    ]
    assert rows[0]["id"] == "s11"
    assert rows[0]["ended_at"] > rows[1]["ended_at"]
    assert rows[0]["summary"] is None
    fake_db(rows, total_closed=12)
    status = asyncio.run(continuation_status(caller_source="cli"))
    assert status.counts.closed == 8
    assert status.counts.closed <= 8
    assert status.counts.gaps == 1
    assert status.health == "gaps_present"
    joined = " ".join(status.warnings)
    assert "8" in joined or "window" in joined.lower()
    # Mixed-scope global total must not appear as counts.closed.
    assert status.counts.closed != 12


def test_status_outside_window_gap_excluded_without_mixed_scope(fake_db):
    """A gap older than the newest eight is excluded; counts stay window-scoped."""
    # i=11..4 are complete newest eight; sole gap at i=0 (oldest) is outside window.
    rows = [
        {
            "id": f"s{i}",
            "source": "grok-laptop",
            "started_at": _iso(-200 + i),
            "ended_at": _iso(i),
            "topics": "{bad" if i == 0 else "[]",
            "summary": None if i == 0 else f"ok {i}",
        }
        for i in range(11, -1, -1)
    ]
    assert rows[-1]["id"] == "s0"
    assert rows[-1]["summary"] is None
    fake_db(rows, total_closed=12)
    status = asyncio.run(continuation_status(caller_source="cli"))
    assert status.counts.closed == 8
    assert status.counts.gaps == 0
    assert status.health == "ready"
    assert status.counts.closed != 12
    joined = " ".join(status.warnings)
    assert "8" in joined or "window" in joined.lower()
    # Query under the same window also excludes the outside gap.
    q = asyncio.run(
        continuation_query(ContinuationQueryRequest(caller_source="cli", limit=8))
    )
    assert len(q.items) == 8
    assert {it.id for it in q.items} == {f"s{i}" for i in range(4, 12)}
    assert "s0" not in {it.id for it in q.items}
    assert q.health == "ready"
    assert all(not it.unknown_fields for it in q.items)


def test_returned_item_source_safe_preserved_unsafe_unknown(fake_db):
    rows = [
        {
            "id": "safe1",
            "source": "codex-laptop",
            "started_at": _iso(-20),
            "ended_at": _iso(-2),
            "topics": '["vault"]',
            "summary": "safe source row",
        },
        {
            "id": "bad1",
            "source": "/home/example/.secrets/token",
            "started_at": _iso(-30),
            "ended_at": _iso(-1),
            "topics": '["x"]',
            "summary": "unsafe source row",
        },
        {
            "id": "bad2",
            "source": "foo/bar",
            "started_at": _iso(-40),
            "ended_at": _iso(-3),
            "topics": "[]",
            "summary": "slash source",
        },
        {
            "id": "bad3",
            "source": "A" * 65,
            "started_at": _iso(-50),
            "ended_at": _iso(-4),
            "topics": "[]",
            "summary": "overlong source",
        },
    ]
    fake_db(rows)
    q = asyncio.run(
        continuation_query(ContinuationQueryRequest(caller_source="cli", limit=8))
    )
    by_id = {item.id: item for item in q.items}
    assert by_id["safe1"].source == "codex-laptop"
    assert by_id["bad1"].source == "unknown"
    assert by_id["bad2"].source == "unknown"
    assert by_id["bad3"].source == "unknown"
    blob = json.dumps(q.model_dump())
    assert "/Users/example" not in blob
    assert "foo/bar" not in blob


def test_worst_case_eight_items_under_serialized_cap(fake_db):
    """Eight maxed summaries/topics still serialize under CONTINUATION_QUERY_SERIALIZED_CAP."""
    huge_summary = "S" * (CONTINUATION_SUMMARY_MAX_LEN * 3)
    huge_topics = json.dumps(
        [f"T{i}-{'x' * CONTINUATION_TOPIC_MAX_LEN}" for i in range(CONTINUATION_TOPICS_MAX * 3)]
    )
    rows = [
        {
            "id": f"w{i}",
            "source": "grok-laptop",
            "started_at": _iso(-100 + i),
            "ended_at": _iso(i),
            "topics": huge_topics,
            "summary": huge_summary + f"-secret-{i}-sk-live-example",
        }
        for i in range(8)
    ]
    fake_db(rows, total_closed=8)
    q = asyncio.run(
        continuation_query(ContinuationQueryRequest(caller_source="cli", limit=8))
    )
    assert len(q.items) == 8
    payload = q.model_dump()
    raw = json.dumps(payload, ensure_ascii=False)
    # Round-trip parseable and under the explicit server cap.
    assert json.loads(raw) == payload
    assert len(raw.encode("utf-8")) <= CONTINUATION_QUERY_SERIALIZED_CAP
    # Truncation is explicit — never silent.
    assert any(
        "summary_truncated" in it.unknown_fields or "topics_truncated" in it.unknown_fields
        for it in q.items
    )
    assert q.warnings
    joined = " ".join(q.warnings)
    assert "sk-live-example" not in joined
    assert "secret" not in joined
    for it in q.items:
        assert it.summary is None or len(it.summary) <= CONTINUATION_SUMMARY_MAX_LEN
        assert len(it.topics) <= CONTINUATION_TOPICS_MAX
        for t in it.topics:
            assert len(t) <= CONTINUATION_TOPIC_MAX_LEN
        # No artifact body fields on returned items.
        dumped = it.model_dump()
        for forbidden in ("content", "metadata", "source_url", "artifact_content"):
            assert forbidden not in dumped


def test_multibyte_worst_case_cap_clips_honestly(fake_db):
    """CJK/emoji summaries exercise UTF-8 byte clipping; all item slots retained."""
    # 3–4 UTF-8 bytes per char so char-bounded fields still blow the byte cap.
    huge_summary = "字🎯" * (CONTINUATION_SUMMARY_MAX_LEN)
    huge_topics = json.dumps(
        [f"題{i}-{'🔥' * CONTINUATION_TOPIC_MAX_LEN}" for i in range(CONTINUATION_TOPICS_MAX * 2)]
    )
    rows = [
        {
            "id": f"mb{i}",
            "source": "grok-laptop",
            "started_at": _iso(-100 + i),
            "ended_at": _iso(i),
            "topics": huge_topics,
            "summary": huge_summary,
        }
        for i in range(8)
    ]
    fake_db(rows, total_closed=8)
    q = asyncio.run(
        continuation_query(ContinuationQueryRequest(caller_source="cli", limit=8))
    )
    assert len(q.items) == 8
    payload = q.model_dump()
    raw = json.dumps(payload, ensure_ascii=False)
    assert json.loads(raw) == payload
    assert len(raw.encode("utf-8")) <= CONTINUATION_QUERY_SERIALIZED_CAP
    # Every selected slot remains; gaps/truncation are explicit.
    assert {it.id for it in q.items} == {f"mb{i}" for i in range(8)}
    gap_items = [it for it in q.items if it.unknown_fields]
    assert gap_items
    assert all(
        "summary_truncated" in it.unknown_fields or "topics_truncated" in it.unknown_fields
        for it in gap_items
    )
    assert q.health == "gaps_present"
    # Unknown-item count warning must match the final post-clip item set.
    unknown_count = sum(1 for it in q.items if it.unknown_fields)
    assert any(
        f"{unknown_count} of {len(q.items)} returned sessions have unknown fields." in w
        for w in q.warnings
    )
    assert any("clipped" in w.lower() for w in q.warnings)


def test_zero_artifact_session_count_defaults_without_raise(fake_db):
    """GROUP BY omits zero-count sessions; .get(id, 0) yields artifact_count=0."""
    rows = [
        {
            "id": "with_arts",
            "source": "cli",
            "started_at": _iso(-20),
            "ended_at": _iso(-1),
            "topics": "[]",
            "summary": "has artifacts",
        },
        {
            "id": "no_arts",
            "source": "cli",
            "started_at": _iso(-30),
            "ended_at": _iso(-2),
            "topics": "[]",
            "summary": "zero artifacts",
        },
    ]
    # Only the non-zero id is present — mirrors SQL GROUP BY omission.
    fake_db(rows, artifact_counts={"with_arts": 3})
    q = asyncio.run(
        continuation_query(ContinuationQueryRequest(caller_source="cli", limit=8))
    )
    by_id = {item.id: item for item in q.items}
    assert by_id["with_arts"].artifact_count == 3
    assert by_id["no_arts"].artifact_count == 0
    assert len(q.items) == 2


def test_continuation_endpoints_do_not_create_sessions(fake_db):
    rows = [
        {
            "id": "s1",
            "source": "cli",
            "started_at": _iso(-10),
            "ended_at": _iso(),
            "topics": "[]",
            "summary": "existing",
        }
    ]
    db = fake_db(rows)
    asyncio.run(continuation_status(caller_source="cli"))
    asyncio.run(
        continuation_query(ContinuationQueryRequest(caller_source="cli", limit=1))
    )
    for sql, _params in db.writes:
        assert "INSERT INTO sessions" not in sql
        assert "continuation_access_log" in sql


def _json_dumps_call_has_ensure_ascii_false(call: ast.Call) -> bool:
    """True when call is json.dumps(..., ensure_ascii=False)."""
    func = call.func
    if not (
        isinstance(func, ast.Attribute)
        and func.attr == "dumps"
        and isinstance(func.value, ast.Name)
        and func.value.id == "json"
    ):
        return False
    for kw in call.keywords:
        if kw.arg == "ensure_ascii":
            return isinstance(kw.value, ast.Constant) and kw.value.value is False
    return False


def _async_fn_return_dumps_ensure_ascii_false(fn: ast.AsyncFunctionDef) -> bool:
    """True when any return in fn serializes via json.dumps(..., ensure_ascii=False)."""
    for node in ast.walk(fn):
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Call):
            if _json_dumps_call_has_ensure_ascii_false(node.value):
                return True
    return False


def _continuation_query_ensure_ascii_false_from_source(src: str) -> bool:
    """Bind ensure_ascii=False to the exact continuation_query def only."""
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "continuation_query":
            return _async_fn_return_dumps_ensure_ascii_false(node)
    return False


def test_cap_measurement_matches_mcp_wrapper_ensure_ascii_false():
    """Disposition: cap measurement already matches mcp_server ensure_ascii=False.

    R3 Opus warned that default ascii escaping could expand CJK/emoji payloads.
    brain/mcp_server.py continuation_query returns json.dumps(..., ensure_ascii=False),
    matching _continuation_query_serialized_len — do not change either side alone.
    """
    mcp_src = (
        Path(__file__).resolve().parents[1] / "brain" / "mcp_server.py"
    ).read_text()
    # Exact-function binding: sibling tools with the same literal must not satisfy.
    assert _continuation_query_ensure_ascii_false_from_source(mcp_src)
    # Changing only continuation_query to default ASCII must fail this guard.
    tree = ast.parse(mcp_src)
    cq = next(
        n
        for n in tree.body
        if isinstance(n, ast.AsyncFunctionDef) and n.name == "continuation_query"
    )
    cq_segment = ast.get_source_segment(mcp_src, cq)
    assert cq_segment is not None
    ascii_default_cq = cq_segment.replace(
        "return json.dumps(result, ensure_ascii=False)",
        "return json.dumps(result)",
        1,
    )
    assert ascii_default_cq != cq_segment
    # Keep continuation_status (and any other sibling) with ensure_ascii=False.
    sibling_keep = "\n\n".join(
        seg
        for n in tree.body
        if isinstance(n, ast.AsyncFunctionDef)
        and n.name != "continuation_query"
        and (seg := ast.get_source_segment(mcp_src, n))
        and "return json.dumps(result, ensure_ascii=False)" in seg
    )
    assert sibling_keep
    assert not _continuation_query_ensure_ascii_false_from_source(
        ascii_default_cq + "\n\n" + sibling_keep
    )
    meas_src = inspect.getsource(sessions_mod._continuation_query_serialized_len)
    assert "ensure_ascii=False" in meas_src
    # Behavioral: measured size equals UTF-8 of ensure_ascii=False, not True.
    payload = {"summary": "字🎯vault"}
    measured = sessions_mod._continuation_query_serialized_len(payload)
    utf8_false = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    utf8_true = len(json.dumps(payload, ensure_ascii=True).encode("utf-8"))
    assert measured == utf8_false
    assert measured < utf8_true


def test_under_cap_omits_serialized_size_clip_warning(fake_db):
    """No cap clip → no serialized-size-bound warning (field bounds alone do not count)."""
    rows = [
        {
            "id": "small1",
            "source": "cli",
            "started_at": _iso(-10),
            "ended_at": _iso(),
            "topics": '["vault"]',
            "summary": "S" * (CONTINUATION_SUMMARY_MAX_LEN + 40),
        }
    ]
    fake_db(rows)
    q = asyncio.run(
        continuation_query(ContinuationQueryRequest(caller_source="cli", limit=1))
    )
    assert len(q.items) == 1
    assert q.items[0].summary is not None
    assert len(q.items[0].summary) == CONTINUATION_SUMMARY_MAX_LEN
    assert "summary_truncated" in q.items[0].unknown_fields
    joined = " ".join(q.warnings)
    assert "continuation bounds" in joined
    assert "serialized size bound" not in joined
    size = sessions_mod._continuation_query_serialized_len(q.model_dump())
    assert size <= CONTINUATION_QUERY_SERIALIZED_CAP


def test_cap_clip_emits_warning_only_after_actual_reduction(fake_db):
    """cap_clipped becomes true only when text is reduced; then the cap warning emits."""
    huge_summary = "字🎯" * CONTINUATION_SUMMARY_MAX_LEN
    huge_topics = json.dumps(
        [f"題{i}-{'🔥' * CONTINUATION_TOPIC_MAX_LEN}" for i in range(CONTINUATION_TOPICS_MAX * 2)]
    )
    rows = [
        {
            "id": f"cap{i}",
            "source": "grok-laptop",
            "started_at": _iso(-100 + i),
            "ended_at": _iso(i),
            "topics": huge_topics,
            "summary": huge_summary,
        }
        for i in range(8)
    ]
    fake_db(rows, total_closed=8)
    q = asyncio.run(
        continuation_query(ContinuationQueryRequest(caller_source="cli", limit=8))
    )
    assert len(q.items) == 8
    assert any(
        w == "Continuation payload clipped to serialized size bound." for w in q.warnings
    )
    # Successful post-clip delivery stays under the measured UTF-8 cap.
    assert (
        sessions_mod._continuation_query_serialized_len(q.model_dump())
        <= CONTINUATION_QUERY_SERIALIZED_CAP
    )
    # Fixed warning text stays metadata-free.
    for w in q.warnings:
        assert "字" not in w
        assert "🎯" not in w
        assert "cap0" not in w
        assert "/Users" not in w
        assert "sk-" not in w


def test_absolute_floor_eight_item_cleared_skeleton_under_cap():
    """All-text-cleared eight-item skeleton stays under the configured contract cap."""
    items = [
        ContinuationSessionItem(
            id=f"floor{i}",
            source="grok-laptop",
            started_at=_iso(-100 + i),
            ended_at=_iso(i),
            summary=None,
            topics=[],
            artifact_count=0,
            completeness="incomplete",
            unknown_fields=["summary_truncated", "topics_truncated"],
        )
        for i in range(8)
    ]
    floor = ContinuationQueryResponse(
        health="gaps_present",
        items=items,
        warnings=[],
    )
    size = sessions_mod._continuation_query_serialized_len(floor.model_dump())
    assert size <= CONTINUATION_QUERY_SERIALIZED_CAP
    assert size <= sessions_mod._CONTINUATION_QUERY_SERIALIZED_CAP
    # Successful floor retains every selected slot and stays parseable.
    assert len(floor.items) == 8
    assert floor.schema_version == CONTINUATION_SCHEMA_VERSION
    assert json.loads(json.dumps(floor.model_dump(), ensure_ascii=False)) == floor.model_dump()


def test_absolute_floor_misconfigured_cap_fails_closed(fake_db, monkeypatch):
    """If even the skeleton exceeds the cap, fail closed — never deliver over-cap."""
    rows = [
        {
            "id": f"mis{i}",
            "source": "cli",
            "started_at": _iso(-10 + i),
            "ended_at": _iso(i),
            "topics": "[]",
            "summary": f"row {i}",
        }
        for i in range(8)
    ]
    fake_db(rows, total_closed=8)
    monkeypatch.setattr(sessions_mod, "_CONTINUATION_QUERY_SERIALIZED_CAP", 1)
    with pytest.raises(HTTPException) as ei:
        asyncio.run(
            continuation_query(ContinuationQueryRequest(caller_source="cli", limit=8))
        )
    assert ei.value.status_code == 500
    assert ei.value.detail == sessions_mod._CONTINUATION_CAP_MISCONFIG_DETAIL
    # Fixed metadata-free error: no item text, ids, or path-like content.
    detail = str(ei.value.detail)
    assert "mis0" not in detail
    assert "row " not in detail
    assert "/Users" not in detail
    assert "sk-" not in detail


# ---------------------------------------------------------------------------
# Unicode-scalar safety + status latest_closed_at bounds (R9)
# ---------------------------------------------------------------------------

_LONE_SURROGATE = "\ud800"
_SURROGATE_TOPIC = _LONE_SURROGATE + "x"
_SURROGATE_SUMMARY = "sum" + _LONE_SURROGATE + "mary"
_SURROGATE_LEAK_NEEDLES = (_LONE_SURROGATE, "\\ud800", "ud800")


def _assert_utf8_jsonable(payload: dict) -> str:
    """continuation.v1 wire must survive ensure_ascii=False UTF-8 measurement."""
    raw = json.dumps(payload, ensure_ascii=False)
    raw.encode("utf-8")  # must not raise UnicodeEncodeError
    return raw


def test_legacy_surrogate_topics_and_summary_are_gaps_not_poison(fake_db):
    """Persisted lone surrogates become unknown gaps — never UTF-8 encode crashes."""
    poison = {
        "id": "surr1",
        "source": "cli",
        "started_at": _iso(-20),
        "ended_at": _iso(-1),
        # ensure_ascii=True round-trips the lone surrogate into storage.
        "topics": json.dumps([_SURROGATE_TOPIC], ensure_ascii=True),
        "summary": _SURROGATE_SUMMARY,
    }
    db = fake_db([poison])

    status = asyncio.run(continuation_status(caller_source="cli"))
    assert status.schema_version == CONTINUATION_SCHEMA_VERSION
    assert status.health == "gaps_present"
    assert status.counts.closed == 1
    assert status.counts.gaps == 1
    assert db.writes and db.writes[0][1][1] == "status"
    status_blob = _assert_utf8_jsonable(status.model_dump())
    for needle in _SURROGATE_LEAK_NEEDLES:
        assert needle not in status_blob

    q = asyncio.run(
        continuation_query(ContinuationQueryRequest(caller_source="cli", limit=1))
    )
    assert q.schema_version == CONTINUATION_SCHEMA_VERSION
    assert q.health == "gaps_present"
    assert len(q.items) == 1
    item = q.items[0]
    assert item.topics == []
    assert item.summary is None
    assert "topics" in item.unknown_fields
    assert "summary" in item.unknown_fields
    assert item.completeness == "incomplete"
    size = sessions_mod._continuation_query_serialized_len(q.model_dump())
    assert size <= CONTINUATION_QUERY_SERIALIZED_CAP
    blob = _assert_utf8_jsonable(q.model_dump())
    for needle in _SURROGATE_LEAK_NEEDLES:
        assert needle not in blob
    assert db.writes[-1][1][1] == "query"


@pytest.mark.parametrize(
    "field,marker",
    [
        ("id", "id_truncated"),
        ("started_at", "started_at_truncated"),
        ("ended_at", "ended_at_truncated"),
    ],
)
def test_surrogate_identity_or_timestamp_is_safe_unknown(fake_db, field, marker):
    """Invalid id/time become empty + precise markers — never echo the code unit."""
    row = {
        "id": "ok-id",
        "source": "cli",
        "started_at": _iso(-20),
        "ended_at": _iso(-1),
        "topics": '["vault"]',
        "summary": "scalar-safe summary",
    }
    row[field] = "pre" + _LONE_SURROGATE + "LEAK-SUFFIX"
    fake_db([row])
    q = asyncio.run(
        continuation_query(ContinuationQueryRequest(caller_source="cli", limit=1))
    )
    item = q.items[0]
    assert getattr(item, field) == ""
    assert marker in item.unknown_fields
    assert item.completeness == "incomplete"
    assert q.health == "gaps_present"
    blob = _assert_utf8_jsonable(q.model_dump())
    assert "LEAK-SUFFIX" not in blob
    for needle in _SURROGATE_LEAK_NEEDLES:
        assert needle not in blob


def test_status_overlong_latest_closed_at_bounded_and_audited(fake_db):
    """Overlong latest_closed_at must not 500 or skip audit; suffix never leaks."""
    suffix = "LEAK-LATEST-CLOSED-SUFFIX-sk-live-example"
    overlong = ("T" * CONTINUATION_TIMESTAMP_MAX_LEN) + suffix
    rows = [
        {
            "id": "late1",
            "source": "cli",
            "started_at": _iso(-20),
            "ended_at": overlong,
            "topics": '["vault"]',
            "summary": "closed with overlong ended_at",
        }
    ]
    db = fake_db(rows)
    status = asyncio.run(continuation_status(caller_source="cli"))
    assert status.schema_version == CONTINUATION_SCHEMA_VERSION
    assert status.latest_closed_at is not None
    assert len(status.latest_closed_at) == CONTINUATION_TIMESTAMP_MAX_LEN
    assert status.latest_closed_at == overlong[:CONTINUATION_TIMESTAMP_MAX_LEN]
    assert any(
        w == sessions_mod._LATEST_CLOSED_AT_DEGRADED_WARNING for w in status.warnings
    )
    blob = _assert_utf8_jsonable(status.model_dump())
    assert suffix not in blob
    assert "sk-live-example" not in blob
    for w in status.warnings:
        assert suffix not in w
    assert db.writes and db.writes[0][1][1] == "status"
    assert db.writes[0][1][5] in ("ready", "gaps_present", "empty")


def test_status_surrogate_latest_closed_at_omitted_and_audited(fake_db):
    """Non-scalar latest_closed_at is omitted with fixed warning; audit still runs."""
    rows = [
        {
            "id": "surr-late",
            "source": "cli",
            "started_at": _iso(-20),
            "ended_at": "2026-08-28T12:00:00+00:00" + _LONE_SURROGATE + "TAIL",
            "topics": '["vault"]',
            "summary": "closed with surrogate ended_at",
        }
    ]
    db = fake_db(rows)
    status = asyncio.run(continuation_status(caller_source="cli"))
    assert status.latest_closed_at is None
    assert any(
        w == sessions_mod._LATEST_CLOSED_AT_DEGRADED_WARNING for w in status.warnings
    )
    blob = _assert_utf8_jsonable(status.model_dump())
    assert "TAIL" not in blob
    for needle in _SURROGATE_LEAK_NEEDLES:
        assert needle not in blob
    assert db.writes and db.writes[0][1][1] == "status"


def test_session_end_surrogate_roundtrip_status_query_safe(monkeypatch):
    """POST /sessions/{id}/end with escaped lone surrogates rejects before sqlite."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    store = {
        "id": "end-surr",
        "source": "cli",
        "started_at": _iso(-30),
        "ended_at": None,
        "topics": None,
        "summary": None,
    }
    writes = []

    def fake_write(sql, params=()):
        s = " ".join(sql.split())
        writes.append((s, params))
        if "UPDATE sessions SET ended_at" in s:
            store["ended_at"] = params[0]
            store["summary"] = params[1]
            store["topics"] = params[2]
            return 1
        if "continuation_access_log" in s:
            return 1
        return 1

    def fake_read(sql, params=()):
        s = " ".join(sql.split())
        if "COUNT(*) AS cnt FROM sessions WHERE ended_at IS NOT NULL" in s:
            return [{"cnt": 1 if store.get("ended_at") else 0}]
        if "FROM sessions" in s and "ended_at IS NOT NULL" in s and "COUNT(*)" not in s:
            if not store.get("ended_at"):
                return []
            return [dict(store)]
        if "FROM session_artifacts" in s and "COUNT(*)" in s:
            return []
        return []

    monkeypatch.setattr(sessions_mod, "write_query", fake_write)
    monkeypatch.setattr(sessions_mod, "read_query", fake_read)

    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    # Escaped lone surrogate in JSON body (JS UTF-16 slice failure mode).
    body = (
        '{"summary": "sum\\ud800mary",'
        ' "topics": ["\\ud800x", "vault"]}'
    )
    end = client.post(
        "/sessions/end-surr/end",
        content=body,
        headers={"Content-Type": "application/json"},
    )
    assert end.status_code == 422
    assert end.json()["detail"] == sessions_mod._NON_SCALAR_INGRESS_DETAIL
    assert store["ended_at"] is None
    assert store["summary"] is None
    assert not any("UPDATE sessions SET ended_at" in w[0] for w in writes)
    detail_blob = json.dumps(end.json(), ensure_ascii=False)
    for needle in _SURROGATE_LEAK_NEEDLES:
        assert needle not in detail_blob
    assert "sum" not in detail_blob
    assert "mary" not in detail_blob


def test_session_start_and_end_reject_non_scalar_before_sqlite(monkeypatch):
    """TestClient + write spy: surrogate source/summary/topics never reach sqlite."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    writes = []

    def spy_write(sql, params=()):
        writes.append((" ".join(sql.split()), params))
        raise AssertionError("write_query must not run for non-scalar ingress")

    monkeypatch.setattr(sessions_mod, "write_query", spy_write)
    monkeypatch.setattr(sessions_mod, "read_query", lambda *a, **k: [])

    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    start = client.post(
        "/sessions/start",
        content='{"source": "cli\\ud800x"}',
        headers={"Content-Type": "application/json"},
    )
    assert start.status_code == 422
    assert start.json()["detail"] == sessions_mod._NON_SCALAR_INGRESS_DETAIL
    start_blob = json.dumps(start.json(), ensure_ascii=False)
    for needle in _SURROGATE_LEAK_NEEDLES:
        assert needle not in start_blob

    end_summary = client.post(
        "/sessions/any/end",
        content='{"summary": "ok\\ud800tail", "topics": ["vault"]}',
        headers={"Content-Type": "application/json"},
    )
    assert end_summary.status_code == 422
    assert end_summary.json()["detail"] == sessions_mod._NON_SCALAR_INGRESS_DETAIL

    end_topic = client.post(
        "/sessions/any/end",
        content='{"summary": "fine", "topics": ["va\\ud800ult"]}',
        headers={"Content-Type": "application/json"},
    )
    assert end_topic.status_code == 422
    assert end_topic.json()["detail"] == sessions_mod._NON_SCALAR_INGRESS_DETAIL

    assert writes == []

    # Valid Unicode still accepted on the write path (spy records, no raise).
    recorded = []

    def ok_write(sql, params=()):
        recorded.append((" ".join(sql.split()), params))
        return 1

    monkeypatch.setattr(sessions_mod, "write_query", ok_write)
    ok_end = client.post(
        "/sessions/any/end",
        json={"summary": "字🎯vault", "topics": ["continuación", "東京"]},
    )
    assert ok_end.status_code == 200
    assert any("UPDATE sessions SET ended_at" in w[0] for w in recorded)
    params = next(w[1] for w in recorded if "UPDATE sessions SET ended_at" in w[0])
    assert params[1] == "字🎯vault"
    assert json.loads(params[2]) == ["continuación", "東京"]


def test_non_scalar_session_source_normalizes_unknown_no_audit_leak(fake_db):
    """Row source with lone surrogate → unknown; wire/audit never echo the unit."""
    raw_source = "cli" + _LONE_SURROGATE + "LEAK-SOURCE"
    assert normalize_caller_source(raw_source) == CALLER_SOURCE_UNKNOWN
    poison = {
        "id": "src-surr",
        "source": raw_source,
        "started_at": _iso(-20),
        "ended_at": _iso(-1),
        "topics": '["vault"]',
        "summary": "scalar-safe summary",
    }
    db = fake_db([poison])
    q = asyncio.run(
        continuation_query(ContinuationQueryRequest(caller_source=raw_source, limit=1))
    )
    assert q.schema_version == CONTINUATION_SCHEMA_VERSION
    assert len(q.items) == 1
    assert q.items[0].source == CALLER_SOURCE_UNKNOWN
    size = sessions_mod._continuation_query_serialized_len(q.model_dump())
    assert size <= CONTINUATION_QUERY_SERIALIZED_CAP
    blob = _assert_utf8_jsonable(q.model_dump())
    for needle in _SURROGATE_LEAK_NEEDLES:
        assert needle not in blob
    assert "LEAK-SOURCE" not in blob
    assert db.writes and db.writes[-1][1][1] == "query"
    audit_params = db.writes[-1][1]
    assert audit_params[2] == CALLER_SOURCE_UNKNOWN
    audit_blob = json.dumps(audit_params, ensure_ascii=False)
    for needle in _SURROGATE_LEAK_NEEDLES:
        assert needle not in audit_blob
    assert "LEAK-SOURCE" not in audit_blob
    assert raw_source not in audit_blob


def test_parse_session_topics_surrogate_list_is_gap():
    topics, ok = sessions_mod._parse_session_topics(
        json.dumps([_SURROGATE_TOPIC], ensure_ascii=True)
    )
    assert topics == []
    assert ok is False
    topics2, ok2 = sessions_mod._parse_session_topics([_SURROGATE_TOPIC])
    assert topics2 == []
    assert ok2 is False


def test_normalize_session_start_recent_row_scalar_safe_no_leak():
    """session_start recent normalizer marks gaps; never echoes surrogate/suffix."""
    suffix = "LEAK-START-RECENT-SUFFIX"
    row = {
        "id": ("Z" * CONTINUATION_ID_MAX_LEN) + suffix,
        "source": "cli" + _LONE_SURROGATE + "SRC",
        "topics": json.dumps([_SURROGATE_TOPIC, "vault"], ensure_ascii=True),
        "summary": _SURROGATE_SUMMARY + suffix,
    }
    out = sessions_mod._normalize_session_start_recent_row(row)
    assert out["id"] == ("Z" * CONTINUATION_ID_MAX_LEN)
    assert out["source"] == CALLER_SOURCE_UNKNOWN
    assert out["summary"] is None
    assert out["topics"] == []
    assert "id_truncated" in out["unknown_fields"]
    assert "summary" in out["unknown_fields"]
    assert "topics" in out["unknown_fields"]
    blob = json.dumps(out, ensure_ascii=False)
    blob.encode("utf-8")
    assert suffix not in blob
    for needle in _SURROGATE_LEAK_NEEDLES:
        assert needle not in blob

    valid = {
        "id": "abc123def456",
        "source": "cli",
        "topics": '["vault"]',
        "summary": "ordinary prior",
    }
    ok = sessions_mod._normalize_session_start_recent_row(valid)
    assert ok == {
        "id": "abc123def456",
        "source": "cli",
        "summary": "ordinary prior",
        "topics": ["vault"],
        "unknown_fields": [],
    }
