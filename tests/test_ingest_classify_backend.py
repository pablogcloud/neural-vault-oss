# tests/test_ingest_classify_backend.py
"""Legacy classifier coverage plus the daemon's Jev rollout boundary."""
from __future__ import annotations

import asyncio
import json

import pytest

from brain.utils import classification as C
from brain.utils.classification import Taxonomy
from brain.workers import ingest_worker as IW


def _fake_taxonomy() -> Taxonomy:
    return Taxonomy(
        version=1,
        last_updated="2026-07-05",
        axes={"subject": {"primary_eligible": True, "values": {"acme": {}}}},
        hubs={},
        deprecated={},
        raw_yaml="axes:\n  subject:\n    values:\n      acme: {}\n",
    )


@pytest.fixture(autouse=True)
def _taxonomy(monkeypatch):
    monkeypatch.setattr(C, "load_taxonomy", lambda force=False: _fake_taxonomy())


def test_explicit_classifier_default_is_claude(monkeypatch):
    monkeypatch.delenv("INGEST_CLASSIFY_BACKEND", raising=False)
    assert C._backend() == "claude"


def test_backend_reads_env(monkeypatch):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "Local-Agents")
    assert C._backend() == "local-agents"


def test_local_agents_success_sets_backend(monkeypatch):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "local-agents")
    monkeypatch.setattr(C, "_local_agents_classify_raw", lambda *a, **k: {
        "primary_tag": "subject:acme", "secondary_tags": [], "hub_id": None,
        "confidence": 0.95, "classify_rationale": "ok",
    })
    r = C.classify("some content", metadata={"source_type": "insight"})
    assert r.backend == "local-agents"
    assert r.primary_tag == "subject:acme"
    assert r.confidence == pytest.approx(0.95)


def test_local_agents_failure_falls_back_to_claude(monkeypatch):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "local-agents")

    def _boom(*a, **k):
        raise RuntimeError("connection refused")
    monkeypatch.setattr(C, "_local_agents_classify_raw", _boom)
    # Prompt read + claude invocation stubbed so the fallback path completes.
    monkeypatch.setattr(type(C.CLASSIFY_PROMPT_PATH), "read_text", lambda self: "{{content}}")
    monkeypatch.setattr(C, "_run_claude", lambda prompt: '{"primary_tag":"subject:acme","confidence":0.8}')
    r = C.classify("some content", metadata={"source_type": "insight"})
    assert r.backend == "claude"          # fell back
    assert r.primary_tag == "subject:acme"


def test_invalid_tag_from_local_agents_rejected(monkeypatch):
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "local-agents")
    monkeypatch.setattr(C, "_local_agents_classify_raw", lambda *a, **k: {
        "primary_tag": "subject:not-in-taxonomy", "confidence": 0.9,
    })
    r = C.classify("x", metadata={})
    assert r.primary_tag is None
    assert r.confidence == 0.0


def test_salience_from_parsed_clamps():
    s = C._salience_from_parsed({"strength": 99, "decay_factor": 5.0}, "raw")
    assert s.strength == 10.0
    assert s.decay_factor == 1.5


def _legacy_result():
    return C.ClassificationResult(
        primary_tag="subject:acme",
        secondary_tags=["industry:construction"],
        hub_id="hub_engineering",
        confidence=0.91,
        backend="local-agents",
    )


def _capture_notes(monkeypatch):
    captured = []
    monkeypatch.setattr(IW, "_create_note", lambda **kwargs: captured.append(kwargs))
    return captured


def test_daemon_ingest_uses_legacy_classifier_when_jev_disabled(monkeypatch):
    monkeypatch.setenv("JEV_REMOTE_ENABLED", "0")
    monkeypatch.setenv("JEV_API_KEY", "configured-but-disabled")
    monkeypatch.setenv("INGEST_CLASSIFY_BACKEND", "local-agents")
    classify_calls = []
    salience_calls = []

    def classify(content, metadata):
        classify_calls.append((content, metadata, C._backend()))
        return _legacy_result()

    def score_salience(content, metadata, primary_tag):
        salience_calls.append((content, metadata, primary_tag))
        return C.SalienceResult(strength=8.25)

    monkeypatch.setattr(IW, "classify", classify, raising=False)
    monkeypatch.setattr(IW, "score_salience", score_salience, raising=False)
    captured = _capture_notes(monkeypatch)

    asyncio.run(
        IW.process_artifact(
            {
                "type": "insight",
                "content": "A durable captured insight",
                "source_url": "https://example.test/source",
                "metadata": '{"author":"codex-laptop","tags":["practice:delivery"]}',
            }
        )
    )

    assert classify_calls == [
        (
            "A durable captured insight",
            {
                "source_type": "session_insight",
                "source_url": "https://example.test/source",
            },
            "local-agents",
        )
    ]
    assert salience_calls == [
        (
            "A durable captured insight",
            {
                "source_type": "session_insight",
                "source_url": "https://example.test/source",
            },
            "subject:acme",
        )
    ]
    assert len(captured) == 1
    note = captured[0]
    assert note["category"] == "subject"
    assert note["strength"] == 8.25
    assert note["target_hub_id"] == "hub_engineering"
    assert note.get("enqueue_categorization", False) is False
    assert note["tags"] == [
        "subject:acme",
        "industry:construction",
        "practice:delivery",
        "provenance:codex",
    ]


def test_daemon_ingest_uses_legacy_classifier_when_jev_key_missing(monkeypatch):
    monkeypatch.setenv("JEV_REMOTE_ENABLED", "1")
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    classify_calls = []
    salience_calls = []

    def classify(content, metadata):
        classify_calls.append((content, metadata))
        return _legacy_result()

    def score_salience(content, metadata, primary_tag):
        salience_calls.append((content, metadata, primary_tag))
        return C.SalienceResult(strength=6.5)

    monkeypatch.setattr(IW, "classify", classify, raising=False)
    monkeypatch.setattr(IW, "score_salience", score_salience, raising=False)
    captured = _capture_notes(monkeypatch)
    body = "A sufficiently long captured artifact body for the legacy ingest path."

    asyncio.run(
        IW.process_artifact(
            {
                "type": "text",
                "content": body,
                "source_url": None,
                "metadata": '{"author":"codex-laptop"}',
            }
        )
    )

    assert classify_calls == [(body, {"source_type": "text", "source_url": None})]
    assert salience_calls == [
        (body, {"source_type": "text", "source_url": None}, "subject:acme")
    ]
    assert len(captured) == 1
    note = captured[0]
    assert note["category"] == "subject"
    assert note["strength"] == 6.5
    assert note["target_hub_id"] == "hub_engineering"
    assert note.get("enqueue_categorization", False) is False
    assert note["tags"] == [
        "subject:acme",
        "industry:construction",
        "text",
        "provenance:codex",
    ]


@pytest.mark.parametrize("artifact_type", ["insight", "text"])
@pytest.mark.parametrize("confidence", [0.91, 0.2])
@pytest.mark.parametrize("enabled,key", [("1", "test-key"), ("0", "test-key"), ("1", ""), ("1", "   ")])
def test_hybrid_ingest_matches_legacy(monkeypatch, artifact_type, confidence, enabled, key):
    from unittest.mock import Mock

    cls = _legacy_result()
    cls.primary_tag = "kind:lesson"
    cls.confidence = confidence
    classifier = Mock(return_value=cls)
    salience = Mock(return_value=C.SalienceResult(strength=8.25))
    monkeypatch.setattr(IW, "classify", classifier)
    monkeypatch.setattr(IW, "score_salience", salience)
    captured = _capture_notes(monkeypatch)
    job = {
        "type": artifact_type,
        "content": "A durable captured insight with enough content for section ingestion.",
        "source_url": None,
        "metadata": '{"author":"codex","tags":["practice:delivery"]}',
    }
    monkeypatch.setenv("JEV_REMOTE_ENABLED", "0")
    asyncio.run(IW.process_artifact(job))
    legacy = captured.pop()
    legacy_calls = (classifier.call_args_list[:], salience.call_args_list[:])
    classifier.reset_mock()
    salience.reset_mock()
    monkeypatch.setenv("JEV_REMOTE_ENABLED", enabled)
    monkeypatch.setenv("JEV_API_KEY", key)
    asyncio.run(IW.process_artifact(job))
    note = captured.pop()
    assert (classifier.call_args_list, salience.call_args_list) == legacy_calls
    assert note.pop("enqueue_categorization", False) is (enabled == "1" and bool(key.strip()))
    legacy.pop("enqueue_categorization", None)
    assert note == legacy
    assert note["category"] == ("lesson" if confidence >= 0.5 else "unsorted")
    assert note["strength"] == (8.25 if confidence >= 0.5 else 4.0)
    assert salience.call_count == (1 if confidence >= 0.5 else 0)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("tags", ["bad-string", 42, ["practice:delivery", 9, {}, "kind:lesson"]])
def test_metadata_tags_sanitized_on_both_paths(monkeypatch, enabled, tags):
    monkeypatch.setenv("JEV_REMOTE_ENABLED", "1" if enabled else "0")
    monkeypatch.setenv("JEV_API_KEY", "test-key")
    monkeypatch.setattr(IW, "classify", lambda *_a, **_kw: _legacy_result())
    monkeypatch.setattr(IW, "score_salience", lambda *_a, **_kw: C.SalienceResult(strength=8.25))
    captured = _capture_notes(monkeypatch)
    asyncio.run(IW.process_artifact({
        "type": "insight", "content": "A captured insight", "source_url": None,
        "metadata": json.dumps({"author": "codex", "tags": tags}),
    }))
    expected = ["subject:acme", "industry:construction"]
    if isinstance(tags, list):
        expected += ["practice:delivery", "kind:lesson"]
    assert captured[0]["tags"] == expected + ["provenance:codex"]
