# tests/test_grok_verdict_validation.py
"""The grok CLI backend must fall back to claude on any UNUSABLE output.

Round-3 review: `_looks_like_a_verdict` originally accepted any JSON object
containing one of primary_tag/strength/confidence, so an exit-0 grok reply
like {"error": "token expired", "confidence": 0} passed, suppressed the
claude fallback, and was written as an unclassified note while the job was
marked done — a silent quality failure with no test covering it.
"""
from __future__ import annotations

from brain.utils.classification import _looks_like_a_verdict


def test_accepts_a_real_classification():
    raw = '{"primary_tag": "kind:problem", "confidence": 0.92}'
    assert _looks_like_a_verdict(raw, "classify") is True


def test_rejects_tag_without_confidence():
    """Round-5 finding: classify() gates on confidence >= 0.5, so a payload
    with a tag but no confidence decays to 0.0 and the artifact is filed as
    kind:unsorted while the job is marked done — a silent quality failure."""
    assert _looks_like_a_verdict('{"primary_tag": "kind:problem"}', "classify") is False


def test_accepts_a_real_salience():
    assert _looks_like_a_verdict('{"strength": 7.5}', "salience") is True


def test_rejects_error_payload_even_with_expected_key():
    """The exact shape that slipped through: an error object carrying a
    confidence field."""
    raw = '{"error": "token expired", "confidence": 0}'
    assert _looks_like_a_verdict(raw, "classify") is False


def test_rejects_empty_object():
    assert _looks_like_a_verdict("{}", "classify") is False


def test_rejects_confidence_only_with_no_tag():
    """confidence alone is not a classification."""
    assert _looks_like_a_verdict('{"confidence": 0.9}', "classify") is False


def test_rejects_blank_primary_tag():
    assert _looks_like_a_verdict('{"primary_tag": "   "}', "classify") is False


def test_rejects_non_numeric_strength():
    assert _looks_like_a_verdict('{"strength": "high"}', "salience") is False


def test_rejects_prose():
    assert _looks_like_a_verdict("Sure! Here's my answer.", "classify") is False


def test_combined_requires_tag_confidence_and_strength():
    assert _looks_like_a_verdict('{"primary_tag": "kind:finding"}', "combined") is False
    # tag + strength but no confidence is still not usable
    assert _looks_like_a_verdict(
        '{"primary_tag": "kind:finding", "strength": 6}', "combined"
    ) is False
    assert _looks_like_a_verdict(
        '{"primary_tag": "kind:finding", "confidence": 0.8, "strength": 6}', "combined"
    ) is True


def test_rejects_low_confidence_so_claude_gets_a_turn():
    """Round-6: a 0.1-confidence verdict is not actionable — classify()
    files anything under 0.5 as kind:unsorted. Accepting it suppressed the
    claude fallback and silently buried the artifact. Grok being unsure is
    exactly when the better classifier should run."""
    raw = '{"primary_tag": "kind:problem", "confidence": 0.1}'
    assert _looks_like_a_verdict(raw, "classify") is False


def test_rejects_nan_confidence():
    """Round-6: float('NaN') parses, and the downstream clamp
    max(0.0, min(1.0, x)) turns NaN into a BOUND — promoting malformed
    uncertainty to maximum certainty."""
    assert _looks_like_a_verdict('{"primary_tag": "k:p", "confidence": "NaN"}', "classify") is False


def test_rejects_nan_strength():
    assert _looks_like_a_verdict('{"strength": "NaN"}', "salience") is False


def test_rejects_infinite_strength():
    assert _looks_like_a_verdict('{"strength": "Infinity"}', "salience") is False
