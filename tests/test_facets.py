"""Separate topic telemetry from behavioral facets using synthetic keys."""
from __future__ import annotations

import pytest

from brain.utils.facets import is_behavioural_facet


@pytest.mark.parametrize(
    "domain,key",
    [
        ("priorities", "active_topic_pytest"),
        ("priorities", "active_topic_abc1234"),
        ("priorities", "active_topic_2D map labels"),
        ("priorities", "active_topic_neural-vault-auth"),
    ],
)
def test_active_topics_are_telemetry(domain, key):
    assert is_behavioural_facet(domain, key) is False


@pytest.mark.parametrize(
    "domain,key",
    [
        ("identity", "name"),
        ("relationship", "collaboration-contract"),
        ("priorities", "prefers_metric_units"),
    ],
)
def test_real_facets_are_kept(domain, key):
    assert is_behavioural_facet(domain, key) is True


def test_missing_values_are_not_facets():
    assert is_behavioural_facet("", "name") is False
    assert is_behavioural_facet("identity", "") is False
    assert is_behavioural_facet(None, None) is False


def test_prefix_match_is_anchored_not_substring():
    """A key merely CONTAINING active_topic is a real facet, not telemetry."""
    assert is_behavioural_facet("priorities", "review_active_topic_policy") is True
