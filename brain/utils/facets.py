"""The one place that decides what counts as a behavioural facet.

The `personality` table holds two kinds of rows: behavioural profile facets
(how agents should act) and session-topic telemetry (`active_topic_*`). The
topic rows are a recency signal for session_start; they are not knowledge and
do not belong in the graph. Every consumer imports this predicate rather than
re-deriving the rule, so the definition changes in one place.
"""
from __future__ import annotations

from typing import Optional

# Telemetry rows live under this domain with this key prefix.
_TELEMETRY_DOMAIN = "priorities"
_TELEMETRY_KEY_PREFIX = "active_topic"


def is_behavioural_facet(domain: Optional[str], key: Optional[str]) -> bool:
    """True for genuine behavioural facets, False for session-topic telemetry.

    Anchored at the start of the key: a key that merely *contains*
    "active_topic" (e.g. "review_active_topic_policy") is a real facet.
    """
    if not domain or not key:
        return False
    if domain == _TELEMETRY_DOMAIN and key.startswith(_TELEMETRY_KEY_PREFIX):
        return False
    return True
