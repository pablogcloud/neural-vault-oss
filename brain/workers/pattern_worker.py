# brain/workers/pattern_worker.py
"""Cross-session pattern discovery."""
from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter

from brain.config import PATTERN_INTERVAL
from brain.database import read_query

logger = logging.getLogger("patterns")


async def pattern_loop() -> None:
    """Discover patterns across sessions every PATTERN_INTERVAL.

    P8: respects the worker_state watermark so a restart loop doesn't
    re-fire detection passes within seconds of each crash.
    """
    from brain.workers._boot import wait_for_health_bind
    from brain.workers._state_helper import get_watermark, save_watermark
    from datetime import datetime, timezone
    await wait_for_health_bind()
    while True:
        last = get_watermark("pattern_worker")
        due = (
            last is None
            or (datetime.now(timezone.utc) - last).total_seconds() >= PATTERN_INTERVAL
        )
        if due:
            try:
                await detect_recurring_topics()
                await detect_tool_preferences()
                await detect_knowledge_gaps()
                from brain.api.links import apply_decay
                await apply_decay()
                save_watermark("pattern_worker")
            except Exception as e:
                logger.error(f"Pattern error: {e}")
        # Re-check every 5 min so we catch the moment we cross the interval.
        await asyncio.sleep(min(PATTERN_INTERVAL, 300))


async def detect_recurring_topics() -> None:
    """Find topics that appear across many sessions."""
    rows = read_query(
        "SELECT topics FROM sessions WHERE ended_at IS NOT NULL ORDER BY started_at DESC LIMIT 50"
    )
    all_topics: list = []
    for r in rows:
        all_topics.extend(json.loads(r["topics"] or "[]"))
    counts = Counter(all_topics)
    for topic, count in counts.most_common(10):
        if count >= 3:
            from brain.api.patterns import record_pattern

            await record_pattern(
                type="recurring_topic",
                description=f"Topic '{topic}' appeared in {count} recent sessions",
                evidence=[{"topic": topic, "count": count}],
                confidence=min(1.0, count / 10),
            )


async def detect_tool_preferences() -> None:
    """Track which tools the user uses most."""
    rows = read_query(
        "SELECT id, name, use_count, category FROM toolbox ORDER BY use_count DESC LIMIT 20"
    )
    for r in rows:
        if r["use_count"] >= 5:
            from brain.api.patterns import record_pattern

            await record_pattern(
                type="tool_preference",
                description=f"Frequently uses {r['name']} ({r['category']}): {r['use_count']} times",
                evidence=[{"tool_id": r["id"], "count": r["use_count"]}],
                confidence=min(1.0, r["use_count"] / 20),
            )


async def detect_knowledge_gaps() -> None:
    """Find topics frequently searched but poorly covered.

    P14: was an unbounded scan + GROUP BY of every insight artifact ever
    captured. The outer LIMIT only caps the result set, not the work
    SQLite does to compute the aggregate. Bounded to the last 90 days +
    backed by a (type, created_at) composite index — keeps cost flat as
    artifact history grows.
    """
    rows = read_query(
        """SELECT sa.content as query, COUNT(*) as c FROM session_artifacts sa
           WHERE sa.type = 'insight'
             AND sa.content LIKE '%?%'
             AND sa.created_at >= datetime('now', '-90 days')
           GROUP BY sa.content
           HAVING c >= 2
           LIMIT 10"""
    )
    for r in rows:
        from brain.api.patterns import record_pattern

        await record_pattern(
            type="knowledge_gap",
            description=f"Frequently asked: {r['query'][:100]}",
            confidence=0.4,
        )
