# brain/workers/personality_worker.py
"""Extract personality signals from completed sessions."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Set

from brain.database import read_query

logger = logging.getLogger("personality")


async def personality_loop() -> None:
    """Analyze closed sessions for personality signals every hour."""
    from brain.workers._boot import wait_for_health_bind
    await wait_for_health_bind()
    processed: Set[str] = set()
    while True:
        try:
            sessions = read_query(
                """SELECT id, topics FROM sessions
                   WHERE ended_at IS NOT NULL
                   ORDER BY started_at DESC LIMIT 20"""
            )
            for s in sessions:
                if s["id"] in processed:
                    continue
                await extract_signals(s)
                processed.add(s["id"])
                if len(processed) > 500:
                    processed = set(list(processed)[-200:])
        except Exception as e:
            logger.error(f"Personality worker error: {e}")
        await asyncio.sleep(3600)


async def extract_signals(session: dict) -> None:
    """Extract personality updates from session data."""
    from brain.api.personality import update_personality, _is_junk_priority
    from brain.models import PersonalityUpdate

    topics = json.loads(session["topics"] or "[]")

    # Update priorities based on recent topics. Skip scrape noise (shell/path
    # tokens, session-judge field names like reason/duration_s/args_summary,
    # generic dev words) at WRITE time using the same predicate the read path
    # filters with — stops the junk from ever entering the priorities table
    # rather than only hiding it in session_start.
    for topic in topics[:3]:
        key = f"active_topic_{topic}"
        if _is_junk_priority({"key": key}):
            continue
        await update_personality(
            PersonalityUpdate(
                domain="priorities",
                key=key,
                value=f"Working on {topic}",
                session_id=session["id"],
            )
        )
