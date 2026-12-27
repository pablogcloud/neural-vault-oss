# brain/workers/lint_worker.py
"""Scheduled lint checks at varying depth.

P8: scope watermarks live in worker_state ('lint:quick', 'lint:full',
'lint:deep'). Surviving restarts means a long-running container that
gets recreated doesn't burn an extra deep pass right after boot, and a
container that's been down for a week DOES catch up on schedule.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from brain.config import LINT_DEEP_INTERVAL, LINT_FULL_INTERVAL, LINT_QUICK_INTERVAL
from brain.workers._state_helper import get_watermark, save_watermark

logger = logging.getLogger("lint")


def _seconds_since(name: str) -> float:
    ts = get_watermark(name)
    if ts is None:
        # Never run -> treat as long-overdue so it fires on first tick.
        return float("inf")
    return (datetime.now(timezone.utc) - ts).total_seconds()


async def lint_loop() -> None:
    """Run lint at different intervals: quick/6h, full/24h, deep/weekly."""
    from brain.workers._boot import wait_for_health_bind
    await wait_for_health_bind()
    # On first boot of a brand-new container, seed all three watermarks to
    # "now" so the worker doesn't instantly fire all three scopes. The
    # individual scope watermarks survive restart after that.
    for scope in ("lint:quick", "lint:full", "lint:deep"):
        if get_watermark(scope) is None:
            save_watermark(scope, payload={"seeded_at_boot": True})

    while True:
        try:
            if _seconds_since("lint:quick") >= LINT_QUICK_INTERVAL:
                from brain.api.lint import run_lint, LintRequest
                result = await run_lint(LintRequest(scope="quick"))
                logger.info("Quick lint: %s" % result)
                save_watermark("lint:quick", payload=dict(result))

            if _seconds_since("lint:full") >= LINT_FULL_INTERVAL:
                from brain.api.lint import run_lint, LintRequest
                result = await run_lint(LintRequest(scope="full"))
                logger.info("Full lint: %s" % result)
                save_watermark("lint:full", payload=dict(result))

            if _seconds_since("lint:deep") >= LINT_DEEP_INTERVAL:
                from brain.api.lint import run_lint, LintRequest
                result = await run_lint(LintRequest(scope="deep"))
                logger.info("Deep lint: %s" % result)
                save_watermark("lint:deep", payload=dict(result))

        except Exception as e:
            logger.error(f"Lint error: {e}")
        await asyncio.sleep(300)  # Check every 5 min
