# brain/workers/scheduler.py
"""Background worker scheduler using asyncio."""
from __future__ import annotations

import asyncio
import logging
import os
from typing import List

logger = logging.getLogger("workers")


async def start_workers() -> List[asyncio.Task]:
    """Launch all background workers, return task handles.

    Standalone installations enable the queue consumer in selfhost/.env.
    A host that runs a separate consumer can disable it here.
    """
    from brain.workers.cluster_worker import cluster_loop
    from brain.workers.embed_worker import embed_loop
    from brain.workers.lint_worker import lint_loop
    from brain.workers.link_worker import link_loop
    from brain.workers import learning_worker
    from brain.workers.pattern_worker import pattern_loop
    from brain.workers.personality_worker import personality_loop
    from brain.workers.tier_worker import tier_worker_loop
    from brain.workers.toolbox_scanner import toolbox_scan_loop

    tasks = [
        asyncio.create_task(lint_loop(), name="lint"),
        asyncio.create_task(link_loop(), name="links"),
        asyncio.create_task(pattern_loop(), name="patterns"),
        asyncio.create_task(personality_loop(), name="personality"),
        asyncio.create_task(toolbox_scan_loop(), name="toolbox"),
        # P6: tier_worker is DRY_RUN by default — counts demote candidates
        # only. Set TIER_WORKER_DRY_RUN=0 to enable actual demotion.
        asyncio.create_task(tier_worker_loop(), name="tier"),
        # P12: embed catch-up — heals notes that miss vec_chunks_v2 rows.
        asyncio.create_task(embed_loop(), name="embed"),
        # v3 clustering: daily label-propagation refresh (self-gates on
        # CLUSTER_WORKER_ENABLED, returns immediately when disabled).
        asyncio.create_task(cluster_loop(), name="clusters"),
    ]

    if learning_worker.enabled():
        tasks.append(asyncio.create_task(learning_worker.learning_loop(), name="learning"))

    # Use one consumer per database. Preserve the opt-in flag for existing deployments.
    ingest_flag_raw = os.getenv("INGEST_LOOP_ENABLED")
    ingest_loop_enabled = (ingest_flag_raw or "0").strip().lower() in (
        "1", "true", "yes", "on",
    )
    if ingest_loop_enabled:
        from brain.workers.categorization_worker import (
            categorization_enabled,
            categorization_loop,
        )
        from brain.workers.ingest_worker import ingest_loop

        tasks.append(asyncio.create_task(ingest_loop(), name="ingest"))
        print(
            f"[ingest-gate] in-container ingest_loop ENABLED "
            f"(INGEST_LOOP_ENABLED={ingest_flag_raw!r}). Use one queue consumer per database.",
            flush=True,
        )
        if categorization_enabled():
            tasks.append(asyncio.create_task(categorization_loop(), name="categorization"))
            print(
                "[ingest-gate] in-container categorization_loop ENABLED "
                "(INGEST_LOOP_ENABLED + categorization opt-in)",
                flush=True,
            )
    else:
        print(
            f"[ingest-gate] in-container ingest_loop DISABLED "
            f"(INGEST_LOOP_ENABLED={ingest_flag_raw!r}). Queued memories need a separate worker.",
            flush=True,
        )

    logger.info(
        f"Started {len(tasks)} background workers "
        f"(in-container ingest={'on' if ingest_loop_enabled else 'off'})"
    )
    return tasks


async def _run_forever() -> None:
    tasks = await start_workers()
    await asyncio.gather(*tasks)


def main() -> None:
    """Own-process worker supervisor. See brain/entrypoint.sh."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    print("[workers] running in dedicated process (not the uvicorn loop)", flush=True)
    asyncio.run(_run_forever())


if __name__ == "__main__":
    main()
