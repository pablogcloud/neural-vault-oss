#!/usr/bin/env python3
"""Host-side runner for note ingest and asynchronous Jev categorization.

Capture and local indexing run immediately. Remote kind categorization is a
separate, explicitly enabled task, so provider latency cannot block ingest.
All other vault workers continue to run inside the brain container.

Run via systemd (preferred) or directly:

    VAULT_DIR=/data/vault \
    python3 /data/neural-vault/scripts/run_ingest_worker.py

Logs to stdout/stderr. Failures don't terminate the loop — `ingest_loop`
catches per-job exceptions and marks them failed in `ingest_queue`.
The runner itself only exits on KeyboardInterrupt or a true crash.
"""
from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Default VAULT_DIR matches the container's compose env so we hit the same
# brain.db. Override via env if you need a different path.
os.environ.setdefault("VAULT_DIR", str(REPO_ROOT / "vault"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
log = logging.getLogger("ingest-runner")


async def main() -> int:
    from brain.workers.categorization_worker import categorization_loop
    from brain.workers.ingest_worker import ingest_loop

    log.info("ingest worker starting | VAULT_DIR=%s", os.environ["VAULT_DIR"])
    stop = asyncio.Event()

    def _request_stop(signame: str) -> None:
        log.info("received %s, requesting stop", signame)
        stop.set()

    loop = asyncio.get_running_loop()
    for s in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(s, _request_stop, signal.Signals(s).name)

    worker_tasks = [
        asyncio.create_task(ingest_loop(), name="ingest"),
        asyncio.create_task(categorization_loop(), name="categorization"),
    ]
    stopper = asyncio.create_task(stop.wait(), name="stop-waiter")
    exit_code = 0

    try:
        done, _pending = await asyncio.wait(
            {*worker_tasks, stopper},
            return_when=asyncio.FIRST_COMPLETED,
        )
        # A worker returning normally is also a failure: both loops are
        # expected to live until systemd stops the sidecar.
        for worker_task in worker_tasks:
            if worker_task not in done:
                continue
            exit_code = 1
            if worker_task.cancelled():
                log.error("%s was cancelled unexpectedly", worker_task.get_name())
                continue
            exc = worker_task.exception()
            if exc is None:
                log.error("%s exited unexpectedly", worker_task.get_name())
            else:
                log.error(
                    "%s crashed: %s", worker_task.get_name(), exc, exc_info=exc
                )
    finally:
        for task in [*worker_tasks, stopper]:
            if not task.done():
                task.cancel()
        await asyncio.gather(*worker_tasks, stopper, return_exceptions=True)
        log.info("ingest worker stopped")
    return exit_code


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
