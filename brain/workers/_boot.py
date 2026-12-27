"""Cooperative boot so in-process workers cannot wedge :8100 /health.

Workers share the uvicorn event loop. A first-tick sqlite/spaCy/ONNX pass
blocks /health (2026-09-04: two 200s then Caddy 502 while ingest stayed up).
Sleep past bind, then yield between heavy items.
"""
from __future__ import annotations

import asyncio
import os

def startup_grace_sec() -> float:
    return float(os.getenv("WORKER_STARTUP_GRACE_SEC", "8"))


async def wait_for_health_bind() -> None:
    """Let uvicorn accept /health before the first worker tick."""
    sec = startup_grace_sec()
    if sec > 0:
        await asyncio.sleep(sec)


async def yield_loop() -> None:
    await asyncio.sleep(0)
