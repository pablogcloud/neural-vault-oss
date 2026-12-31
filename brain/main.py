# brain/main.py
"""Neural Vault 3.0 Brain API."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

logger = logging.getLogger("brain.main")

from brain.api import (
    admin_notes,
    taxonomy,
    search,
    brief,
    freshness,
    outcomes,
    ledger,
    learning,
    playbooks,
    stuck,
    personality,
    toolbox,
    sessions,
    memory,
    notes,
    links,
    lint,
    patterns,
    ingest,
    workers,
    agent_config,
    auth,
    review,
    discovery,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize schema, then serve HTTP.

    Background workers (link/embed/lint/…) must NOT run on this event loop.
    spaCy/ONNX hold the GIL; in-process ticks 502 Caddy while ingest/DB
    stay fine (2026-09-04). Default: workers are a sibling process started
    by entrypoint.sh (`python -m brain.workers.scheduler`). Break-glass:
    BRAIN_INPROCESS_WORKERS=1 restores the old in-loop tasks.
    """
    import os

    from brain.migrate import init_schema

    init_schema()

    worker_tasks: list = []
    kick = None
    inprocess = (os.getenv("BRAIN_INPROCESS_WORKERS") or "0").strip().lower() in (
        "1", "true", "yes", "on",
    )
    if inprocess:
        from brain.workers.scheduler import start_workers

        async def _start_workers_after_bind():
            await asyncio.sleep(2)
            worker_tasks.extend(await start_workers())

        kick = asyncio.create_task(_start_workers_after_bind())
    try:
        yield
    finally:
        if kick is not None:
            kick.cancel()
        for task in worker_tasks:
            task.cancel()


app = FastAPI(
    title="Neural Vault 3.0 Brain API",
    version="3.0.0",
    lifespan=lifespan,
)

# Configurable CORS (defaults to localhost/same-origin; set VAULT_CORS_ORIGINS=* to widen).
import os as _os
from brain.auth_company import company_vault_enabled as _company_vault_enabled, extract_bearer as _extract_bearer, secrets_equal as _secrets_equal

_raw_cors = (_os.environ.get("VAULT_CORS_ORIGINS") or "").strip()
_cors_origins = (
    ["*"]
    if _raw_cors == "*"
    else [o.strip() for o in _raw_cors.split(",") if o.strip()]
    or [
        "http://localhost:8100",
        "http://127.0.0.1:8100",
        "http://localhost:3333",
        "http://127.0.0.1:3333",
    ]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_PERSONAL_PUBLIC_PATHS = frozenset({
    "/health",
    "/.well-known/mcp.json",
    "/login",
    "/login/",
    "/auth/login",
    "/auth/logout",
    "/auth/verify",
})


@app.middleware("http")
async def _personal_api_token_gate(request: Request, call_next):
    """Enforce optional app-level Bearer auth in personal mode when configured."""
    if not _company_vault_enabled():
        expected = (
            _os.environ.get("VAULT_API_TOKEN")
            or _os.environ.get("NEURAL_VAULT_API_TOKEN")
            or ""
        ).strip()
        if expected and request.method != "OPTIONS" and request.url.path not in _PERSONAL_PUBLIC_PATHS:
            provided = _extract_bearer(request.headers.get("authorization"))
            if not provided or not _secrets_equal(provided, expected):
                return JSONResponse(status_code=401, content={"detail": "unauthorized"})
    return await call_next(request)

# Register all routers
app.include_router(search.router)
app.include_router(brief.router)
app.include_router(freshness.router)
app.include_router(outcomes.router)
app.include_router(ledger.router)
app.include_router(learning.router)
app.include_router(playbooks.router)
app.include_router(stuck.router)
app.include_router(personality.router)
app.include_router(toolbox.router)
app.include_router(sessions.router)
app.include_router(memory.router)
app.include_router(notes.router)
app.include_router(links.router)
app.include_router(lint.router)
app.include_router(patterns.router)
app.include_router(taxonomy.router)
app.include_router(ingest.router)
app.include_router(workers.router)
app.include_router(agent_config.router)
app.include_router(auth.router)
app.include_router(review.router)
app.include_router(discovery.router)
app.include_router(admin_notes.graduate_router)

# No-op unless COMPANY_VAULT is set before process start.
from brain.auth_company import configure_company_vault

configure_company_vault(app)


@app.get("/health")
async def health():
    """Health check endpoint.

    This is the endpoint the docker healthcheck and scripts/healthcheck.sh
    actually probe. Report ingest progress even when the API can still serve reads.
    """
    # The notes count is INSIDE the guard too. A transient OperationalError
    # here (locked DB, I/O blip, mid-swap) would otherwise propagate as a 500
    # — and healthcheck.sh restarts the stack on two non-2xx responses. The
    # liveness probe must never be able to fail the process it is reporting on.
    notes = None
    try:
        from brain.database import read_query

        notes = read_query("SELECT COUNT(*) as c FROM notes")[0]["c"]
        # Imported INSIDE the try: a stale or broken import here previously
        # raised before the guard, returning 500 from the liveness probe and
        # triggering healthcheck.sh's every-60s stack restart — the very loop
        # this endpoint was corrected to avoid. Liveness must degrade to
        # "unknown", never to 500.
        from brain.api.lint import _ingest_stalled, _oldest_pending_hours

        oldest_pending_hours = _oldest_pending_hours()
        ingest_stalled = _ingest_stalled()
    except Exception:  # noqa: BLE001
        # Never let the liveness probe take down the health endpoint itself —
        # but do NOT silently claim health. Log it and say "unknown", so a
        # broken liveness query is visible rather than masquerading as ok.
        logger.exception("ingest liveness probe failed in /health")
        oldest_pending_hours = 0.0
        ingest_stalled = False
        probe_ok = False
    else:
        probe_ok = True

    # ALWAYS 200 while the API can serve. /health is a LIVENESS probe:
    # scripts/healthcheck.sh runs every minute, uses `curl -fsS` (which fails
    # on any non-2xx), and on two consecutive failures runs
    # `systemctl restart neural-vault-stack.service`. Returning 503 for a
    # stalled ingest would therefore restart the brain container every 60s —
    # and since the ingest worker is a SEPARATE host service and the queue
    # state persists, the restart cannot clear the condition. That is an
    # infinite restart loop: a self-inflicted outage strictly worse than the
    # silent stall it was meant to surface.
    #
    # Ingest liveness is reported as a FIELD here (and scored on
    # /lint/health) so monitoring can alert on it without any restart
    # machinery treating it as "the app is down".
    payload = {
        "status": "ok",
        "ingest": ("ok" if probe_ok and not ingest_stalled
                   else "stalled" if probe_ok else "unknown"),
        "notes": notes,
        "version": "3.0.0",
        "ingest_stalled": ingest_stalled,
        "oldest_pending_hours": round(oldest_pending_hours, 2),
    }
    from brain.auth_company import company_vault_enabled

    if company_vault_enabled():
        try:
            from pathlib import Path

            text = Path(__file__).with_name("company_instructions.md").read_text(
                encoding="utf-8"
            )
            first = text.splitlines()[0] if text else ""
            if first.lower().startswith("version:"):
                payload["company_instructions_version"] = first.split(":", 1)[1].strip()
        except Exception:
            logger.exception("company instructions version unavailable")
    return payload


if __name__ == "__main__":
    import uvicorn
    from brain.config import BRAIN_API_PORT

    uvicorn.run(app, host="0.0.0.0", port=BRAIN_API_PORT)
