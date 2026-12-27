# brain/api/discovery.py
"""Standard read-only MCP discovery metadata (/.well-known/mcp.json).

Never exposes secrets, internal paths, or personal hostnames. Derives public
origin dynamically from NEURAL_VAULT_PUBLIC_URL or forwarded request headers.
Public in personal / self-host mode; in COMPANY_VAULT mode CompanyAuthMiddleware
continues to require Bearer auth on every non-/health route.
"""
from __future__ import annotations

import os
from typing import Any, Dict
from urllib.parse import urlsplit

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from brain.api.auth import _effective_host, _effective_scheme
from brain.auth_company import company_vault_enabled

router = APIRouter(tags=["discovery"])


def _public_base_url(request: Request) -> str:
    explicit = (os.environ.get("NEURAL_VAULT_PUBLIC_URL") or "").strip().rstrip("/")
    if explicit:
        parsed = urlsplit(explicit)
        if parsed.scheme in ("http", "https") and parsed.netloc and not parsed.query and not parsed.fragment:
            path = parsed.path.rstrip("/")
            return f"{parsed.scheme}://{parsed.netloc}{path}"
    host = _effective_host(request) or "localhost:8100"
    scheme = _effective_scheme(request)
    return f"{scheme}://{host}"


@router.get("/.well-known/mcp.json")
async def mcp_discovery(request: Request) -> JSONResponse:
    base = _public_base_url(request)
    mode = "company" if company_vault_enabled() else "personal"
    payload: Dict[str, Any] = {
        "name": "Neural Vault",
        "version": "3.0.0",
        "mode": mode,
        "url": f"{base}/mcp",
        "endpoint": f"{base}/mcp",
        "description": (
            "Self-hosted, agent-agnostic shared memory, typed knowledge graph, "
            "and closed-loop skill/playbook recall over MCP and REST."
        ),
        "servers": [
            {
                "name": "Neural Vault",
                "version": "3.0.0",
                "transport": {
                    "type": "streamable-http",
                    "url": f"{base}/mcp",
                },
                "authentication": {
                    "type": "bearer",
                    "scheme": "Authorization: Bearer <token>",
                    "scopes": ["read", "write"],
                },
            }
        ],
        "capabilities": {
            "hybrid_search": True,
            "typed_graph_links": True,
            "closed_loop_outcomes": True,
            "stuck_rescue": True,
            "skill_recall": True,
            "review_queue": not company_vault_enabled(),
        },
        "health": f"{base}/health",
    }
    return JSONResponse(
        payload,
        headers={
            "Cache-Control": "public, max-age=300",
            "X-Content-Type-Options": "nosniff",
        },
    )
