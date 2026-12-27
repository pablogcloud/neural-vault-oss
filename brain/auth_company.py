# brain/auth_company.py
"""Company-vault auth: admin VAULT_API_TOKEN or per-profile Bearer keys.

Active only when COMPANY_VAULT is 1/true/yes/on. Personal mode never installs
this middleware.
"""
from __future__ import annotations

import hmac
import os
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response

_PATH_KEY = re.compile(r"^/p/([^/]+)(/.*)?$")
_current_request: ContextVar[Optional[Request]] = ContextVar(
    "company_request", default=None
)


def company_vault_enabled() -> bool:
    return os.environ.get("COMPANY_VAULT", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def admin_token() -> str:
    return os.environ.get("VAULT_API_TOKEN", "").strip()


def portal_token() -> str:
    return os.environ.get("COMPANY_VAULT_PORTAL_TOKEN", "").strip()


def secrets_equal(left: str, right: str) -> bool:
    """Constant-time compare. Different lengths return False."""
    try:
        return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))
    except Exception:
        return False


@dataclass(frozen=True)
class AuthContext:
    role: str  # "admin" | "profile" | "portal_service"
    profile: Optional[object] = None

    @property
    def provenance_slug(self) -> str:
        if self.profile is not None:
            return self.profile.slug
        return "admin"


def extract_bearer(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    if not authorization.lower().startswith("bearer "):
        return None
    token = authorization[7:].strip()
    return token or None


def resolve_auth(raw_token: Optional[str]) -> Optional[AuthContext]:
    if not raw_token:
        return None
    expected = admin_token()
    if expected and secrets_equal(raw_token, expected):
        return AuthContext(role="admin")
    expected_portal = portal_token()
    if expected_portal and secrets_equal(raw_token, expected_portal):
        return AuthContext(role="portal_service")
    from brain.profiles import resolve_profile_by_key

    profile = resolve_profile_by_key(raw_token)
    if profile is not None:
        return AuthContext(role="profile", profile=profile)
    return None


def current_request() -> Optional[Request]:
    return _current_request.get()


def get_auth(request: Optional[Request]) -> Optional[AuthContext]:
    if request is None:
        return None
    return getattr(request.state, "auth", None)


def require_admin(request: Request) -> AuthContext:
    auth = get_auth(request)
    if auth is None or auth.role != "admin":
        raise HTTPException(status_code=403, detail="admin token required")
    return auth


def require_auth(request: Request) -> AuthContext:
    auth = get_auth(request)
    if auth is None:
        raise HTTPException(status_code=401, detail="unauthorized")
    return auth


def enforce_company_admin_here() -> None:
    """403 when the current HTTP request in company mode is not an admin.

    Workers and direct callers have no request. Personal mode does not check.
    """
    if not company_vault_enabled():
        return
    request = current_request()
    if request is None:
        return
    auth = get_auth(request)
    if auth is None or auth.role != "admin":
        raise HTTPException(status_code=403, detail="admin token required")


# Profile keys may only hit these write prefixes (fail-closed elsewhere).
# Personality, lint, judge, extract, taxonomy decide, flush, and working-memory
# refresh are admin-only. They are not in this list.
_PROFILE_WRITE_ALLOW = (
    "/sessions/",
    "/lessons/",
    "/search/",
    "/notes/",
    "/memory/",
    "/patterns/",
    "/toolbox/",
    "/links/",
)


def _is_admin_only(path: str) -> bool:
    """Operations behind the nine profile-denied MCP tools, on every method."""
    if path.startswith("/personality"):
        return True
    if path.startswith("/lint"):
        return True
    if path.startswith("/admin"):
        return True
    if "refresh-working-memory" in path:
        return True
    if "/judge" in path:
        return True
    if "extract-insights" in path:
        return True
    if path.startswith("/taxonomy") and "decide" in path:
        return True
    if "flush-batch" in path:
        return True
    return False


def _normalize_path(path: str) -> str:
    if path != "/" and path.endswith("/"):
        return path[:-1]
    return path


def _one_segment(path: str, prefix: str) -> bool:
    if not path.startswith(prefix):
        return False
    rest = path[len(prefix):]
    return bool(rest) and "/" not in rest


# Exact method+path. A longer path is not a match.
_PORTAL_EXACT = {
    ("POST", "/search"),
    ("GET", "/memory/notes-by-category"),
    ("GET", "/memory/working-memory"),
    ("GET", "/graph"),
}


def portal_path_allowed(method: str, path: str) -> bool:
    """portal_service allowlist. Method plus exact path, never a prefix."""
    method = method.upper()
    normal = _normalize_path(path or "/")
    if (method, normal) in _PORTAL_EXACT:
        return True
    if method == "GET" and _one_segment(normal, "/notes/"):
        return True
    if method == "GET" and _one_segment(normal, "/search/neighbors/"):
        return True
    if method == "GET" and _one_segment(normal, "/memory/recall-path/"):
        return True
    return False


# Content-free reads and the writes a profile key still performs.
# Every other route is 401 for a non-service profile key.
_PROFILE_EXACT = {
    ("GET", "/sessions/continuation/status"),
    ("GET", "/toolbox/lookup"),
    ("GET", "/toolbox/status"),
    ("GET", "/toolbox/suggest"),
    ("POST", "/toolbox/update"),
    ("POST", "/toolbox/report-failure"),
    ("POST", "/toolbox/record-use"),
    ("POST", "/toolbox/record-use-by-tool"),
    ("POST", "/lessons/capture"),
    ("POST", "/patterns/record"),
}


def profile_key_allowed(method: str, path: str) -> bool:
    """Allowlist for a non-service profile key. Default is deny."""
    method = method.upper()
    normal = _normalize_path(path or "/")
    if (method, normal) in _PROFILE_EXACT:
        return True
    parts = [part for part in normal.split("/") if part]
    if (
        method == "GET"
        and len(parts) == 3
        and parts[0] == "sessions"
        and parts[2] == "capture-status"
    ):
        return True
    if (
        method == "POST"
        and len(parts) == 3
        and parts[0] == "sessions"
        and parts[2] in {"insight", "artifact", "end"}
    ):
        return True
    return False


def _profile_path_allowed(method: str, path: str) -> bool:
    if _is_admin_only(path):
        return False
    if method in {"GET", "HEAD", "OPTIONS"}:
        if path.startswith("/profiles"):
            return False
        if path.startswith("/ingest"):
            return False
        if path.startswith("/workers"):
            return False
        return True
    if path.startswith("/profiles"):
        return False
    if path.startswith("/ingest"):
        return False
    if path.startswith("/workers"):
        return False
    return any(path.startswith(prefix) for prefix in _PROFILE_WRITE_ALLOW)


class CompanyAuthMiddleware(BaseHTTPMiddleware):
    """Fail-closed Bearer gate when COMPANY_VAULT=1. /health stays open."""

    async def dispatch(self, request: Request, call_next) -> Response:
        if not company_vault_enabled():
            return await call_next(request)

        path = request.url.path or "/"
        if path == "/health" or path.startswith("/health/"):
            return await call_next(request)

        raw = extract_bearer(request.headers.get("authorization"))
        auth = resolve_auth(raw)
        if auth is None:
            return JSONResponse({"detail": "unauthorized"}, status_code=401)

        identity_header_name = (os.environ.get("VAULT_IDENTITY_HEADER") or "x-vault-identity").strip().lower()
        identity_header = request.headers.get(identity_header_name)
        if identity_header:
            # The header counts only next to the portal bearer.
            if auth.role != "portal_service":
                return JSONResponse({"detail": "unauthorized"}, status_code=401)
            from brain.access import IdentityError, verify_identity

            try:
                request.state.identity = verify_identity(identity_header, time.time())
            except IdentityError:
                return JSONResponse({"detail": "unauthorized"}, status_code=401)
        elif auth.role == "portal_service":
            return JSONResponse({"detail": "unauthorized"}, status_code=401)

        if auth.role == "portal_service" and not portal_path_allowed(request.method, path):
            return JSONResponse({"detail": "unauthorized"}, status_code=401)

        if (
            auth.role == "profile"
            and not _profile_service_flag(auth.profile)
            and not profile_key_allowed(request.method, path)
        ):
            return JSONResponse({"detail": "unauthorized"}, status_code=401)

        if auth.role == "profile" and not _profile_path_allowed(request.method, path):
            return JSONResponse(
                {"detail": "profile key not allowed for this endpoint"},
                status_code=403,
            )

        request.state.auth = auth
        token = _current_request.set(request)
        try:
            return await call_next(request)
        finally:
            _current_request.reset(token)


class PathKeyMiddleware:
    """Rewrite /p/<key>/... into the real path and a Bearer header.

    The key is not written to a log here. install_log_mask covers any line
    that still contains it.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http":
            path = scope.get("path") or "/"
            match = _PATH_KEY.match(path)
            if match:
                key = match.group(1)
                rest = match.group(2) or "/"
                if not rest.startswith("/"):
                    rest = "/" + rest
                scope = dict(scope)
                scope["path"] = rest if rest else "/"
                scope["raw_path"] = scope["path"].encode("utf-8")
                headers = list(scope.get("headers") or [])
                if not any(name.lower() == b"authorization" for name, _ in headers):
                    headers.append((b"authorization", b"Bearer " + key.encode("utf-8")))
                scope["headers"] = headers
        await self.app(scope, receive, send)


def _profile_service_flag(profile) -> bool:
    from brain.access import _profile_is_service

    return _profile_is_service(profile)


def configure_company_vault(app: FastAPI) -> None:
    """Mount company routes and middleware. No-op when COMPANY_VAULT is unset."""
    if not company_vault_enabled():
        return
    from brain.access import graph_router
    from brain.api import admin_notes, lessons, profiles
    from brain.log_mask import install_log_mask

    app.include_router(profiles.router)
    app.include_router(lessons.router)
    app.include_router(admin_notes.router)
    app.include_router(graph_router)
    # Starlette runs the last-added middleware first.
    app.add_middleware(CompanyAuthMiddleware)
    app.add_middleware(PathKeyMiddleware)
    install_log_mask()
