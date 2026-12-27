# brain/api/auth.py
"""Browser login, logout, session status, and Caddy forward_auth endpoints.

Routes:
  GET  /login        Self-contained dark login page matching the viewer aesthetic.
  POST /auth/login   Verifies credentials (+ TOTP if configured), sets HttpOnly cookie.
  POST /auth/logout  Revokes session JTI and clears cookie (CSRF / same-origin gated).
  GET  /auth/verify  Caddy forward_auth target (200 + X-Auth-User, 302 to /login, or 401).
  GET  /auth/status  Returns whether the current browser cookie is authenticated.

Active for personal / self-host mode only. When COMPANY_VAULT is enabled, these
endpoints return 404 so company-vault auth semantics remain untouched.
"""
from __future__ import annotations

import asyncio
import html
import json
import logging
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Tuple
from urllib.parse import parse_qs, quote, urlsplit

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from brain.auth_company import company_vault_enabled
from brain.utils.browser_auth import (
    CSRF_COOKIE_NAME,
    AuthStateError,
    BrowserAuthConfig,
    constant_time_equal,
    extract_client_ip,
    is_trusted_proxy_ip,
    issue_session_token,
    load_config,
    login_rate_limiter,
    revocation_store,
    sanitize_next_path,
    totp_replay_guard,
    verify_credentials,
    verify_session_token,
)

logger = logging.getLogger("brain.api.auth")

router = APIRouter(tags=["auth"])

MAX_LOGIN_BODY_BYTES = 16_384

# Bounded worker pool + non-blocking concurrency cap so scrypt password hashing
# never blocks the async loop or builds an unbounded queue under multi-IP load.
_SCRYPT_MAX_CONCURRENT = 4
_SCRYPT_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vault-auth")
_SCRYPT_SLOTS = threading.BoundedSemaphore(_SCRYPT_MAX_CONCURRENT)

# Referrer-Policy MUST be same-origin (not no-referrer): under the Fetch
# Standard, no-referrer causes browsers to send `Origin: null` on native HTML
# form POSTs, which would be rejected by the same-origin guard.
_SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "Pragma": "no-cache",
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
}

_LOGIN_CSP = (
    "default-src 'none'; "
    "style-src 'unsafe-inline'; "
    "script-src 'unsafe-inline'; "
    "img-src data:; "
    "connect-src 'self'; "
    "form-action 'self'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)

_VIEWER_API_PREFIXES = (
    "/viewer-search",
    "/viewer-note",
    "/viewer-patterns",
)


def _reject_in_company_mode() -> None:
    if company_vault_enabled():
        raise HTTPException(status_code=404, detail="not found")


def _apply_security_headers(response: Response, *, include_csp: bool = False) -> Response:
    for key, val in _SECURITY_HEADERS.items():
        response.headers[key] = val
    if include_csp:
        response.headers["Content-Security-Policy"] = _LOGIN_CSP
    return response


def _effective_scheme(request: Request) -> str:
    peer = request.client.host if request.client else None
    if is_trusted_proxy_ip(peer):
        fwd_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
        if fwd_proto in ("http", "https"):
            return fwd_proto
    return "https" if request.url.scheme == "https" else "http"


def _https_required_but_missing(request: Request, config: BrowserAuthConfig) -> bool:
    """Require HTTPS for credential submission unless VAULT_AUTH_SECURE_COOKIE=0."""
    if config.secure_cookie_override is False:
        return False
    return _effective_scheme(request) != "https"


def _is_secure_request(request: Request, config: BrowserAuthConfig) -> bool:
    if config.secure_cookie_override is False:
        return False
    return True


def _effective_host(request: Request) -> str:
    peer = request.client.host if request.client else None
    if is_trusted_proxy_ip(peer):
        fwd_host = (request.headers.get("x-forwarded-host") or "").split(",")[0].strip().lower()
        if fwd_host:
            return fwd_host
    return (request.headers.get("host") or "").strip().lower()


def _normalize_origin_tuple(scheme: str, host_header: str) -> Optional[Tuple[str, str, int]]:
    if scheme not in ("http", "https") or not host_header:
        return None
    parsed = urlsplit(f"{scheme}://{host_header}")
    if not parsed.hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    return (scheme, parsed.hostname.lower(), port)


def _origin_matches_host(request: Request) -> Optional[bool]:
    """Compare Origin (scheme, hostname, effective port) against request target.

    Returns None if no Origin header is present, False for null/invalid/mismatch,
    and True only on an exact (scheme, hostname, port) match.
    """
    origin = (request.headers.get("origin") or "").strip()
    if not origin:
        return None
    parsed = urlsplit(origin)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        return False
    try:
        origin_port = parsed.port
    except ValueError:
        return False
    if origin_port is None:
        origin_port = 443 if parsed.scheme == "https" else 80
    origin_tuple = (parsed.scheme.lower(), parsed.hostname.lower(), origin_port)

    expected_tuple = _normalize_origin_tuple(_effective_scheme(request), _effective_host(request))
    if expected_tuple is None:
        return False
    return origin_tuple == expected_tuple


def _wants_json(request: Request) -> bool:
    content_type = (request.headers.get("content-type") or "").lower()
    if "application/json" in content_type:
        return True
    accept = (request.headers.get("accept") or "").lower()
    return "application/json" in accept and "text/html" not in accept


def _render_login_html(
    *,
    csrf_token: str,
    next_path: str,
    totp_enabled: bool,
    configured: bool,
    error_message: str = "",
    info_message: str = "",
) -> str:
    esc_csrf = html.escape(csrf_token, quote=True)
    esc_next = html.escape(next_path, quote=True)
    esc_error = html.escape(error_message)
    esc_info = html.escape(info_message)

    banner = ""
    if not configured:
        banner = (
            '<div class="msg err" role="alert">'
            "Browser login is not configured on this server. Set "
            "<code>VAULT_AUTH_USERNAME</code>, <code>VAULT_AUTH_PASSWORD_HASH</code>, "
            "and <code>VAULT_AUTH_SESSION_SECRET</code>."
            "</div>"
        )
    elif esc_error:
        banner = f'<div class="msg err" role="alert">{esc_error}</div>'
    elif esc_info:
        banner = f'<div class="msg ok" role="status">{esc_info}</div>'

    totp_block = ""
    if totp_enabled:
        totp_block = """
      <label class="field">
        <span>Authenticator code</span>
        <input
          name="totp_code"
          type="text"
          inputmode="numeric"
          pattern="[0-9]{6}"
          maxlength="8"
          autocomplete="one-time-code"
          placeholder="123456"
          required
        >
      </label>"""

    disabled_attr = " disabled" if not configured else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sign in - Neural Vault</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'><rect x='1' y='1' width='14' height='14' rx='2' fill='%23090c12' stroke='%237cc4ff' stroke-opacity='0.5'/><circle cx='8' cy='8' r='3' fill='%237cc4ff'/></svg>">
<style>
*,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
html,body{{height:100%;overflow:hidden}}
body{{
  background-color:#04060b;
  color:#edf1f7;
  font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',system-ui,Roboto,Helvetica,Arial,sans-serif;
  display:flex;align-items:center;justify-content:center;
  padding:24px;position:relative;
}}
#dither-bg{{
  position:fixed;inset:0;width:100%;height:100%;
  image-rendering:pixelated;z-index:0;pointer-events:none;
}}
.card{{
  position:relative;z-index:2;
  width:100%;max-width:392px;
  background:rgba(11,15,22,0.93);
  border:1px solid rgba(176,198,232,0.22);
  border-radius:2px;
  padding:28px 26px 24px;
}}
.brand{{
  display:flex;align-items:center;justify-content:space-between;
  margin-bottom:10px;padding-bottom:12px;
  border-bottom:1px solid rgba(176,198,232,0.14);
}}
.brand::after{{
  content:'+';font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  font-size:12px;color:rgba(124,196,255,0.65);
}}
h1{{
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  font-size:13px;font-weight:700;letter-spacing:3.2px;
  color:#edf1f7;text-transform:uppercase;
}}
.sub{{
  font-size:12.5px;color:rgba(237,241,247,0.68);
  margin-bottom:18px;line-height:1.45;
}}
.msg{{
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  font-size:11.5px;line-height:1.45;
  padding:10px 12px;border-radius:2px;margin-bottom:16px;
}}
.msg.err{{
  background:rgba(240,124,146,0.10);
  border:1px solid rgba(240,124,146,0.42);
  color:#f07c92;
}}
.msg.ok{{
  background:rgba(123,216,158,0.10);
  border:1px solid rgba(123,216,158,0.40);
  color:#7bd89e;
}}
.msg code{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px}}
form{{display:flex;flex-direction:column;gap:14px}}
.field{{display:flex;flex-direction:column;gap:6px}}
.field span{{
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  font-size:10.5px;letter-spacing:0.9px;text-transform:uppercase;
  color:rgba(176,198,232,0.72);
}}
input{{
  width:100%;
  background:rgba(176,198,232,0.04);
  border:1px solid rgba(176,198,232,0.18);
  border-radius:2px;
  color:#edf1f7;
  padding:10px 12px;
  font-size:14px;
  outline:none;
  transition:border-color 0.15s,background 0.15s;
}}
input:focus{{
  border-color:#7cc4ff;
  background:rgba(124,196,255,0.08);
}}
input::placeholder{{color:rgba(176,198,232,0.34)}}
button{{
  margin-top:6px;
  background:#7cc4ff;
  color:#090c12;
  border:1px solid #7cc4ff;border-radius:2px;
  padding:10px 14px;
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  font-size:12px;font-weight:700;letter-spacing:1.2px;text-transform:uppercase;
  cursor:pointer;
  transition:background 0.15s,transform 0.08s;
}}
button:hover:not(:disabled){{background:#9ad2ff}}
button:active:not(:disabled){{transform:translateY(1px)}}
button:disabled{{opacity:0.4;cursor:not-allowed}}
.foot{{
  margin-top:18px;padding-top:12px;
  border-top:1px solid rgba(176,198,232,0.12);
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  font-size:10.5px;color:rgba(176,198,232,0.48);
  text-align:center;
}}
</style>
</head>
<body>
  <canvas id="dither-bg" aria-hidden="true"></canvas>
  <main class="card">
    <div class="brand">
      <h1>Neural Vault</h1>
    </div>
    <p class="sub">Authorized owner access only.</p>
    {banner}
    <form method="POST" action="/auth/login" novalidate>
      <input type="hidden" name="csrf_token" value="{esc_csrf}">
      <input type="hidden" name="next" value="{esc_next}">
      <label class="field">
        <span>Username</span>
        <input
          name="username"
          type="text"
          autocomplete="username"
          autocapitalize="none"
          spellcheck="false"
          required
          autofocus
        >
      </label>
      <label class="field">
        <span>Password</span>
        <input
          name="password"
          type="password"
          autocomplete="current-password"
          required
        >
      </label>{totp_block}
      <button type="submit"{disabled_attr}>Sign in</button>
    </form>
    <p class="foot">Session cookie is HttpOnly and expires automatically.</p>
  </main>
  <script>
  (function(){{
    var cv = document.getElementById('dither-bg');
    if (!cv || !cv.getContext) return;
    var ctx = cv.getContext('2d');
    var B = [0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5];
    var P = [[4,6,11],[10,16,28],[20,34,54],[42,74,110],[124,196,255]];
    var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    var t0 = performance.now();
    function draw(now){{
      var cell = 3;
      var gw = Math.max(1, Math.ceil(window.innerWidth / cell));
      var gh = Math.max(1, Math.ceil(window.innerHeight / cell));
      if (cv.width !== gw || cv.height !== gh) {{ cv.width = gw; cv.height = gh; }}
      var img = ctx.createImageData(gw, gh), d = img.data;
      var drift = reduce ? 0 : (now - t0) * 0.00022;
      var aspect = gw / Math.max(1, gh);
      for (var y = 0; y < gh; y++){{
        var ny = y / gh;
        for (var x = 0; x < gw; x++){{
          var nx = x / gw;
          var dx = (nx - 0.5) * aspect;
          var dy = (ny - 0.5);
          var r = Math.hypot(dx, dy);
          var ang = Math.atan2(dy, dx);
          var wisp = 0.5 + 0.5 * Math.sin(dx * 5.2 + Math.cos(dy * 4.6 + drift)) * Math.cos(dy * 6.1 - dx * 2.8 - drift * 0.7);
          var halo = Math.exp(-r * r * 2.8) * (0.45 + 0.48 * wisp);
          var ring = Math.exp(-Math.pow((r - 0.35 - 0.03 * Math.sin(ang * 3 + drift)), 2) * 42) * (0.28 + 0.34 * wisp);
          var f = Math.max(0, Math.min(1, halo * 0.78 + ring));
          var b = B[(x & 3) + ((y & 3) << 2)] / 16;
          // Blend smooth sculpted nebula luminance with gentle Bayer dither stepping
          var q = Math.min(4, Math.floor(f * 3.8 + b * 0.72));
          var c0 = P[Math.min(4, Math.floor(f * 4))];
          var c1 = P[q];
          var o = (y * gw + x) * 4;
          d[o]   = Math.round(c0[0] * 0.45 + c1[0] * 0.55);
          d[o+1] = Math.round(c0[1] * 0.45 + c1[1] * 0.55);
          d[o+2] = Math.round(c0[2] * 0.45 + c1[2] * 0.55);
          d[o+3] = 255;
        }}
      }}
      ctx.putImageData(img, 0, 0);
      // Sparse observatory constellation nodes & fine synaptic rays
      var pts = [];
      for (var sx = 16; sx < gw - 16; sx += 34){{
        for (var sy = 14; sy < gh - 14; sy += 28){{
          var h = Math.sin(sx * 127.1 + sy * 311.7) * 43758.5453;
          h = h - Math.floor(h);
          if (h > 0.87){{
            var px = sx + Math.floor((h * 19) % 11) - 5;
            var py = sy + Math.floor((h * 37) % 11) - 5;
            pts.push([px, py, h]);
          }}
        }}
      }}
      ctx.strokeStyle = 'rgba(124,196,255,0.14)';
      ctx.lineWidth = 1;
      for (var i = 0; i < pts.length; i++){{
        for (var j = i + 1; j < pts.length; j++){{
          var d2 = Math.hypot(pts[i][0]-pts[j][0], pts[i][1]-pts[j][1]);
          if (d2 < 52){{
            ctx.beginPath(); ctx.moveTo(pts[i][0]+0.5, pts[i][1]+0.5); ctx.lineTo(pts[j][0]+0.5, pts[j][1]+0.5); ctx.stroke();
          }}
        }}
      }}
      for (var k = 0; k < pts.length; k++){{
        ctx.fillStyle = pts[k][2] > 0.94 ? '#78d9c8' : '#7cc4ff';
        ctx.fillRect(pts[k][0], pts[k][1], 1, 1);
      }}
      if (!reduce) requestAnimationFrame(draw);
    }}
    requestAnimationFrame(draw);
  }})();
  </script>
</body>
</html>"""


@router.get("/login")
async def login_page(request: Request, next: Optional[str] = None, logged_out: Optional[str] = None):
    _reject_in_company_mode()
    config = load_config()
    safe_next = sanitize_next_path(next)

    # Already signed in: send straight to the requested viewer page.
    existing_cookie = request.cookies.get(config.cookie_name)
    if verify_session_token(existing_cookie, config, revocation_store) is not None:
        resp = RedirectResponse(url=safe_next, status_code=302)
        return _apply_security_headers(resp)

    csrf_cookie = (request.cookies.get(CSRF_COOKIE_NAME) or "").strip()
    csrf_token = csrf_cookie if len(csrf_cookie) >= 32 else secrets.token_urlsafe(32)
    info = "You have been signed out." if logged_out == "1" else ""
    body = _render_login_html(
        csrf_token=csrf_token,
        next_path=safe_next,
        totp_enabled=config.totp_enabled,
        configured=config.configured,
        info_message=info,
    )
    resp = HTMLResponse(content=body, status_code=200)
    resp.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=csrf_token,
        httponly=True,
        secure=_is_secure_request(request, config),
        samesite="lax",
        path="/",
        max_age=3600,
    )
    return _apply_security_headers(resp, include_csp=True)


async def _read_bounded_body(request: Request, limit: int = MAX_LOGIN_BODY_BYTES) -> bytes:
    content_length = (request.headers.get("content-length") or "").strip()
    if content_length:
        try:
            if int(content_length) > limit:
                raise HTTPException(status_code=413, detail="request body too large")
        except ValueError:
            raise HTTPException(status_code=400, detail="invalid content-length")
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail="request body too large")
        chunks.append(chunk)
    return b"".join(chunks)


async def _parse_login_payload(request: Request) -> dict:
    raw_body = await _read_bounded_body(request)
    content_type = (request.headers.get("content-type") or "").lower()
    if "application/json" in content_type:
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except Exception:
            raise HTTPException(status_code=400, detail="invalid JSON payload")
        if not isinstance(data, dict):
            raise HTTPException(status_code=400, detail="JSON object required")
        return data
    # Stdlib form parser avoids requiring python-multipart in the brain image.
    try:
        parsed = parse_qs(raw_body.decode("utf-8"), keep_blank_values=True, max_num_fields=32)
        return {k: vals[0] for k, vals in parsed.items() if vals}
    except Exception:
        raise HTTPException(status_code=400, detail="invalid form payload")


def _str_field(payload: dict, key: str) -> str:
    val = payload.get(key)
    if val is None:
        return ""
    if not isinstance(val, str):
        raise HTTPException(status_code=400, detail=f"invalid field type: {key}")
    return val


@router.post("/auth/login")
async def login_submit(request: Request):
    _reject_in_company_mode()
    config = load_config()
    wants_json = _wants_json(request)

    if not config.configured:
        if wants_json:
            return _apply_security_headers(
                JSONResponse({"detail": "authentication is not configured"}, status_code=503)
            )
        csrf_token = (request.cookies.get(CSRF_COOKIE_NAME) or "").strip() or secrets.token_urlsafe(32)
        resp = HTMLResponse(
            _render_login_html(
                csrf_token=csrf_token,
                next_path="/viewer/",
                totp_enabled=config.totp_enabled,
                configured=False,
            ),
            status_code=503,
        )
        return _apply_security_headers(resp, include_csp=True)

    # Refuse plaintext HTTP credential submission unless explicitly opted out for local dev.
    if _https_required_but_missing(request, config):
        if wants_json:
            return _apply_security_headers(
                JSONResponse({"detail": "HTTPS is required for browser login"}, status_code=403)
            )
        csrf_token = (request.cookies.get(CSRF_COOKIE_NAME) or "").strip() or secrets.token_urlsafe(32)
        resp = HTMLResponse(
            _render_login_html(
                csrf_token=csrf_token,
                next_path="/viewer/",
                totp_enabled=config.totp_enabled,
                configured=True,
                error_message="HTTPS is required to sign in.",
            ),
            status_code=403,
        )
        return _apply_security_headers(resp, include_csp=True)

    # Same-origin check when Origin header is present (scheme + host + port).
    origin_ok = _origin_matches_host(request)
    if origin_ok is False:
        return _apply_security_headers(
            JSONResponse({"detail": "invalid origin"}, status_code=403)
        )

    payload = await _parse_login_payload(request)
    safe_next = sanitize_next_path(_str_field(payload, "next"))

    # Double-submit CSRF check.
    csrf_cookie = (request.cookies.get(CSRF_COOKIE_NAME) or "").strip()
    csrf_body = _str_field(payload, "csrf_token").strip()
    csrf_submitted = csrf_body or (request.headers.get("x-csrf-token") or "").strip()
    if not csrf_cookie or not csrf_submitted or not constant_time_equal(csrf_cookie, csrf_submitted):
        if wants_json:
            return _apply_security_headers(
                JSONResponse({"detail": "invalid or missing CSRF token"}, status_code=403)
            )
        new_csrf = secrets.token_urlsafe(32)
        resp = HTMLResponse(
            _render_login_html(
                csrf_token=new_csrf,
                next_path=safe_next,
                totp_enabled=config.totp_enabled,
                configured=True,
                error_message="Your login form expired. Please try again.",
            ),
            status_code=403,
        )
        resp.set_cookie(
            key=CSRF_COOKIE_NAME,
            value=new_csrf,
            httponly=True,
            secure=_is_secure_request(request, config),
            samesite="lax",
            path="/",
            max_age=3600,
        )
        return _apply_security_headers(resp, include_csp=True)

    # Bound concurrent scrypt verifications without queueing unboundedly.
    if not _SCRYPT_SLOTS.acquire(blocking=False):
        if wants_json:
            return _apply_security_headers(
                JSONResponse(
                    {"detail": "authentication service busy; try again shortly"},
                    status_code=503,
                    headers={"Retry-After": "2"},
                )
            )
        resp = HTMLResponse(
            _render_login_html(
                csrf_token=csrf_cookie,
                next_path=safe_next,
                totp_enabled=config.totp_enabled,
                configured=True,
                error_message="Sign-in is temporarily busy. Wait a moment and try again.",
            ),
            status_code=503,
            headers={"Retry-After": "2"},
        )
        return _apply_security_headers(resp, include_csp=True)

    try:
        # Atomically reserve per-IP rate-limit capacity before dispatching scrypt.
        client_ip = extract_client_ip(
            request.client.host if request.client else None,
            request.headers.get("x-forwarded-for"),
        )
        allowed, retry_after = login_rate_limiter.try_reserve(client_ip)
        if not allowed:
            if wants_json:
                resp = JSONResponse(
                    {"detail": "too many failed attempts", "retry_after": retry_after},
                    status_code=429,
                    headers={"Retry-After": str(retry_after)},
                )
                return _apply_security_headers(resp)
            resp = HTMLResponse(
                _render_login_html(
                    csrf_token=csrf_cookie,
                    next_path=safe_next,
                    totp_enabled=config.totp_enabled,
                    configured=True,
                    error_message=f"Too many failed sign-in attempts. Wait {retry_after} seconds and try again.",
                ),
                status_code=429,
                headers={"Retry-After": str(retry_after)},
            )
            return _apply_security_headers(resp, include_csp=True)

        username = _str_field(payload, "username")
        password = _str_field(payload, "password")
        totp_code_in = _str_field(payload, "totp_code")

        loop = asyncio.get_running_loop()
        try:
            ok, mfa_verified = await loop.run_in_executor(
                _SCRYPT_EXECUTOR,
                verify_credentials,
                username,
                password,
                totp_code_in,
                config,
                totp_replay_guard,
            )
        except AuthStateError:
            logger.exception("Auth state storage error during login")
            if wants_json:
                return _apply_security_headers(
                    JSONResponse({"detail": "authentication state unavailable"}, status_code=503)
                )
            resp = HTMLResponse(
                _render_login_html(
                    csrf_token=csrf_cookie,
                    next_path=safe_next,
                    totp_enabled=config.totp_enabled,
                    configured=True,
                    error_message="Authentication state is temporarily unavailable. Try again.",
                ),
                status_code=503,
            )
            return _apply_security_headers(resp, include_csp=True)
    finally:
        _SCRYPT_SLOTS.release()

    if not ok:
        if wants_json:
            return _apply_security_headers(
                JSONResponse({"detail": "invalid credentials"}, status_code=401)
            )
        resp = HTMLResponse(
            _render_login_html(
                csrf_token=csrf_cookie,
                next_path=safe_next,
                totp_enabled=config.totp_enabled,
                configured=True,
                error_message="Invalid credentials.",
            ),
            status_code=401,
        )
        return _apply_security_headers(resp, include_csp=True)

    login_rate_limiter.record_success(client_ip)
    session_token, _ = issue_session_token(config, mfa_verified=mfa_verified)
    secure_flag = _is_secure_request(request, config)

    if wants_json:
        resp: Response = JSONResponse(
            {"ok": True, "user": config.username, "mfa": mfa_verified, "next": safe_next},
            status_code=200,
        )
    else:
        resp = RedirectResponse(url=safe_next, status_code=303)

    resp.set_cookie(
        key=config.cookie_name,
        value=session_token,
        httponly=True,
        secure=secure_flag,
        samesite="lax",
        path="/",
        max_age=config.session_ttl,
    )
    # Rotate CSRF token on session establishment (session-fixation hygiene).
    resp.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=secrets.token_urlsafe(32),
        httponly=True,
        secure=secure_flag,
        samesite="lax",
        path="/",
        max_age=3600,
    )
    return _apply_security_headers(resp)


@router.post("/auth/logout")
async def logout(request: Request):
    _reject_in_company_mode()
    config = load_config()

    # Prevent cross-site logout CSRF: require either matching CSRF token or same-origin Origin.
    csrf_cookie = (request.cookies.get(CSRF_COOKIE_NAME) or "").strip()
    csrf_header = (request.headers.get("x-csrf-token") or "").strip()
    csrf_ok = bool(csrf_cookie and csrf_header and constant_time_equal(csrf_cookie, csrf_header))
    origin_ok = _origin_matches_host(request)

    if origin_ok is False:
        return _apply_security_headers(
            JSONResponse({"detail": "invalid origin"}, status_code=403)
        )
    if not csrf_ok and origin_ok is not True:
        return _apply_security_headers(
            JSONResponse({"detail": "same-origin or CSRF token required"}, status_code=403)
        )

    token = request.cookies.get(config.cookie_name)
    # Verify signature/expiry/claims without reading revocation store first, so a
    # temporarily unreadable store never tricks logout into skipping revocation.
    claims = verify_session_token(
        token, config, revocation_store, check_revocation=False
    )
    if claims is not None:
        try:
            revocation_store.revoke(claims.jti, claims.exp)
        except AuthStateError:
            logger.exception("Failed to persist session revocation during logout")
            return _apply_security_headers(
                JSONResponse({"detail": "failed to revoke session"}, status_code=500)
            )

    wants_json = _wants_json(request)
    if wants_json:
        resp: Response = JSONResponse({"ok": True}, status_code=200)
    else:
        resp = RedirectResponse(url="/login?logged_out=1", status_code=303)

    resp.delete_cookie(key=config.cookie_name, path="/")
    return _apply_security_headers(resp)


@router.get("/auth/status")
async def auth_status(request: Request):
    _reject_in_company_mode()
    config = load_config()
    claims = verify_session_token(
        request.cookies.get(config.cookie_name), config, revocation_store
    )
    if claims is None:
        return _apply_security_headers(
            JSONResponse(
                {
                    "authenticated": False,
                    "configured": config.configured,
                    "totp_enabled": config.totp_enabled,
                },
                status_code=200,
            )
        )
    return _apply_security_headers(
        JSONResponse(
            {
                "authenticated": True,
                "user": claims.sub,
                "mfa": claims.mfa,
                "exp": claims.exp,
            },
            status_code=200,
        )
    )


def _is_browser_navigation(request: Request) -> bool:
    fwd_method = (request.headers.get("x-forwarded-method") or "GET").strip().upper()
    if fwd_method not in ("GET", "HEAD"):
        return False
    fwd_uri = (request.headers.get("x-forwarded-uri") or "").strip()
    for prefix in _VIEWER_API_PREFIXES:
        if fwd_uri == prefix or fwd_uri.startswith(prefix + "/"):
            return False
    sec_mode = (request.headers.get("sec-fetch-mode") or "").strip().lower()
    if sec_mode == "navigate":
        return True
    accept = (request.headers.get("accept") or "").lower()
    return "text/html" in accept


@router.get("/auth/verify")
async def auth_verify(request: Request):
    """Caddy forward_auth verification target.

    - Valid session: 200 with X-Auth-User header.
    - Invalid/missing session on browser page navigation: 302 to /login?next=...
    - Invalid/missing session on API/fetch/asset request: 401 JSON.
    """
    _reject_in_company_mode()
    config = load_config()
    claims = verify_session_token(
        request.cookies.get(config.cookie_name), config, revocation_store
    )
    if claims is not None:
        resp = Response(status_code=200)
        resp.headers["X-Auth-User"] = claims.sub
        return _apply_security_headers(resp)

    if _is_browser_navigation(request):
        fwd_uri = request.headers.get("x-forwarded-uri") or "/viewer/"
        safe_next = sanitize_next_path(fwd_uri)
        login_url = f"/login?next={quote(safe_next, safe='')}"
        resp = RedirectResponse(url=login_url, status_code=302)
        return _apply_security_headers(resp)

    return _apply_security_headers(
        JSONResponse({"detail": "authentication required"}, status_code=401)
    )
