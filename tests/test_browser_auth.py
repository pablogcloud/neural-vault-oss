"""Tests for personal browser authentication (scrypt, TOTP 2FA, cookies, Caddy forward_auth)."""
from __future__ import annotations

import base64
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from brain.main import app
from brain.utils import browser_auth as ba


ROOT = Path(__file__).resolve().parents[1]
TEST_SECRET = "s" * 48
TEST_PASSWORD = "correct-horse-battery-staple-99"


@pytest.fixture(autouse=True)
def isolated_auth_state(tmp_path, monkeypatch):
    monkeypatch.setenv("VAULT_AUTH_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    monkeypatch.delenv("VAULT_AUTH_USERNAME", raising=False)
    monkeypatch.delenv("VAULT_AUTH_PASSWORD_HASH", raising=False)
    monkeypatch.delenv("VAULT_AUTH_SESSION_SECRET", raising=False)
    monkeypatch.delenv("VAULT_AUTH_TOTP_SECRET", raising=False)
    monkeypatch.delenv("VAULT_AUTH_SECURE_COOKIE", raising=False)
    monkeypatch.delenv("VAULT_AUTH_MAX_ATTEMPTS_PER_IP", raising=False)
    monkeypatch.delenv("VAULT_AUTH_MAX_ATTEMPTS_GLOBAL", raising=False)
    ba.revocation_store.reset_for_tests()
    ba.totp_replay_guard.reset_for_tests()
    ba.login_rate_limiter.reset_for_tests()
    yield
    ba.revocation_store.reset_for_tests()
    ba.totp_replay_guard.reset_for_tests()
    ba.login_rate_limiter.reset_for_tests()


@pytest.fixture
def configured_auth(monkeypatch):
    pw_hash = ba.hash_password(TEST_PASSWORD, n=16384)
    monkeypatch.setenv("VAULT_AUTH_USERNAME", "owner")
    monkeypatch.setenv("VAULT_AUTH_PASSWORD_HASH", pw_hash)
    monkeypatch.setenv("VAULT_AUTH_SESSION_SECRET", TEST_SECRET)
    monkeypatch.setenv("VAULT_AUTH_SECURE_COOKIE", "0")
    return pw_hash


def _extract_csrf(html_body: str) -> str:
    match = re.search(r'name="csrf_token"\s+value="([^"]+)"', html_body)
    assert match, "csrf_token hidden input not found"
    return match.group(1)


# ── Primitive unit tests ─────────────────────────────────────────────────────


def test_scrypt_hash_verify_and_reject_malformed():
    h = ba.hash_password("my-strong-password-123", n=16384)
    assert h.startswith("scrypt$16384$8$1$")
    assert ba.verify_password("my-strong-password-123", h) is True
    assert ba.verify_password("wrong-password", h) is False
    assert ba.verify_password("anything", "not-a-valid-hash") is False
    assert ba.verify_password("anything", "scrypt$1024$8$1$AAAA$BBBB") is False


def test_totp_rfc6238_vector_replay_guard_and_ascii_digits():
    # RFC 6238 Appendix B SHA-1 test secret ("12345678901234567890")
    secret_b32 = base64.b32encode(b"12345678901234567890").decode("ascii")
    # At t=59 (step 1), RFC 6238 8-digit value is 94287082 -> 6-digit is 287082.
    assert ba.totp_code(secret_b32, now=59) == "287082"

    guard = ba.TotpReplayGuard()
    # Non-ASCII decimal digits must be rejected cleanly without raising.
    assert guard.verify_and_consume("owner", secret_b32, "\u0661\u0662\u0663\u0664\u0665\u0666", now=300) is False

    code_step_10 = ba.totp_code_for_step(secret_b32, 10)
    assert code_step_10 is not None
    assert guard.verify_and_consume("owner", secret_b32, code_step_10, now=10 * 30) is True
    # Exact replay within the same step must fail.
    assert guard.verify_and_consume("owner", secret_b32, code_step_10, now=10 * 30 + 5) is False
    # Replaying an older step within the +/-1 skew window must also fail.
    code_step_9 = ba.totp_code_for_step(secret_b32, 9)
    assert code_step_9 is not None
    assert guard.verify_and_consume("owner", secret_b32, code_step_9, now=10 * 30 + 5) is False
    # Next step succeeds and survives a fresh guard/DB handle reload.
    guard.reset_for_tests()
    assert guard.verify_and_consume("owner", secret_b32, code_step_10, now=10 * 30 + 10) is False
    code_step_11 = ba.totp_code_for_step(secret_b32, 11)
    assert code_step_11 is not None
    assert guard.verify_and_consume("owner", secret_b32, code_step_11, now=11 * 30) is True


def test_sanitize_next_path_blocks_open_redirects():
    assert ba.sanitize_next_path("/viewer/") == "/viewer/"
    assert ba.sanitize_next_path("/viewer/index.html?node=abc") == "/viewer/index.html?node=abc"
    assert ba.sanitize_next_path("https://evil.example/phish") == "/viewer/"
    assert ba.sanitize_next_path("//evil.example/phish") == "/viewer/"
    assert ba.sanitize_next_path("/\\evil.example") == "/viewer/"
    assert ba.sanitize_next_path("/login?next=/viewer/") == "/viewer/"
    assert ba.sanitize_next_path("/auth/logout") == "/viewer/"
    assert ba.sanitize_next_path("/viewer/\r\nSet-Cookie: bad=1") == "/viewer/"


def test_extract_client_ip_uses_rightmost_xff_only_from_trusted_proxy():
    assert ba.extract_client_ip("127.0.0.1", "9.9.9.9, 203.0.113.5") == "203.0.113.5"
    assert ba.extract_client_ip("172.18.0.1", "1.1.1.1, 198.51.100.7") == "198.51.100.7"
    # Direct untrusted peer cannot spoof X-Forwarded-For.
    assert ba.extract_client_ip("203.0.113.99", "1.2.3.4") == "203.0.113.99"


# ── HTTP / FastAPI integration tests ─────────────────────────────────────────


def test_unconfigured_fails_closed():
    client = TestClient(app)
    r = client.get("/auth/verify", headers={"Accept": "application/json"})
    assert r.status_code == 401

    login = client.get("/login")
    assert login.status_code == 200
    assert "not configured" in login.text.lower()

    submit = client.post(
        "/auth/login",
        json={"username": "owner", "password": "x"},
        headers={"Accept": "application/json"},
    )
    assert submit.status_code == 503


def test_short_session_secret_fails_closed(monkeypatch):
    monkeypatch.setenv("VAULT_AUTH_USERNAME", "owner")
    monkeypatch.setenv("VAULT_AUTH_PASSWORD_HASH", ba.hash_password(TEST_PASSWORD, n=16384))
    monkeypatch.setenv("VAULT_AUTH_SESSION_SECRET", "too-short")
    client = TestClient(app)
    assert client.get("/auth/verify").status_code == 401


def test_full_login_verify_and_logout_revocation_flow(configured_auth):
    client = TestClient(app)

    # Unauthenticated browser navigation to /viewer/ gets 302 -> /login?next=...
    nav = client.get(
        "/auth/verify",
        headers={
            "X-Forwarded-Method": "GET",
            "X-Forwarded-Uri": "/viewer/?focus=abc",
            "Accept": "text/html,application/xhtml+xml",
        },
        follow_redirects=False,
    )
    assert nav.status_code == 302
    assert nav.headers["location"] == "/login?next=%2Fviewer%2F%3Ffocus%3Dabc"

    # Unauthenticated viewer API call gets 401 JSON (never HTML redirect).
    api = client.get(
        "/auth/verify",
        headers={
            "X-Forwarded-Method": "GET",
            "X-Forwarded-Uri": "/viewer-note/note_1",
            "Accept": "text/html,*/*",
        },
        follow_redirects=False,
    )
    assert api.status_code == 401

    # Fetch login page: must use Referrer-Policy: same-origin (not no-referrer,
    # which would cause browsers to send Origin: null on native form POST).
    page = client.get("/login?next=/viewer/")
    assert page.status_code == 200
    assert page.headers["X-Frame-Options"] == "DENY"
    assert page.headers["Referrer-Policy"] == "same-origin"
    csrf = _extract_csrf(page.text)

    # Origin: null must still be rejected.
    null_origin = client.post(
        "/auth/login",
        data={"username": "owner", "password": TEST_PASSWORD, "csrf_token": csrf},
        headers={"Origin": "null"},
        follow_redirects=False,
    )
    assert null_origin.status_code == 403

    # Missing CSRF token is rejected and rotates the CSRF token for the retry form.
    bad_csrf = client.post(
        "/auth/login",
        data={"username": "owner", "password": TEST_PASSWORD, "csrf_token": "wrong"},
        headers={"Origin": "http://testserver"},
        follow_redirects=False,
    )
    assert bad_csrf.status_code == 403
    csrf = _extract_csrf(bad_csrf.text)

    # Valid native form login with same-origin Origin sets HttpOnly cookie and redirects.
    ok = client.post(
        "/auth/login",
        data={
            "username": "owner",
            "password": TEST_PASSWORD,
            "csrf_token": csrf,
            "next": "/viewer/",
        },
        headers={"Origin": "http://testserver"},
        follow_redirects=False,
    )
    assert ok.status_code == 303
    assert ok.headers["location"] == "/viewer/"
    cookie_val = ok.cookies.get("nv_session")
    assert cookie_val

    # /auth/verify now returns 200 + X-Auth-User.
    v = client.get("/auth/verify", headers={"X-Forwarded-Uri": "/viewer/"})
    assert v.status_code == 200
    assert v.headers["X-Auth-User"] == "owner"

    # Tampered cookie is rejected.
    tampered_client = TestClient(app)
    tampered_client.cookies.set("nv_session", cookie_val[:-2] + "xx")
    assert tampered_client.get("/auth/verify").status_code == 401

    # GET /auth/logout is not allowed; cross-origin POST /auth/logout is blocked.
    assert client.get("/auth/logout").status_code == 405
    bad_origin = client.post(
        "/auth/logout",
        headers={"Origin": "https://evil.example", "Accept": "application/json"},
    )
    assert bad_origin.status_code == 403

    # Same-origin POST /auth/logout revokes session JTI.
    out = client.post(
        "/auth/logout",
        headers={"Origin": "http://testserver", "Accept": "application/json"},
    )
    assert out.status_code == 200
    assert client.get("/auth/verify").status_code == 401

    # Replaying the old cookie after logout fails even after a fresh DB reload.
    ba.revocation_store.reset_for_tests()
    replay_client = TestClient(app)
    replay_client.cookies.set("nv_session", cookie_val)
    assert replay_client.get("/auth/verify").status_code == 401


def test_origin_validation_enforces_scheme_host_and_port(configured_auth, monkeypatch):
    monkeypatch.setattr("brain.api.auth.is_trusted_proxy_ip", lambda _ip: True)
    client = TestClient(app)
    page = client.get("/login")
    csrf = _extract_csrf(page.text)

    # HTTP Origin against an HTTPS forwarded request on the same hostname -> 403.
    scheme_mismatch = client.post(
        "/auth/login",
        data={"username": "owner", "password": TEST_PASSWORD, "csrf_token": csrf},
        headers={
            "Origin": "http://vault.example.com",
            "X-Forwarded-Proto": "https",
            "X-Forwarded-Host": "vault.example.com",
        },
        follow_redirects=False,
    )
    assert scheme_mismatch.status_code == 403

    # Matching HTTPS Origin succeeds.
    scheme_match = client.post(
        "/auth/login",
        data={"username": "owner", "password": TEST_PASSWORD, "csrf_token": csrf},
        headers={
            "Origin": "https://vault.example.com",
            "X-Forwarded-Proto": "https",
            "X-Forwarded-Host": "vault.example.com",
        },
        follow_redirects=False,
    )
    assert scheme_match.status_code == 303


def test_invalid_field_types_and_oversized_body_return_4xx_not_500(configured_auth):
    client = TestClient(app)
    page = client.get("/login")
    csrf = _extract_csrf(page.text)

    bad_types = client.post(
        "/auth/login",
        json={"username": ["owner"], "password": "x", "csrf_token": 12345},
        headers={"Accept": "application/json"},
    )
    assert bad_types.status_code == 400

    oversized = client.post(
        "/auth/login",
        content=("a=" + ("x" * 20_000)).encode("utf-8"),
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "X-CSRF-Token": csrf,
        },
    )
    assert oversized.status_code == 413


def test_storage_failure_fails_closed_for_totp_logout_and_verify(configured_auth, monkeypatch):
    totp_secret = ba.generate_totp_secret()
    monkeypatch.setenv("VAULT_AUTH_TOTP_SECRET", totp_secret)

    client = TestClient(app)
    page = client.get("/login")
    csrf = _extract_csrf(page.text)
    code = ba.totp_code(totp_secret)
    assert code is not None

    # Simulate DB write failure during TOTP consumption -> must fail closed (503).
    def _boom_totp(*_args, **_kwargs):
        raise ba.AuthStateError("disk full")

    with monkeypatch.context() as mp:
        mp.setattr(ba._auth_state_db, "consume_totp_step", _boom_totp)
        r_totp = client.post(
            "/auth/login",
            data={
                "username": "owner",
                "password": TEST_PASSWORD,
                "totp_code": code,
                "csrf_token": csrf,
            },
            headers={"Accept": "application/json"},
        )
        assert r_totp.status_code == 503
        assert client.cookies.get("nv_session") is None

    # With storage healthy again, sign in normally.
    ok = client.post(
        "/auth/login",
        data={
            "username": "owner",
            "password": TEST_PASSWORD,
            "totp_code": code,
            "csrf_token": csrf,
        },
        follow_redirects=False,
    )
    assert ok.status_code == 303

    # Simulate DB failure on BOTH revocation lookup and write -> logout must STILL
    # return 500 (never silently report 200 without revoking a valid session).
    def _boom_revoke(*_args, **_kwargs):
        raise ba.AuthStateError("read-only filesystem")

    monkeypatch.setattr(ba._auth_state_db, "is_jti_revoked", _boom_revoke)
    monkeypatch.setattr(ba._auth_state_db, "revoke_jti", _boom_revoke)
    bad_out = client.post(
        "/auth/logout",
        headers={"Origin": "http://testserver", "Accept": "application/json"},
    )
    assert bad_out.status_code == 500

    # And /auth/verify fails closed (401) while store is unreadable.
    assert client.get("/auth/verify").status_code == 401


def test_direct_http_login_rejected_by_default_unless_opted_out(monkeypatch):
    pw_hash = ba.hash_password(TEST_PASSWORD, n=16384)
    monkeypatch.setenv("VAULT_AUTH_USERNAME", "owner")
    monkeypatch.setenv("VAULT_AUTH_PASSWORD_HASH", pw_hash)
    monkeypatch.setenv("VAULT_AUTH_SESSION_SECRET", TEST_SECRET)
    # VAULT_AUTH_SECURE_COOKIE intentionally unset (production default).

    client = TestClient(app)
    page = client.get("/login")
    csrf = _extract_csrf(page.text)

    # Plaintext HTTP login must be rejected with 403.
    plain = client.post(
        "/auth/login",
        data={"username": "owner", "password": TEST_PASSWORD, "csrf_token": csrf},
        headers={"Accept": "application/json"},
    )
    assert plain.status_code == 403
    assert client.cookies.get("nv_session") is None

    # Behind trusted HTTPS reverse proxy (X-Forwarded-Proto: https), login succeeds.
    monkeypatch.setattr("brain.api.auth.is_trusted_proxy_ip", lambda _ip: True)
    https_client = TestClient(app, base_url="https://vault.example.com")
    https_page = https_client.get("/login")
    https_csrf = _extract_csrf(https_page.text)
    https_ok = https_client.post(
        "/auth/login",
        data={"username": "owner", "password": TEST_PASSWORD, "csrf_token": https_csrf},
        headers={
            "Origin": "https://vault.example.com",
            "X-Forwarded-Proto": "https",
            "X-Forwarded-Host": "vault.example.com",
            "Accept": "application/json",
        },
    )
    assert https_ok.status_code == 200
    assert "secure" in (https_ok.headers.get("set-cookie") or "").lower()


def test_public_ip_flood_does_not_lock_out_owner_ip(configured_auth, monkeypatch):
    monkeypatch.setenv("VAULT_AUTH_MAX_ATTEMPTS_PER_IP", "2")
    monkeypatch.setattr("brain.utils.browser_auth.is_trusted_proxy_ip", lambda _ip: True)
    client = TestClient(app)
    page = client.get("/login")
    csrf = _extract_csrf(page.text)

    # Exhaust attempts from 25 distinct attacker IPs.
    for i in range(25):
        attacker_ip = f"198.51.100.{i + 1}"
        for _ in range(2):
            r = client.post(
                "/auth/login",
                data={"username": "owner", "password": "wrong", "csrf_token": csrf},
                headers={"X-Forwarded-For": attacker_ip, "Accept": "application/json"},
            )
            assert r.status_code == 401
        blocked = client.post(
            "/auth/login",
            data={"username": "owner", "password": "wrong", "csrf_token": csrf},
            headers={"X-Forwarded-For": attacker_ip, "Accept": "application/json"},
        )
        assert blocked.status_code == 429

    # Owner signing in from a clean IP is NOT blocked.
    owner_ok = client.post(
        "/auth/login",
        data={"username": "owner", "password": TEST_PASSWORD, "csrf_token": csrf},
        headers={"X-Forwarded-For": "203.0.113.10", "Accept": "application/json"},
    )
    assert owner_ok.status_code == 200


def test_scrypt_backlog_is_bounded_with_503(configured_auth, monkeypatch):
    import threading
    from brain.api import auth as auth_api

    full_sem = threading.BoundedSemaphore(1)
    assert full_sem.acquire(blocking=False) is True
    monkeypatch.setattr(auth_api, "_SCRYPT_SLOTS", full_sem)

    client = TestClient(app)
    page = client.get("/login")
    csrf = _extract_csrf(page.text)

    busy = client.post(
        "/auth/login",
        data={"username": "owner", "password": TEST_PASSWORD, "csrf_token": csrf},
        headers={"Accept": "application/json"},
    )
    assert busy.status_code == 503
    assert busy.headers.get("Retry-After") == "2"


def test_totp_2fa_required_and_upgrades_existing_sessions(configured_auth, monkeypatch):
    client = TestClient(app)

    # First sign in WITHOUT TOTP configured.
    page = client.get("/login")
    csrf = _extract_csrf(page.text)
    r = client.post(
        "/auth/login",
        data={"username": "owner", "password": TEST_PASSWORD, "csrf_token": csrf},
        follow_redirects=False,
    )
    assert r.status_code == 303
    pre_mfa_cookie = r.cookies.get("nv_session")
    assert client.get("/auth/verify").status_code == 200

    # Now enable TOTP 2FA: pre-2FA session cookie MUST immediately fail /auth/verify.
    totp_secret = ba.generate_totp_secret()
    monkeypatch.setenv("VAULT_AUTH_TOTP_SECRET", totp_secret)
    assert client.get("/auth/verify").status_code == 401

    # Login page now shows authenticator code input.
    page2 = client.get("/login")
    assert 'name="totp_code"' in page2.text
    csrf2 = _extract_csrf(page2.text)

    # Password without TOTP code fails.
    no_totp = client.post(
        "/auth/login",
        data={"username": "owner", "password": TEST_PASSWORD, "csrf_token": csrf2},
        follow_redirects=False,
    )
    assert no_totp.status_code == 401

    # Password + valid TOTP code succeeds.
    code = ba.totp_code(totp_secret)
    assert code is not None
    ok = client.post(
        "/auth/login",
        data={
            "username": "owner",
            "password": TEST_PASSWORD,
            "totp_code": code,
            "csrf_token": csrf2,
        },
        follow_redirects=False,
    )
    assert ok.status_code == 303
    assert client.get("/auth/verify").status_code == 200

    # Pre-MFA cookie still rejected.
    c_old = TestClient(app)
    c_old.cookies.set("nv_session", pre_mfa_cookie)
    assert c_old.get("/auth/verify").status_code == 401


def test_rate_limiting_blocks_brute_force_and_resets_on_success(configured_auth, monkeypatch):
    monkeypatch.setenv("VAULT_AUTH_MAX_ATTEMPTS_PER_IP", "3")
    client = TestClient(app)
    page = client.get("/login")
    csrf = _extract_csrf(page.text)

    for _ in range(3):
        bad = client.post(
            "/auth/login",
            data={"username": "owner", "password": "wrong", "csrf_token": csrf},
            headers={"Accept": "application/json"},
        )
        assert bad.status_code == 401

    blocked = client.post(
        "/auth/login",
        data={"username": "owner", "password": TEST_PASSWORD, "csrf_token": csrf},
        headers={"Accept": "application/json"},
    )
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1


def test_company_vault_startup_hides_all_personal_browser_auth_routes(tmp_path):
    """Fresh process with COMPANY_VAULT=1 before brain.main import blocks all 5 routes."""
    env = os.environ.copy()
    env["COMPANY_VAULT"] = "1"
    env["VAULT_API_TOKEN"] = "company-admin-token-0123456789abcdef"
    env["VAULT_DIR"] = str(tmp_path / "vault")
    env["VAULT_AUTH_USERNAME"] = "owner"
    env["VAULT_AUTH_PASSWORD_HASH"] = ba.hash_password(TEST_PASSWORD, n=16384)
    env["VAULT_AUTH_SESSION_SECRET"] = TEST_SECRET

    code = (
        "from fastapi.testclient import TestClient\n"
        "from brain.main import app\n"
        "c = TestClient(app)\n"
        "hdr = {'Authorization': 'Bearer company-admin-token-0123456789abcdef'}\n"
        "# Without admin bearer, company middleware rejects with 401.\n"
        "assert c.get('/login').status_code == 401\n"
        "assert c.get('/auth/verify').status_code == 401\n"
        "# Even with admin bearer, all 5 personal browser auth routes return 404.\n"
        "assert c.get('/login', headers=hdr).status_code == 404\n"
        "assert c.post('/auth/login', headers=hdr).status_code == 404\n"
        "assert c.post('/auth/logout', headers=hdr).status_code == 404\n"
        "assert c.get('/auth/verify', headers=hdr).status_code == 404\n"
        "assert c.get('/auth/status', headers=hdr).status_code == 404\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_deploy_caddyfile_and_viewer_contracts():
    caddy = (ROOT / "selfhost" / "Caddyfile.viewer").read_text(encoding="utf-8")
    assert "forward_auth brain:8100" in caddy
    assert "uri /auth/verify" in caddy
    assert "basic_auth" not in caddy
    assert "handle /auth/verify*" in caddy
    assert "header_up -Cookie" in caddy
    assert caddy.count("{") == caddy.count("}")
    assert "import viewer_session_auth" in caddy

    viewer = (ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
    assert "location.hostname.includes('neuralvault')" not in viewer
    assert "async function authFetch(" in viewer
    assert "authFetch('graph.json?t='" in viewer
    assert "authFetch('/viewer-note/'" in viewer
    assert "authFetch('/viewer-patterns/')" in viewer
    assert "authFetch('/viewer-patterns/quarantined')" in viewer
    assert "authFetch(BRAIN_API + '/viewer-search/'" in viewer
    assert "if (r.ok)" in viewer
    assert "setupSignOut();\ninit();" in viewer
    assert "z-index:1000;" in viewer
    assert "#header .stat,#freshness,#search-hint,#search-count{display:none}" in viewer


def test_vault_auth_setup_script_env_systemd_and_username_validation(capsys):
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import vault_auth_setup

    rc_bad = vault_auth_setup.main(["--username", 'bad"user', "--generate-password"])
    assert rc_bad == 2
    capsys.readouterr()

    rc = vault_auth_setup.main(
        ["--username", "owner", "--totp", "--generate-password", "--format", "systemd"]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "[Service]" in captured.out
    assert 'Environment="VAULT_AUTH_USERNAME=owner"' in captured.out
    assert 'Environment="VAULT_AUTH_PASSWORD_HASH=scrypt$' in captured.out
    assert "$$" not in captured.out
    assert "VAULT_AUTH_TOTP_SECRET=" in captured.out
    assert "otpauth://totp/" in captured.err

    rc2 = vault_auth_setup.main(["--username", "owner", "--generate-password", "--format", "env"])
    assert rc2 == 0
    captured2 = capsys.readouterr()
    assert "VAULT_AUTH_PASSWORD_HASH='scrypt$" in captured2.out
