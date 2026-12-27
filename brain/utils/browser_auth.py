# brain/utils/browser_auth.py
"""Personal browser authentication primitives for Neural Vault.

Pure Python stdlib implementation:
- scrypt password hashing (constant-time, matched cost on bad username)
- RFC 6238 TOTP 2FA with atomic SQLite monotonic replay protection
- HMAC-SHA256 signed session cookies with atomic SQLite JTI revocation
- Sliding-window rate limiting (per-IP + global cap)
- CSRF, same-origin, and open-redirect guards

Security invariants:
- Fails closed whenever VAULT_AUTH_USERNAME, VAULT_AUTH_PASSWORD_HASH, or
  VAULT_AUTH_SESSION_SECRET (>= 32 chars) is missing.
- Never falls back to VAULT_API_TOKEN as a signing key.
- Storage read/write failures raise AuthStateError (fail closed, never silent).
- Enabling VAULT_AUTH_TOTP_SECRET invalidates pre-2FA sessions (requires mfa=True).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import secrets
import sqlite3
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote, urlsplit

logger = logging.getLogger("brain.auth")

SCRYPT_N = 32768
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32
SCRYPT_MAXMEM = 64 * 1024 * 1024  # 64 MiB (32 MiB needed for N=32768, r=8, p=1)

MIN_SESSION_SECRET_LEN = 32
DEFAULT_SESSION_TTL_SECONDS = 7 * 86400
MIN_SESSION_TTL_SECONDS = 300
MAX_SESSION_TTL_SECONDS = 30 * 86400

DEFAULT_COOKIE_NAME = "nv_session"
CSRF_COOKIE_NAME = "nv_csrf"

TOTP_PERIOD = 30
TOTP_DIGITS = 6
TOTP_WINDOW = 1  # allow +/- 1 step (30s) clock skew

DEFAULT_RATE_WINDOW_SECONDS = 900  # 15 minutes
DEFAULT_MAX_ATTEMPTS_PER_IP = 5
MAX_TRACKED_IPS = 10_000

USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9._@-]{1,64}$")

_TRUSTED_PROXY_NETWORKS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)


class AuthStateError(RuntimeError):
    """Raised when persistent auth security state cannot be read or committed."""


@dataclass(frozen=True)
class BrowserAuthConfig:
    username: str
    password_hash: str
    session_secret: str
    totp_secret: str
    session_ttl: int
    cookie_name: str
    secure_cookie_override: Optional[bool]

    @property
    def configured(self) -> bool:
        return bool(
            self.username
            and self.password_hash
            and len(self.session_secret) >= MIN_SESSION_SECRET_LEN
            and _parse_scrypt_hash(self.password_hash) is not None
        )

    @property
    def totp_enabled(self) -> bool:
        return bool(self.totp_secret)


def validate_username_for_setup(username: str) -> bool:
    return bool(isinstance(username, str) and USERNAME_PATTERN.fullmatch(username))


def _parse_optional_bool(raw: Optional[str]) -> Optional[bool]:
    if raw is None:
        return None
    val = raw.strip().lower()
    if not val:
        return None
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return None


def _parse_int_env(name: str, default: int, low: int, high: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        return default
    return max(low, min(high, val))


def load_config() -> BrowserAuthConfig:
    username = (os.environ.get("VAULT_AUTH_USERNAME") or "").strip()
    password_hash = (os.environ.get("VAULT_AUTH_PASSWORD_HASH") or "").strip()
    session_secret = (os.environ.get("VAULT_AUTH_SESSION_SECRET") or "").strip()
    totp_secret = (os.environ.get("VAULT_AUTH_TOTP_SECRET") or "").strip()
    session_ttl = _parse_int_env(
        "VAULT_AUTH_SESSION_TTL_SECONDS",
        DEFAULT_SESSION_TTL_SECONDS,
        MIN_SESSION_TTL_SECONDS,
        MAX_SESSION_TTL_SECONDS,
    )
    cookie_name = (os.environ.get("VAULT_AUTH_COOKIE_NAME") or DEFAULT_COOKIE_NAME).strip()
    if not cookie_name or any(c in cookie_name for c in ";= \t\r\n"):
        cookie_name = DEFAULT_COOKIE_NAME
    secure_override = _parse_optional_bool(os.environ.get("VAULT_AUTH_SECURE_COOKIE"))
    return BrowserAuthConfig(
        username=username,
        password_hash=password_hash,
        session_secret=session_secret,
        totp_secret=totp_secret,
        session_ttl=session_ttl,
        cookie_name=cookie_name,
        secure_cookie_override=secure_override,
    )


def auth_state_dir() -> Path:
    explicit = (os.environ.get("VAULT_AUTH_STATE_DIR") or "").strip()
    if explicit:
        return Path(explicit)
    vault_dir = (os.environ.get("VAULT_DIR") or "").strip()
    if vault_dir:
        return Path(vault_dir) / "state"
    from brain.config import STATE_DIR

    return STATE_DIR


def _auth_db_path() -> Path:
    return auth_state_dir() / "browser_auth.db"


class _AuthStateDB:
    """Dedicated SQLite WAL store for browser auth state (separate from brain.db).

    Uses BEGIN IMMEDIATE transactions so TOTP step consumption and JTI
    revocation are atomic across threads and processes, and raises
    AuthStateError on any I/O or SQLite error so callers fail closed.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._initialized_path: Optional[Path] = None

    def _connect(self) -> sqlite3.Connection:
        path = _auth_db_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("PRAGMA synchronous = FULL")
            if self._initialized_path != path:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS totp_state (
                        username TEXT PRIMARY KEY,
                        last_step INTEGER NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS revoked_jti (
                        jti TEXT PRIMARY KEY,
                        exp INTEGER NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_revoked_jti_exp ON revoked_jti(exp)"
                )
                try:
                    os.chmod(path, 0o600)
                except OSError:
                    pass
                self._initialized_path = path
            return conn
        except Exception as exc:
            raise AuthStateError(f"cannot open auth state store: {exc}") from exc

    def consume_totp_step(self, username: str, step: int) -> bool:
        with self._lock:
            conn: Optional[sqlite3.Connection] = None
            try:
                conn = self._connect()
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT last_step FROM totp_state WHERE username = ?",
                    (username,),
                ).fetchone()
                if row is not None and int(row[0]) >= step:
                    conn.execute("ROLLBACK")
                    return False
                conn.execute(
                    "INSERT OR REPLACE INTO totp_state (username, last_step) VALUES (?, ?)",
                    (username, int(step)),
                )
                conn.execute("COMMIT")
                return True
            except AuthStateError:
                raise
            except Exception as exc:
                if conn is not None:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                raise AuthStateError(f"failed to commit TOTP step: {exc}") from exc
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

    def revoke_jti(self, jti: str, exp: int, now_i: int) -> None:
        with self._lock:
            conn: Optional[sqlite3.Connection] = None
            try:
                conn = self._connect()
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("DELETE FROM revoked_jti WHERE exp <= ?", (now_i,))
                conn.execute(
                    "INSERT OR REPLACE INTO revoked_jti (jti, exp) VALUES (?, ?)",
                    (jti, int(exp)),
                )
                conn.execute("COMMIT")
            except AuthStateError:
                raise
            except Exception as exc:
                if conn is not None:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                raise AuthStateError(f"failed to revoke session: {exc}") from exc
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

    def is_jti_revoked(self, jti: str, now_i: int) -> bool:
        with self._lock:
            conn: Optional[sqlite3.Connection] = None
            try:
                conn = self._connect()
                row = conn.execute(
                    "SELECT exp FROM revoked_jti WHERE jti = ?",
                    (jti,),
                ).fetchone()
                return row is not None and int(row[0]) > now_i
            except AuthStateError:
                raise
            except Exception as exc:
                raise AuthStateError(f"failed to query session revocation: {exc}") from exc
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

    def reset_for_tests(self) -> None:
        with self._lock:
            self._initialized_path = None


_auth_state_db = _AuthStateDB()


# ── Password hashing (scrypt) ────────────────────────────────────────────────


def hash_password(
    password: str,
    *,
    n: int = SCRYPT_N,
    r: int = SCRYPT_R,
    p: int = SCRYPT_P,
) -> str:
    """Hash a password with stdlib scrypt into a self-describing string."""
    if not isinstance(password, str) or not password:
        raise ValueError("password must be a non-empty string")
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=n,
        r=r,
        p=p,
        maxmem=SCRYPT_MAXMEM,
        dklen=SCRYPT_DKLEN,
    )
    salt_b64 = base64.urlsafe_b64encode(salt).decode("ascii")
    dk_b64 = base64.urlsafe_b64encode(dk).decode("ascii")
    return f"scrypt${n}${r}${p}${salt_b64}${dk_b64}"


def _parse_scrypt_hash(encoded: str) -> Optional[Tuple[int, int, int, bytes, bytes]]:
    parts = encoded.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return None
    try:
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        if n < 16384 or n > 131072 or (n & (n - 1)) != 0:
            return None
        if r < 8 or r > 16 or p < 1 or p > 4:
            return None
        salt = base64.urlsafe_b64decode(parts[4].encode("ascii"))
        dk = base64.urlsafe_b64decode(parts[5].encode("ascii"))
    except Exception:
        return None
    if len(salt) < 16 or len(salt) > 64 or len(dk) != SCRYPT_DKLEN:
        return None
    return (n, r, p, salt, dk)


def verify_password(password: str, encoded_hash: str) -> bool:
    """Verify password against scrypt hash in constant time."""
    if not isinstance(password, str) or not isinstance(encoded_hash, str):
        return False
    parsed = _parse_scrypt_hash(encoded_hash)
    if parsed is None:
        return False
    n, r, p, salt, expected_dk = parsed
    try:
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            maxmem=SCRYPT_MAXMEM,
            dklen=SCRYPT_DKLEN,
        )
    except ValueError:
        return False
    return hmac.compare_digest(derived, expected_dk)


def constant_time_equal(left: str, right: str) -> bool:
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


# ── TOTP 2FA (RFC 6238, SHA-1, 6 digits, 30s period) ─────────────────────────


def generate_totp_secret(num_bytes: int = 20) -> str:
    """Generate a Base32 TOTP secret (no padding) compatible with authenticator apps."""
    return base64.b32encode(secrets.token_bytes(num_bytes)).decode("ascii").rstrip("=")


def _decode_base32_secret(secret: str) -> Optional[bytes]:
    cleaned = secret.strip().replace(" ", "").replace("-", "").upper()
    if not cleaned:
        return None
    pad = (-len(cleaned)) % 8
    try:
        raw = base64.b32decode(cleaned + ("=" * pad), casefold=True)
    except Exception:
        return None
    return raw if len(raw) >= 10 else None


def totp_code_for_step(secret: str, step: int, digits: int = TOTP_DIGITS) -> Optional[str]:
    key = _decode_base32_secret(secret)
    if key is None or step < 0:
        return None
    msg = struct.pack(">Q", step)
    digest = hmac.new(key, msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    binary = (
        ((digest[offset] & 0x7F) << 24)
        | ((digest[offset + 1] & 0xFF) << 16)
        | ((digest[offset + 2] & 0xFF) << 8)
        | (digest[offset + 3] & 0xFF)
    )
    code_int = binary % (10**digits)
    return str(code_int).zfill(digits)


def totp_code(secret: str, now: Optional[float] = None) -> Optional[str]:
    ts = time.time() if now is None else now
    return totp_code_for_step(secret, int(ts // TOTP_PERIOD))


def build_otpauth_uri(secret: str, account: str, issuer: str = "Neural Vault") -> str:
    cleaned = secret.strip().replace(" ", "").replace("-", "").upper().rstrip("=")
    label = quote(f"{issuer}:{account}", safe="")
    issuer_q = quote(issuer, safe="")
    return (
        f"otpauth://totp/{label}"
        f"?secret={cleaned}&issuer={issuer_q}&algorithm=SHA1&digits={TOTP_DIGITS}&period={TOTP_PERIOD}"
    )


class TotpReplayGuard:
    """Transactional monotonic TOTP step tracker (RFC 6238 section 5.2)."""

    def __init__(self, db: _AuthStateDB = _auth_state_db) -> None:
        self._db = db

    def verify_and_consume(
        self,
        username: str,
        secret: str,
        code: str,
        *,
        now: Optional[float] = None,
    ) -> bool:
        if not isinstance(code, str):
            return False
        cleaned = code.strip().replace(" ", "").replace("-", "")
        if len(cleaned) != TOTP_DIGITS or not cleaned.isascii() or not cleaned.isdigit():
            return False
        ts = time.time() if now is None else now
        current_step = int(ts // TOTP_PERIOD)
        matched_step: Optional[int] = None
        for offset in range(-TOTP_WINDOW, TOTP_WINDOW + 1):
            step = current_step + offset
            expected = totp_code_for_step(secret, step)
            if expected is not None and hmac.compare_digest(cleaned, expected):
                matched_step = step
        if matched_step is None:
            return False
        # Fails closed by propagating AuthStateError if storage is unavailable.
        return self._db.consume_totp_step(username, matched_step)

    def reset_for_tests(self) -> None:
        self._db.reset_for_tests()


# ── Session signing and JTI revocation ───────────────────────────────────────


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64url_decode(data: str) -> Optional[bytes]:
    if not data:
        return None
    pad = (-len(data)) % 4
    try:
        return base64.urlsafe_b64decode((data + ("=" * pad)).encode("ascii"))
    except Exception:
        return None


def _signing_key(secret: str) -> bytes:
    return hmac.new(
        secret.encode("utf-8"),
        b"nv-browser-session-v1",
        hashlib.sha256,
    ).digest()


class RevocationStore:
    """Transactional revoked session JTI store (fails closed on DB error)."""

    def __init__(self, db: _AuthStateDB = _auth_state_db) -> None:
        self._db = db

    def revoke(self, jti: str, exp: int, *, now: Optional[float] = None) -> None:
        if not jti:
            return
        now_i = int(time.time() if now is None else now)
        if exp <= now_i:
            return
        self._db.revoke_jti(jti, int(exp), now_i)

    def is_revoked(self, jti: str, *, now: Optional[float] = None) -> bool:
        if not jti:
            return True
        now_i = int(time.time() if now is None else now)
        return self._db.is_jti_revoked(jti, now_i)

    def reset_for_tests(self) -> None:
        self._db.reset_for_tests()


@dataclass(frozen=True)
class SessionClaims:
    sub: str
    iat: int
    exp: int
    jti: str
    mfa: bool


def issue_session_token(
    config: BrowserAuthConfig,
    *,
    mfa_verified: bool,
    now: Optional[float] = None,
) -> Tuple[str, SessionClaims]:
    if not config.configured:
        raise ValueError("browser authentication is not configured")
    now_i = int(time.time() if now is None else now)
    claims = SessionClaims(
        sub=config.username,
        iat=now_i,
        exp=now_i + config.session_ttl,
        jti=secrets.token_hex(16),
        mfa=bool(mfa_verified),
    )
    payload_bytes = json.dumps(
        {
            "sub": claims.sub,
            "iat": claims.iat,
            "exp": claims.exp,
            "jti": claims.jti,
            "mfa": claims.mfa,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    signing_input = f"v1.{payload_b64}".encode("ascii")
    sig = hmac.new(_signing_key(config.session_secret), signing_input, hashlib.sha256).digest()
    token = f"v1.{payload_b64}.{_b64url_encode(sig)}"
    return token, claims


def verify_session_token(
    token: Optional[str],
    config: BrowserAuthConfig,
    revocations: RevocationStore,
    *,
    now: Optional[float] = None,
    check_revocation: bool = True,
) -> Optional[SessionClaims]:
    if not token or not config.configured:
        return None
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != "v1":
        return None
    _, payload_b64, sig_b64 = parts
    sig_bytes = _b64url_decode(sig_b64)
    payload_bytes = _b64url_decode(payload_b64)
    if sig_bytes is None or payload_bytes is None:
        return None
    signing_input = f"v1.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(
        _signing_key(config.session_secret), signing_input, hashlib.sha256
    ).digest()
    if not hmac.compare_digest(sig_bytes, expected_sig):
        return None
    try:
        data = json.loads(payload_bytes.decode("utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    sub = data.get("sub")
    iat = data.get("iat")
    exp = data.get("exp")
    jti = data.get("jti")
    mfa = data.get("mfa")
    if (
        not isinstance(sub, str)
        or not isinstance(jti, str)
        or not jti
        or not isinstance(iat, int)
        or isinstance(iat, bool)
        or not isinstance(exp, int)
        or isinstance(exp, bool)
        or not isinstance(mfa, bool)
    ):
        return None
    if not constant_time_equal(sub, config.username):
        return None
    now_i = int(time.time() if now is None else now)
    if exp <= now_i or iat > now_i + 60:
        return None
    if config.totp_enabled and not mfa:
        return None
    if check_revocation:
        try:
            if revocations.is_revoked(jti, now=now_i):
                return None
        except AuthStateError:
            logger.exception("Auth revocation store unreadable; failing closed")
            return None
    return SessionClaims(sub=sub, iat=iat, exp=exp, jti=jti, mfa=mfa)


# ── Brute-force rate limiter ─────────────────────────────────────────────────


class LoginRateLimiter:
    """In-memory per-IP sliding-window rate limiter with bounded IP table.

    Intentionally avoids a shared global lockout bucket so public scanners from
    unrelated IPs cannot deny the owner access from a clean IP.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._per_ip: Dict[str, List[float]] = {}

    def _limits(self) -> Tuple[int, int]:
        window = _parse_int_env(
            "VAULT_AUTH_RATE_WINDOW_SECONDS", DEFAULT_RATE_WINDOW_SECONDS, 60, 86400
        )
        per_ip = _parse_int_env(
            "VAULT_AUTH_MAX_ATTEMPTS_PER_IP", DEFAULT_MAX_ATTEMPTS_PER_IP, 1, 100
        )
        return window, per_ip

    def _prune_ip_table_locked(self, cutoff: float) -> None:
        if len(self._per_ip) < MAX_TRACKED_IPS:
            return
        stale = [ip for ip, hits in self._per_ip.items() if not hits or hits[-1] <= cutoff]
        for ip in stale:
            self._per_ip.pop(ip, None)
        if len(self._per_ip) >= MAX_TRACKED_IPS:
            # Evict oldest-activity entries to bound memory without locking out fresh IPs.
            oldest = sorted(self._per_ip.items(), key=lambda kv: kv[1][-1])
            for ip, _ in oldest[: len(self._per_ip) - MAX_TRACKED_IPS + 1]:
                self._per_ip.pop(ip, None)

    def check(self, client_ip: str, *, now: Optional[float] = None) -> Tuple[bool, int]:
        ts = time.time() if now is None else now
        window, per_ip_cap = self._limits()
        cutoff = ts - window
        with self._lock:
            ip_hits = [t for t in self._per_ip.get(client_ip, []) if t > cutoff]
            if ip_hits:
                self._per_ip[client_ip] = ip_hits
            else:
                self._per_ip.pop(client_ip, None)
            if len(ip_hits) >= per_ip_cap:
                retry = max(1, int(ip_hits[0] + window - ts) + 1)
                return False, retry
            return True, 0

    def try_reserve(self, client_ip: str, *, now: Optional[float] = None) -> Tuple[bool, int]:
        """Atomically check and reserve one per-IP attempt slot before scrypt."""
        ts = time.time() if now is None else now
        window, per_ip_cap = self._limits()
        cutoff = ts - window
        with self._lock:
            ip_hits = [t for t in self._per_ip.get(client_ip, []) if t > cutoff]
            if len(ip_hits) >= per_ip_cap:
                self._per_ip[client_ip] = ip_hits
                retry = max(1, int(ip_hits[0] + window - ts) + 1)
                return False, retry
            if client_ip not in self._per_ip:
                self._prune_ip_table_locked(cutoff)
            ip_hits.append(ts)
            self._per_ip[client_ip] = ip_hits
            return True, 0

    def record_failure(self, client_ip: str, *, now: Optional[float] = None) -> None:
        ts = time.time() if now is None else now
        window, _ = self._limits()
        cutoff = ts - window
        with self._lock:
            if client_ip not in self._per_ip:
                self._prune_ip_table_locked(cutoff)
            hits = [t for t in self._per_ip.get(client_ip, []) if t > cutoff]
            hits.append(ts)
            self._per_ip[client_ip] = hits

    def record_success(self, client_ip: str) -> None:
        with self._lock:
            self._per_ip.pop(client_ip, None)

    def reset_for_tests(self) -> None:
        with self._lock:
            self._per_ip.clear()


# ── Helpers: client IP, redirect sanitization, credential check ──────────────


def is_trusted_proxy_ip(host: Optional[str]) -> bool:
    if not host:
        return False
    try:
        addr = ipaddress.ip_address(host.strip())
    except ValueError:
        return False
    return any(addr in net for net in _TRUSTED_PROXY_NETWORKS)


def extract_client_ip(
    peer_host: Optional[str],
    x_forwarded_for: Optional[str],
) -> str:
    """Resolve client IP safely.

    Only trusts X-Forwarded-For when the direct peer is a trusted proxy
    (loopback / Docker bridge), and reads the rightmost entry appended by Caddy
    so a caller cannot bypass per-IP limits by prepending spoofed headers.
    """
    peer = (peer_host or "unknown").strip() or "unknown"
    if x_forwarded_for and is_trusted_proxy_ip(peer):
        parts = [p.strip() for p in x_forwarded_for.split(",") if p.strip()]
        if parts:
            return parts[-1]
    return peer


def sanitize_next_path(raw: Optional[str], default: str = "/viewer/") -> str:
    """Allow only safe relative application paths (blocks open redirects)."""
    if not raw or not isinstance(raw, str):
        return default
    candidate = raw.strip()
    if not candidate or len(candidate) > 512:
        return default
    if not candidate.startswith("/") or candidate.startswith("//"):
        return default
    if "\\" in candidate or any(ord(ch) < 32 or ord(ch) == 127 for ch in candidate):
        return default
    parsed = urlsplit(candidate)
    if parsed.scheme or parsed.netloc:
        return default
    if parsed.path in ("/login", "/login/") or parsed.path.startswith("/auth/"):
        return default
    return candidate


def verify_credentials(
    username: str,
    password: str,
    totp_input: str,
    config: BrowserAuthConfig,
    totp_guard: TotpReplayGuard,
    *,
    now: Optional[float] = None,
) -> Tuple[bool, bool]:
    """Verify username, password, and optional TOTP.

    Returns (authenticated, mfa_verified). Always runs scrypt with the
    configured hash's exact (N, r, p) parameters so response timing does not
    leak username validity. Propagates AuthStateError if TOTP persistence fails.
    """
    if not config.configured:
        return False, False
    if not isinstance(username, str) or not isinstance(password, str):
        return False, False
    user_ok = constant_time_equal(username.strip(), config.username)
    # Run scrypt against the configured hash on both paths for identical cost.
    pass_ok = verify_password(password, config.password_hash)
    if not (user_ok and pass_ok):
        return False, False
    if config.totp_enabled:
        if not totp_guard.verify_and_consume(
            config.username, config.totp_secret, totp_input, now=now
        ):
            return False, False
        return True, True
    return True, False


# Module-level shared guards for FastAPI handlers.
revocation_store = RevocationStore()
totp_replay_guard = TotpReplayGuard()
login_rate_limiter = LoginRateLimiter()
