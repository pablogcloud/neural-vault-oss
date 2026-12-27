"""Scan note bodies for secret-shaped text.

The company image copies ``brain/`` and does not copy ``scripts/``. Redaction
imports this module. The CLI in ``scripts/company_vault_secret_scan.py`` is a
wrapper around ``main``.

Open the SQLite file read-only (``file:<path>?mode=ro``). Write one JSON
object per hit to stdout:

    {"note_id", "rule", "start", "end", "value_sha256"}

``start`` and ``end`` are Unicode code points in ``notes.body``. The secret
value is never written. A decode failure prints ``scan failed`` and exits 1.
The original exception is not formatted.

Entropy thresholds
------------------
HEX_MIN_LENGTH = 32 and HEX_MIN_ENTROPY = 3.0.
Hex text cannot exceed 4.0 bits per character. A random 32-character hex key
sits near 3.5 to 4.0. The floor 3.0 rejects a repeated digit and a
two-character pattern.

BASE64_MIN_LENGTH = 40 and BASE64_MIN_ENTROPY = 4.5.
Base64 text cannot exceed 6.0 bits per character. Hex text cannot exceed
4.0, so 4.5 keeps a hex key on the hex rule. A random base64 key of this
length sits near 5.5 to 6.0. Entropy inside an ``http`` or ``https`` URL is
skipped, except a credential query parameter or a URL user-info password.
A path id such as a Drive file id stays exempt. A structured key still
matches inside a URL.

Rules ported from ``company_learning/app.py`` ``sanitize()``: Bearer tokens,
``sk-`` and ``cvk_`` keys, ``password`` / ``secret`` / ``token`` / ``api key``
assignments, JWT-shaped text, and 16 to 18 digit account numbers. An
assignment whose value is a status word (``pendiente``, ``pending``, ``none``)
is not a hit. Email addresses are not hits. Ordinary email is not a secret,
and office notes contain email.

A high-entropy hex or base64 digest stays a hit when a checksum label
sits in front of it. Dropping those hits hid real credentials. Entropy
alone is not proof of a live credential, so a labeled checksum stays on
the report for review. A credential query value is never URL-exempt,
including a percent-encoded parameter name such as ``access%5Ftoken``
and an HTML ``&amp;`` separator.

``brain/utils/jev.py`` ``redact_jev_secrets`` removes the exact
``JEV_API_KEY`` value. When that variable is set and the value has at least
12 characters, those exact spans are hits with rule ``jev_configured_key``.
The value is not printed.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote

HEX_MIN_LENGTH = 32
HEX_MIN_ENTROPY = 3.0
BASE64_MIN_LENGTH = 40
BASE64_MIN_ENTROPY = 4.5
_JEV_MIN_LENGTH = 12

_URL = re.compile(r"https?://[^\s<>\"']+")
_HEX = re.compile(rf"(?<![A-Fa-f0-9])[A-Fa-f0-9]{{{HEX_MIN_LENGTH},}}(?![A-Fa-f0-9])")
_BASE64 = re.compile(
    rf"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{{{BASE64_MIN_LENGTH},}}={{0,2}}(?![A-Za-z0-9+/])"
)
# HTML entities for ``&`` are tried before a bare ``&`` so the separator is
# not read as part of the parameter name.
_QUERY_PAIR = re.compile(
    r"(?:&(?:amp|#38|#x26);|[?&#])([^=&#?\s]+)=([^&#?\s]+)",
    re.IGNORECASE,
)
_CREDENTIAL_NAME = re.compile(
    r"(?i)^(?:access_token|refresh_token|id_token|client_secret|"
    r"api[_-]?key|apikey|password|passwd|secret|token|auth|jwt|"
    r"sig|signature|key)$"
)
_USERINFO_PASSWORD = re.compile(r"https?://[^/\s:@]+:([^@/\s]+)@")
_STATUS_VALUES = frozenset(
    {
        "pendiente",
        "pendientes",
        "pending",
        "entrega",
        "entregado",
        "entregada",
        "none",
        "null",
        "nil",
        "n/a",
        "na",
        "vacio",
        "vacío",
        "empty",
        "falta",
        "faltante",
        "missing",
        "tbd",
        "todo",
        "later",
        "no",
        "false",
        "true",
        "si",
        "sí",
        "ok",
    }
)
# The value runs until whitespace, so a comma inside a password stays inside
# the span. A status word is decided later, including a CSV field after it.
_ASSIGNED_SECRET = re.compile(
    r"(?i)\b(?:password|secret|token|api[_ -]?key)\s*[:=]\s*([^\s]+)"
)
_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "pem_private_key",
        re.compile(
            r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
            r"[\s\S]+?"
            r"-----END (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
        ),
    ),
    ("bearer", re.compile(r"(?i)\bBearer\s+\S+")),
    ("assigned_secret", _ASSIGNED_SECRET),
    ("github_pat", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("ghp", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    # Real access key ids are AKIA plus 16. The floor is 14 so a shorter
    # obvious fake still matches, and a real key still matches.
    ("aws_akia", re.compile(r"\bAKIA[A-Z0-9]{14,}\b")),
    ("cvk", re.compile(r"(?i)\bcvk_[A-Za-z0-9_\-]{8,}")),
    ("sk", re.compile(r"(?i)\bsk-[A-Za-z0-9_\-]{8,}")),
    (
        "jwt",
        re.compile(
            r"\b[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"
        ),
    ),
    ("account_number", re.compile(r"\b\d{16,18}\b")),
)
_PRIORITY = {
    "pem_private_key": 0,
    "bearer": 1,
    "assigned_secret": 2,
    "supabase_service_role": 3,
    "jwt": 4,
    "github_pat": 5,
    "ghp": 6,
    "aws_akia": 7,
    "cvk": 8,
    "sk": 9,
    "jev_configured_key": 10,
    "account_number": 11,
    "high_entropy_hex": 12,
    "high_entropy_base64": 13,
}


class ScanFailure(Exception):
    """Value-free scan failure. The message is fixed."""


@dataclass(frozen=True)
class Hit:
    rule: str
    start: int
    end: int


def shannon_entropy(text: str) -> float:
    """Shannon entropy in bits per character. Empty text is 0."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def readonly_uri(path: str | Path) -> str:
    """SQLite URI that opens ``path`` with mode=ro."""
    absolute = Path(path).expanduser().resolve()
    return "file:" + quote(absolute.as_posix(), safe="/") + "?mode=ro"


def connect_readonly(path: str | Path) -> sqlite3.Connection:
    """Open ``path`` read-only. Writes raise sqlite3.OperationalError."""
    connection = sqlite3.connect(readonly_uri(path), uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def _b64url_decode(segment: str) -> bytes | None:
    padding = "=" * (-len(segment) % 4)
    try:
        return base64.urlsafe_b64decode(segment + padding)
    except (ValueError, TypeError):
        return None


def _jwt_rule(token: str) -> str:
    parts = token.split(".")
    if len(parts) != 3:
        return "jwt"
    raw = _b64url_decode(parts[1])
    if raw is None:
        return "jwt"
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "jwt"
    if isinstance(payload, dict) and payload.get("role") == "service_role":
        return "supabase_service_role"
    return "jwt"


def _covered(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start >= left and end <= right for left, right in spans)


def _intersects(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < right and end > left for left, right in spans)


def _status_assignment(match: re.Match[str]) -> bool:
    """True when the assignment is a status, not a credential.

    The first comma-separated piece must be a status word. Later pieces may
    be plain words (a CSV field such as ``propietario``). A later piece with
    a digit or a symbol is a credential, so the whole value stays a hit.
    A value that is only punctuation is not a status.
    """
    raw = match.group(1).strip()
    parts = [part.strip() for part in re.split(r"[,;]", raw)]
    parts = [part for part in parts if part]
    if not parts:
        return False
    # Sentence punctuation belongs to the status word only. A symbol on a
    # later piece, such as ``liveKey)``, is part of the credential.
    head = parts[0].rstrip(".,:;)").strip()
    if head.casefold() not in _STATUS_VALUES:
        return False
    return all(part.isalpha() for part in parts[1:])


def _unquote_twice(raw: str) -> str:
    decoded = raw
    for _ in range(2):
        nxt = unquote(decoded)
        if nxt == decoded:
            break
        decoded = nxt
    return decoded


def _percent_encoded_credential_hits(text: str) -> list[Hit]:
    """Flag a credential query value that is percent-encoded in the note.

    The raw text is not hex, so the entropy rules never see it. The span
    stays on the encoded bytes.
    """
    hits: list[Hit] = []
    hex_digits = set("0123456789abcdefABCDEF")
    for match in _QUERY_PAIR.finditer(text):
        if not _CREDENTIAL_NAME.fullmatch(_query_name(match.group(1))):
            continue
        raw = match.group(2)
        decoded = _unquote_twice(raw)
        if decoded == raw:
            continue
        if len(decoded) >= HEX_MIN_LENGTH and all(char in hex_digits for char in decoded):
            hits.append(Hit("high_entropy_hex", match.start(2), match.end(2)))
        elif len(decoded) >= BASE64_MIN_LENGTH and _BASE64.fullmatch(decoded):
            hits.append(Hit("high_entropy_base64", match.start(2), match.end(2)))
    return hits


def _query_name(raw: str) -> str:
    """Decode a query name at most twice. Offsets stay on the raw URL."""
    return _unquote_twice(raw)


def _credential_value_spans(text: str) -> list[tuple[int, int]]:
    spans = [
        (match.start(2), match.end(2))
        for match in _QUERY_PAIR.finditer(text)
        if _CREDENTIAL_NAME.fullmatch(_query_name(match.group(1)))
    ]
    spans.extend(
        (match.start(1), match.end(1)) for match in _USERINFO_PASSWORD.finditer(text)
    )
    return spans


def _configured_key_hits(text: str) -> list[Hit]:
    raw = os.environ.get("JEV_API_KEY", "").strip()
    if len(raw) < _JEV_MIN_LENGTH:
        return []
    hits: list[Hit] = []
    cursor = 0
    while True:
        found = text.find(raw, cursor)
        if found < 0:
            break
        hits.append(Hit("jev_configured_key", found, found + len(raw)))
        cursor = found + len(raw)
    return hits


def _overlaps(left: Hit, right: Hit) -> bool:
    return left.start < right.end and right.start < left.end


def _resolve(hits: list[Hit]) -> list[Hit]:
    ordered = sorted(hits, key=lambda hit: (_PRIORITY[hit.rule], hit.start, hit.start - hit.end))
    kept: list[Hit] = []
    for hit in ordered:
        if any(_overlaps(hit, previous) for previous in kept):
            continue
        kept.append(hit)
    kept.sort(key=lambda hit: (hit.start, hit.end, hit.rule))
    return kept


def credential_value(text: str, start: int, end: int, rule: str) -> str:
    """The secret inside a hit.

    An assignment hit is the whole ``password: value`` span. The credential
    is the captured value, not the label. Every other rule's span is the
    credential itself.
    """
    span = text[start:end]
    if rule == "assigned_secret":
        match = _ASSIGNED_SECRET.search(span)
        if match:
            raw = match.group(1).strip()
            trimmed = raw.rstrip(".,:;)").strip()
            # A value that is only punctuation must stay intact. Stripping it
            # to empty would let a reason quote it without a hit.
            return trimmed or raw
    if rule == "bearer":
        parts = span.split(None, 1)
        if len(parts) == 2:
            return parts[1]
    return span


def _entropy_exempt(
    start: int,
    end: int,
    urls: list[tuple[int, int]],
    credentials: list[tuple[int, int]],
) -> bool:
    """Skip entropy inside a URL unless the span is a credential value."""
    if not _covered(start, end, urls):
        return False
    if _intersects(start, end, credentials):
        return False
    return True


def _assignment_end(
    text: str, start: int, end: int, urls: list[tuple[int, int]]
) -> int:
    """Inside a URL, a later ``?`` starts the next query parameter."""
    if not _covered(start, end, urls):
        return end
    question = text.find("?", start, end)
    if question < 0:
        return end
    return question


def find_secrets(text: str) -> list[Hit]:
    """Return non-overlapping secret spans in ``text``."""
    if not text:
        return []
    hits: list[Hit] = []
    urls = [(match.start(), match.end()) for match in _URL.finditer(text)]
    for rule, pattern in _PATTERNS:
        for match in pattern.finditer(text):
            if rule == "assigned_secret" and _status_assignment(match):
                continue
            name = _jwt_rule(match.group(0)) if rule == "jwt" else rule
            end = match.end()
            if rule == "assigned_secret":
                end = _assignment_end(text, match.start(), end, urls)
            hits.append(Hit(name, match.start(), end))
    hits.extend(_configured_key_hits(text))
    hits.extend(_percent_encoded_credential_hits(text))
    credentials = _credential_value_spans(text)
    occupied = [(hit.start, hit.end) for hit in hits]
    for match in _HEX.finditer(text):
        if shannon_entropy(match.group(0)) < HEX_MIN_ENTROPY:
            continue
        if _entropy_exempt(match.start(), match.end(), urls, credentials):
            continue
        if _covered(match.start(), match.end(), occupied):
            continue
        hits.append(Hit("high_entropy_hex", match.start(), match.end()))
    for match in _BASE64.finditer(text):
        if shannon_entropy(match.group(0)) < BASE64_MIN_ENTROPY:
            continue
        if _entropy_exempt(match.start(), match.end(), urls, credentials):
            continue
        if _covered(match.start(), match.end(), occupied):
            continue
        hits.append(Hit("high_entropy_base64", match.start(), match.end()))
    return _resolve(hits)


def _utf8(raw: object) -> str:
    """Decode TEXT that was read as bytes. Never attach the bytes to an error."""
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, bytes):
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            raise ScanFailure("scan failed") from None
    raise ScanFailure("scan failed")


def value_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def scan_connection(connection: sqlite3.Connection) -> list[dict]:
    """Scan ``notes.body``. The dicts do not contain the secret value.

    TEXT is read as bytes so a malformed row cannot raise a decoder error
    that includes the cell.
    """
    connection.text_factory = bytes
    try:
        rows = connection.execute(
            "SELECT id, body FROM notes ORDER BY id"
        ).fetchall()
    except sqlite3.Error:
        raise ScanFailure("scan failed") from None
    records: list[dict] = []
    for row in rows:
        note_id = _utf8(row["id"])
        body = _utf8(row["body"])
        for hit in find_secrets(body):
            value = body[hit.start:hit.end]
            records.append(
                {
                    "note_id": note_id,
                    "rule": hit.rule,
                    "start": hit.start,
                    "end": hit.end,
                    "value_sha256": value_sha256(value),
                }
            )
    return records


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv if argv is None else argv)
    if len(args) != 2:
        print("usage: company_vault_secret_scan.py DB", file=sys.stderr)
        return 2
    try:
        connection = connect_readonly(args[1])
    except sqlite3.Error:
        print("cannot open database read-only", file=sys.stderr)
        return 2
    try:
        try:
            records = scan_connection(connection)
        except Exception:
            print("scan failed", file=sys.stderr)
            return 1
        for record in records:
            sys.stdout.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")
    finally:
        connection.close()
    return 0
