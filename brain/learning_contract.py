"""Portable lesson format. Keep this module and its imports standard-library only."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from urllib.parse import unquote, urlsplit

from brain.utils.secret_scan import find_secrets

# Only deliberate, user-supplied fields enter a lesson. Never infer the OS user,
# machine, repository, client settings, profile, or cached session.
FIELDS = {"problem", "rule", "polarity", "evidence_kind", "evidence"}
KINDS = {"test", "error", "path", "commit", "url", "user-confirm", "session"}
SESSION = re.compile(r"[0-9a-f]{8}-[0-9a-f]{3}")
RULE_ID = re.compile(r"[0-9a-f]{16}")
_RESTRICTED = re.compile(
    r"(?i)(?:\b(?:private|confidential|sensitive|restricted|no[-_ ]?(?:learn|share|store)|"
    r"do[-_ ]?not[-_ ]?(?:learn|share|store)|local[-_ ]?only)\b|"
    r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|\b[a-z]:[\\/]|(?:^|[\s'\x22=(])(?:[~]?[\\/](?:home|users|root|"
    r"documents and settings)[\\/]|~[\\/]|\\\\)|"
    r"\b(?:password|passphrase|secret|api[-_ ]?key|token|authorization|cookie)\s*[:=]|"
    r"\bbearer\s+\S+|-----BEGIN [\w ]*PRIVATE KEY-----|"
    r"\bhttps?://[^\s/]*@|\bhttps?://\S*[?#])"
)
_BAD_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff\u202a-\u202e\u2066-\u2069]")


class InvalidLesson(ValueError):
    """Only static, non-reflecting messages may be shown to clients."""


def private(text: str) -> bool:
    if not isinstance(text, str) or _BAD_CONTROL.search(text):
        return True
    text = unicodedata.normalize("NFKC", text)
    for _ in range(3):
        if _RESTRICTED.search(text) or _BAD_CONTROL.search(text) or find_secrets(text):
            return True
        decoded = unquote(text)
        if decoded == text:
            return False
        text = decoded
    return True


def compact(text: str) -> str:
    return " ".join(text.split())


def normalize(raw: dict, *, review: bool = False) -> dict:
    if not isinstance(raw, dict) or set(raw) != FIELDS:
        raise InvalidLesson("Provide only problem, rule, polarity, evidence_kind and evidence.")
    item = {}
    for field, minimum, maximum in (("problem", 24, 1000), ("rule", 24, 600),
                                     ("evidence", 16, 1000), ("polarity", 1, 16),
                                     ("evidence_kind", 1, 16)):
        value = raw[field]
        if not isinstance(value, str) or len(value) > maximum or private(value):
            raise InvalidLesson(f"Check {field} for private data, invalid characters or excess length.")
        value = compact(value)
        if len(value) < minimum or not any(c.isalnum() for c in value):
            raise InvalidLesson(f"Provide a meaningful {field} of at least {minimum} characters.")
        item[field] = value
    if item["polarity"] not in {"worked", "failed-path"}:
        raise InvalidLesson("Use worked or failed-path.")
    kind, proof = item["evidence_kind"], item["evidence"]
    if kind not in KINDS or (kind == "session") != review:
        raise InvalidLesson("Use session evidence only for review approvals.")
    if kind == "path" and ("/" not in proof or proof.startswith(("/", "~")) or "\\" in proof
                           or ".." in proof.split("/")):
        raise InvalidLesson("Use a project-relative evidence path with forward slashes.")
    if kind == "commit" and not re.fullmatch(r"[0-9a-f]{7,12} .+", proof):
        raise InvalidLesson("Use a short commit ID followed by the observation.")
    if kind == "url":
        try:
            url = urlsplit(proof)
            allowed = (url.scheme == "https" and url.hostname and not url.username
                       and not url.password and not url.query and not url.fragment
                       and not any(c.isspace() for c in proof))
        except ValueError:
            allowed = False
        if not allowed:
            raise InvalidLesson("Use an HTTPS reference without credentials, parameters or fragments.")
    if len({item[k].casefold() for k in ("problem", "rule", "evidence")}) != 3:
        raise InvalidLesson("Describe the problem, rule and evidence separately.")
    return item


def rule_id(item: dict) -> str:
    return hashlib.sha256(item["rule"].casefold().encode()).hexdigest()[:16]


def render(item: dict, session_id: str) -> tuple[str, list[str]]:
    key = rule_id(item)
    polarity = item["polarity"]
    body = (
        f"VERIFIED_LESSON polarity={polarity} id={key}\n"
        f"PROBLEM: {item['problem']}\nRULE: {item['rule']}\n"
        f"EVIDENCE ({item['evidence_kind']}): {item['evidence']}\n"
        f"AGENT: recorder\nSESSION: {session_id}\n"
    )
    return body, ["verified-lesson", "lesson-rule", f"polarity:{polarity}", "agent:recorder", f"rule:{key}"]


def receipt_digest(body: str, tags: list[str]) -> str:
    return hashlib.sha256(json.dumps([body, tags], separators=(",", ":")).encode()).hexdigest()


def matches(receipt: dict, item: dict, acknowledged: dict | None = None) -> bool:
    """Bind the durable readback to the exact session, artifact, body and tags."""
    if not isinstance(receipt, dict):
        return False
    sid = receipt.get("session_id")
    aid = receipt.get("artifact_id")
    return (
        isinstance(sid, str) and SESSION.fullmatch(sid) is not None
        and type(aid) is int and aid > 0 and receipt.get("rule_id") == rule_id(item)
        and receipt.get("digest") == receipt_digest(*render(item, sid))
        and receipt.get("state") in ("queued", "indexed")
        and (acknowledged is None or (
            isinstance(acknowledged, dict)
            and all(receipt.get(k) == acknowledged.get(k)
                    for k in ("session_id", "artifact_id", "rule_id", "digest"))
            and type(acknowledged.get("artifact_id")) is int
        ))
    )
