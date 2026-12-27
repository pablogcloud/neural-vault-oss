"""Release hygiene. Private deny lists belong to the publisher, outside this tree."""
import ast
from pathlib import Path
import json
import os
import re
import struct
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_NAMES = {
    ".env", "config.env", "routing.json", "subscriptions.json", "usage.json",
    "aa-intelligence.json", "seat-env.json", "secrets.local.json", "credentials.json",
    "auth.json", "routing-ledger.jsonl", "current_session.json", ".mcp.json",
}
PRIVATE = {
    "absolute home": r"(?i)(?:[a-z]:[\\/]+users[\\/]+|/users/|/home/)(?!(?:user|dev|example|test|demo)[\\/])[a-z0-9_. -]+[\\/]",
    "private host": r"(?i)(?:[a-z0-9-]+\.)+(?:ts\.net|duckdns\.org|sslip\.io)\b",
    "private key": r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----",
    "provider credential": r"\b(?:gh[pousr]_|github_pat_|sk-(?:proj-|ant-)?|xox[baprs]-)[A-Za-z0-9_-]{25,}",
    "owner override": r"(?i)\b(?:ownerBarFloor|swePromo|flash_builder|preferredPools|lastResortFamilies)\b",
    "local user paths": r"(?i)(?:/root/[\w-]+/|\.claude[/\\](?:vault|secrets)/|\$HOME/Projects/[\w-]+/)",
    "email": r"(?i)[\w.+-]+@(?!(?:[\w-]+\.)?example\.(?:org|com|net|test)\b)[\w-]+\.[a-z]{2,}\b",
}


def files():
    if (ROOT / ".git").exists():
        paths = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                                        cwd=ROOT).decode().split("\0")
        return [ROOT / p for p in paths if p]
    return [p for p in ROOT.rglob("*") if p.is_file()
            and not set(p.relative_to(ROOT).parts) & {".pytest_cache", ".venv", "__pycache__", ".git", "vendor"}]


def violations(name, data):
    path = Path(name)
    if (path.name in RUNTIME_NAMES or path.suffix in {".db", ".sqlite", ".sqlite3", ".key", ".pem"}
            or (path.name.startswith(".env.") and path.name != ".env.example")
            or name.startswith(("selfhost/data/", ".t3/", ".config/", ".claude/", ".codex/"))):
        yield "runtime state"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        # Screenshots must not contain EXIF or arbitrary embedded comments.
        offset = 8
        while offset + 12 <= len(data):
            size, kind = struct.unpack(">I4s", data[offset:offset + 8])
            if kind in (b"eXIf", b"tEXt", b"zTXt", b"iTXt"):
                yield "image metadata"
            offset += size + 12
        return
    body = data.decode("utf-8")
    terms = [s.strip().casefold() for s in os.environ.get("VAULT_RELEASE_DENY", "").split(",") if s.strip()]
    text = name + "\n" + body
    if terms and (path.suffix == ".py" or name == "bin/vault"):
        # Adjacent Python string literals are concatenated at parse time.
        text += "\n" + "\n".join(node.value for node in ast.walk(ast.parse(body))
                                if isinstance(node, ast.Constant) and isinstance(node.value, str))
    if any(term in text.casefold() for term in terms):
        yield "publisher deny list"
    for label, pattern in PRIVATE.items():
        # Tests supply synthetic email addresses, tokens and forbidden policy keys as negative controls.
        if name.startswith("tests/") and label in {"email", "provider credential", "owner override", "absolute home"}:
            continue
        if re.search(pattern, body):
            yield label


def test_release_inventory():
    paths = files()
    assert len(paths) >= 200
    issues = [(p.relative_to(ROOT).as_posix(), reason) for p in paths
              for reason in violations(p.relative_to(ROOT).as_posix(), p.read_bytes())]
    assert not issues, issues
    assert json.loads((ROOT / "viewer/graph.json").read_text()) == {"nodes": [], "edges": []}


@pytest.mark.parametrize("name,content", [
    ("routing.json", ""), ("docs/readme.md", "person@" + "example.invalid"),
    ("example.txt", "sk-" + "x" * 32), ("example.md", "/home/" + "secretperson/project"),
    ("cache/output.txt", "test" + ".ts.net"), ("demo.txt", "private" + "-example"),
])
def test_negative_controls(name, content, monkeypatch):
    monkeypatch.setenv("VAULT_RELEASE_DENY", "private-example")
    assert list(violations(name, content.encode()))
    assert list(violations("guide.md", b"admin@example.org")) == []


def test_publisher_terms_match_joined_literals(monkeypatch):
    monkeypatch.setenv("VAULT_RELEASE_DENY", "sample-identity")
    assert list(violations("source.py", b"label = 'sample-' 'identity'")) == ["publisher deny list"]
