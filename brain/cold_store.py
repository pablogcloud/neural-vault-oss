"""Age-encrypted cold store for archived note bodies.

The age CLI encrypts each body to the recipient in COMPANY_VAULT_AGE_RECIPIENT.
COMPANY_VAULT_COLD_DIR is the directory (default /opt/company-vault/cold/).
archive.jsonl holds one JSON object per archive. The title and body sit only
inside the armored ciphertext.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

DEFAULT_COLD_DIR = "/opt/company-vault/cold"


class ColdStoreError(Exception):
    """The cold store could not encrypt or record a row."""


def cold_dir() -> Path:
    raw = os.environ.get("COMPANY_VAULT_COLD_DIR", "").strip()
    return Path(raw or DEFAULT_COLD_DIR)


def archive_path() -> Path:
    return cold_dir() / "archive.jsonl"


def recipient() -> str:
    value = os.environ.get("COMPANY_VAULT_AGE_RECIPIENT", "").strip()
    if not value.startswith("age1"):
        raise ColdStoreError("cold recipient is not configured")
    return value


def encrypt_payload(payload: dict) -> str:
    """Armored age ciphertext of a JSON payload. Raises ColdStoreError."""
    try:
        plaintext = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        proc = subprocess.run(
            ["age", "-r", recipient(), "-a"],
            input=plaintext,
            capture_output=True,
            check=False,
        )
    except OSError as exc:
        raise ColdStoreError("cold store encryption failed") from exc
    if proc.returncode != 0 or not proc.stdout:
        raise ColdStoreError("cold store encryption failed")
    text = proc.stdout.decode("ascii").strip()
    if not text.startswith("-----BEGIN AGE ENCRYPTED FILE-----"):
        raise ColdStoreError("cold store encryption failed")
    return text


def append_records(records: list[dict]) -> None:
    """Append JSONL rows. The directory is 0700 and the file is 0600."""
    if not records:
        return
    path = archive_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    blob = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
    flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY
    fd = os.open(path, flags, 0o600)
    try:
        os.write(fd, blob.encode("utf-8"))
    finally:
        os.close(fd)
    os.chmod(path, 0o600)


def latest_records(note_ids: list[str]) -> dict[str, dict]:
    """Last cold-store row for each id. Missing ids are absent."""
    path = archive_path()
    wanted = set(note_ids)
    found: dict[str, dict] = {}
    if not path.exists() or not wanted:
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        note_id = row.get("note_id")
        if note_id in wanted:
            found[note_id] = row
    return found
