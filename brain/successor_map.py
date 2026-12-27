"""Old note id to successor, appended by archive and contract merge.

COMPANY_VAULT_SUCCESSOR_MAP overrides the deployed file. When it is unset,
the path is the one in deploy/company-vault/host.env, which deploy-company-vault.sh
sources and docker-compose.yml gives the brain container. That file is
`${COMPANY_VAULT_REMOTE_DIR:-/opt/company-vault}/cold/successor-map.jsonl`.
B1 scoring reads map_path() and therefore the same file. The tracked
eval/company/successor-map.jsonl is not the live map.

The last row for an old id wins. A null or empty successor clears that id,
so a hidden target does not stay in the map. Archive rewrites a successor
that is still published, and it keeps a merge id that has no note row yet.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST_ENV = ROOT / "deploy" / "company-vault" / "host.env"
_REMOTE_TOKEN = "${COMPANY_VAULT_REMOTE_DIR:-/opt/company-vault}"


def _expand_deploy_path(value: str) -> str:
    remote = os.environ.get("COMPANY_VAULT_REMOTE_DIR", "").strip() or "/opt/company-vault"
    return value.replace(_REMOTE_TOKEN, remote)


def _hosted_map() -> str:
    if not HOST_ENV.is_file():
        return ""
    for line in HOST_ENV.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("COMPANY_VAULT_SUCCESSOR_MAP="):
            return _expand_deploy_path(stripped.split("=", 1)[1].strip().strip("'\""))
    return ""


def map_path() -> Path:
    raw = os.environ.get("COMPANY_VAULT_SUCCESSOR_MAP", "").strip()
    if raw:
        return Path(_expand_deploy_path(raw))
    hosted = _hosted_map()
    if hosted:
        return Path(hosted)
    raise ValueError(
        "COMPANY_VAULT_SUCCESSOR_MAP is unset and deploy/company-vault/host.env does not set it"
    )


def load_successors(path: Path | None = None) -> dict[str, str]:
    target = path or map_path()
    mapping: dict[str, str] = {}
    if not target.exists():
        return mapping
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        old_id = row.get("old_id")
        if not isinstance(old_id, str) or not old_id:
            continue
        successor = row.get("successor")
        if isinstance(successor, str) and successor:
            mapping[old_id] = successor
        elif "successor" in row:
            mapping.pop(old_id, None)
    return mapping


def merge_successor(old_id: str, path: Path | None = None) -> str | None:
    """The merge-written successor for old_id when it is still the live mapping."""
    target = path or map_path()
    if not target.exists():
        return None
    merged: str | None = None
    current: str | None = None
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("old_id") != old_id:
            continue
        successor = row.get("successor")
        if row.get("op") == "merge" and isinstance(successor, str) and successor:
            merged = successor
        if isinstance(successor, str) and successor:
            current = successor
        elif "successor" in row:
            current = None
    if merged and current == merged:
        return merged
    return None


def append_successors(rows: list[dict], path: Path | None = None) -> None:
    if not rows:
        return
    target = path or map_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    blob = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(blob)
