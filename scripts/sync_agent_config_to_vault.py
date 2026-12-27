#!/usr/bin/env python3
"""Sync an agent-config checkout into the Neural Vault.

Builds a redacted snapshot with ``brain.utils.agent_config_sync`` and either
POSTs it to ``/agent-config/sync`` or applies it directly to a local SQLite
DB with ``--db``. Prints a clean JSON summary; never prints any token.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

_DEFAULT_SECRETS_PATH = Path.home() / ".config" / "neural-vault" / "config.env"
_DEFAULT_JSON_CONFIG_PATH = Path.home() / ".vault-config.json"
_DEFAULT_BASE_URL = "http://localhost:8100"


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        values[key.strip()] = val.strip().strip('"').strip("'")
    return values


def _load_json_config(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid vault config file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"invalid vault config file {path}: expected JSON object")
    return data


def _resolve_api(args) -> tuple[str, str]:
    env_cfg = _parse_env_file(Path(os.environ.get("VAULT_SECRETS_PATH") or os.environ.get("NEURAL_VAULT_CONFIG") or _DEFAULT_SECRETS_PATH).expanduser())
    json_cfg = _load_json_config(_DEFAULT_JSON_CONFIG_PATH)
    base = (
        args.api_url
        or os.environ.get("NEURAL_VAULT_URL")
        or os.environ.get("VAULT_API_URL")
        or os.environ.get("VAULT_BASE_URL")
        or env_cfg.get("NEURAL_VAULT_URL")
        or env_cfg.get("VAULT_API_URL")
        or env_cfg.get("VAULT_BASE_URL")
        or json_cfg.get("api_url")
        or json_cfg.get("base_url")
        or _DEFAULT_BASE_URL
    )
    token = (
        os.environ.get("NEURAL_VAULT_API_TOKEN")
        or os.environ.get("VAULT_API_TOKEN")
        or env_cfg.get("NEURAL_VAULT_API_TOKEN")
        or env_cfg.get("VAULT_API_TOKEN")
        or json_cfg.get("token")
        or json_cfg.get("api_token")
        or ""
    )
    return str(base).rstrip("/"), str(token)


def _post_sync(base: str, token: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        f"{base}/agent-config/sync", data=data, headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            detail = exc.reason or ""
        raise RuntimeError(f"HTTP {exc.code} syncing to {base}/agent-config/sync: {detail}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"network error syncing to {base}/agent-config/sync: {exc.reason}") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync agent-config into the vault")
    parser.add_argument("--config-dir", default=str(Path.home() / "agent-config"))
    parser.add_argument("--machine", default=None)
    parser.add_argument("--api-url", default=None)
    parser.add_argument("--db", default=None, help="Direct local SQLite mode (path to brain.db)")
    parser.add_argument("--no-link-skills", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Build snapshot only; write nothing")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from brain.utils.agent_config_sync import SCHEMA_VERSION, apply_snapshot, build_snapshot

    try:
        snapshot = build_snapshot(Path(args.config_dir), machine=args.machine)
        if args.dry_run:
            print(json.dumps({
                "dry_run": True,
                "commit_sha": snapshot.get("commit_sha"),
                "branch": snapshot.get("branch"),
                "documents": len(snapshot.get("documents") or []),
                "skills": len(snapshot.get("skills") or []),
                "document_ids": [d.get("id") for d in snapshot.get("documents") or []],
                "skill_ids": [s.get("id") for s in snapshot.get("skills") or []],
            }, indent=2, ensure_ascii=False))
            return 0

        link_skills = not args.no_link_skills
        if args.db:
            from brain import database as _db

            _db.DB_PATH = Path(args.db)
            _db._invalidate_connection()
            summary = apply_snapshot(snapshot, link_skills=link_skills)
        else:
            base, token = _resolve_api(args)
            payload = {
                "schema_version": SCHEMA_VERSION,
                "commit_sha": snapshot.get("commit_sha"),
                "branch": snapshot.get("branch"),
                "machine": snapshot.get("machine"),
                "documents": snapshot.get("documents") or [],
                "skills": snapshot.get("skills") or [],
                "link_skills": link_skills,
            }
            summary = _post_sync(base, token, payload)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except (ValueError, RuntimeError) as exc:
        print(f"sync_agent_config_to_vault: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
