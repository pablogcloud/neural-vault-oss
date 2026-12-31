"""Shared second stage of selfhost/setup.sh and selfhost/setup.ps1."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / "selfhost" / ".env"
COMPOSE = ENV.parent / "docker-compose.selfhost.yml"
CLI = [sys.executable, "-B", str(ROOT / "bin" / "vault")]


def settings(lines):
    return {k: v.strip().strip("'\"") for line in lines if not line.startswith("#") and "=" in line
            for k, v in [line.split("=", 1)]}


def update_env(lines, changes):
    lines = [line for line in lines if line.split("=", 1)[0] not in changes]
    for key, value in changes.items():
        quoted = f"'{value}'" if "$" in value else value
        lines.append(f"{key}={quoted}")
    temp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=ENV.parent,
                                         prefix=".env.", delete=False) as f:
            temp = Path(f.name)
            f.write("\n".join(lines) + "\n")
        os.replace(temp, ENV)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def yes(label):
    return input(label + " [y/N] ").strip().casefold() in ("y", "yes")


def port(values, key):
    defaults = {"NEURAL_VAULT_API_PORT": "8100", "NEURAL_VAULT_MCP_PORT": "3334"}
    value = os.environ.get(key) or values.get(key) or defaults[key]
    if not value.isdigit() or not 1 <= int(value) <= 65535:
        raise ValueError(f"Invalid {key} in the environment or selfhost/.env.")
    return value


def main():
    parser = argparse.ArgumentParser(description="Guided Neural Vault setup. Start with selfhost/setup.sh or setup.ps1.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--viewer", action="store_true", help="HTTPS and browser login")
    group.add_argument("--tls", action="store_true", help="HTTPS for remote agents without a viewer")
    group.add_argument("--core", action="store_true", help="Loopback API and MCP only")
    parser.add_argument("--review-mode", action="store_true", help="Hold new memories for review")
    parser.add_argument("--seed", action="store_true",
                        help="Seed starter engineering principles after healthcheck passes")
    parser.add_argument("--hourly-learning", action=argparse.BooleanOptionalAction,
                        help="Audit closed sessions and feedback locally once an hour")
    parser.add_argument("--non-interactive", action="store_true", help="No prompts or account discovery")
    parser.add_argument("--skip-agents", action="store_true", help="Link subscriptions later on an agent workstation")
    parser.add_argument("--no-start", action="store_true", help="Prepare files without Docker")
    parser.add_argument("--skip-docker-check", action="store_true", help="Offline compatibility alias for --no-start")
    args = parser.parse_args()
    if sys.version_info < (3, 10):
        raise ValueError("Use Python 3.10 or later.")
    interactive = not args.non_interactive and sys.stdin.isatty()
    start = not (args.no_start or args.skip_docker_check)
    lines = ENV.read_text(encoding="utf-8-sig").splitlines()
    values = settings(lines)
    changes = {}
    if (os.environ.get("INGEST_LOOP_ENABLED") or values.get("INGEST_LOOP_ENABLED") or "0").lower() not in (
            "1", "true", "yes", "on"):
        print("The built-in ingest worker is off. If you have no separate worker, set "
              "INGEST_LOOP_ENABLED=1 and INGEST_CLASSIFY_BACKEND=rules in selfhost/.env.")
    viewer = args.viewer or (interactive and not args.core and not args.tls and yes("Enable the HTTPS browser viewer?"))
    if args.review_mode or (interactive and values.get("VAULT_APPROVAL_MODE") != "review"
                            and yes("Hold new memories for review?")):
        changes["VAULT_APPROVAL_MODE"] = "review"
    hourly = values.get("VAULT_LEARNING_ENABLED", "0").lower() in {"1", "yes", "true", "on"}
    if args.hourly_learning is not None:
        hourly = args.hourly_learning
    elif interactive and not hourly:
        hourly = yes("Review closed sessions and feedback locally every hour? Rules need your approval.")
    if args.hourly_learning is not None or hourly:
        changes["VAULT_LEARNING_ENABLED"] = "1" if hourly else "0"
    print("Hourly learning setting:", "enabled" if hourly else "disabled")
    if viewer:
        username = values.get("VAULT_AUTH_USERNAME") or "owner"
        if not values.get("VAULT_AUTH_PASSWORD_HASH"):
            if interactive:
                generated = subprocess.run(
                    [sys.executable, "-B", str(ROOT / "scripts" / "vault_auth_setup.py"), "--username", username],
                    stdout=subprocess.PIPE, check=True, text=True,
                )
                changes["VAULT_AUTH_PASSWORD_HASH"] = settings(generated.stdout.splitlines())["VAULT_AUTH_PASSWORD_HASH"]
            elif start:
                raise ValueError("Set VAULT_AUTH_PASSWORD_HASH in selfhost/.env before starting the viewer unattended.")
            else:
                print("Set VAULT_AUTH_PASSWORD_HASH before starting the viewer.")
        if not values.get("VAULT_AUTH_USERNAME"):
            changes["VAULT_AUTH_USERNAME"] = username
        if not values.get("VAULT_AUTH_SESSION_SECRET"):
            changes["VAULT_AUTH_SESSION_SECRET"] = secrets.token_urlsafe(48)
    if changes:
        update_env(lines, changes)
    api = "http://127.0.0.1:" + port(values, "NEURAL_VAULT_API_PORT")
    mcp = "http://127.0.0.1:" + port(values, "NEURAL_VAULT_MCP_PORT") + "/"
    token = os.environ.get("NEURAL_VAULT_API_TOKEN") or values["NEURAL_VAULT_API_TOKEN"]
    local = {**os.environ, "NEURAL_VAULT_URL": api, "NEURAL_VAULT_API_TOKEN": token}
    config = Path(os.environ.get("NEURAL_VAULT_CONFIG", "~/.config/neural-vault/config.env")).expanduser()
    if not config.exists() or (interactive and yes("Replace the existing Vault CLI connection with this local server?")):
        subprocess.run([*CLI, "init", "--non-interactive", "--url", api], check=True, env=local)
    else:
        print("Kept existing CLI configuration. Run vault init to change it.")
    if start:
        compose = ["docker", "compose", "--env-file", str(ENV), "-f", str(COMPOSE)]
        if viewer or args.tls:
            compose += ["--profile", "viewer" if viewer else "tls"]
        subprocess.run([*compose, "up", "-d", "--build"], check=True)
        print(f"Waiting for {api}/health ...", flush=True)
        for _ in range(60):
            try:
                with urllib.request.urlopen(api + "/health", timeout=3) as response:
                    if response.status == 200:
                        break
            except (OSError, urllib.error.URLError):
                pass
            time.sleep(2)
        else:
            raise ValueError("Vault did not become healthy. Check docker compose logs brain.")
        subprocess.run([*CLI, "doctor"], check=True, env=local)
        print("Local Vault API checks passed.")
        if args.seed:
            print("Seeding starter engineering principles...")
            seed_proc = subprocess.run([*CLI, "seed", "--pack", "engineering-principles"], env=local, check=False)
            if seed_proc.returncode != 0:
                print(
                    "[warn] Starter principle seed did not complete; run "
                    "'vault seed --pack engineering-principles' once the vault is reachable."
                )
    else:
        print("Files prepared. Containers were not started or checked.")
        if args.seed:
            print(
                "[info] Vault stack was not started; run "
                "'vault seed --pack engineering-principles' once the vault is reachable."
            )
    print(f"Local MCP client URL: {mcp}")
    print(f"Example: node selfhost/router-bridge/generate-mcp-config.mjs --client codex --url {mcp} --no-token")
    command = "python" if sys.platform == "win32" else "python3"
    print(f"Check learning with {command} bin/vault learning status. See {command} bin/vault learning --help.")
    if interactive and not args.skip_agents:
        try:
            if subprocess.run([*CLI, "config", "setup"]).returncode == 0:
                return
        except KeyboardInterrupt:
            pass
        print("Optional subscription setup did not finish. Your Vault settings are unchanged.")
    print(f"On each agent workstation, run {command} bin/vault config setup to link subscriptions.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"Setup stopped. A required step failed (exit {exc.returncode}).")
    except (OSError, ValueError, KeyError, EOFError) as exc:
        sys.exit(f"Setup stopped. {exc}")
