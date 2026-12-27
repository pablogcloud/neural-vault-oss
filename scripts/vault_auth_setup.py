#!/usr/bin/env python3
"""Generate browser-login credentials for Neural Vault (scrypt + optional TOTP).

Outputs systemd Environment lines or .env lines without touching the git repo.
Run interactively on the server so your password never passes through shell
history or chat logs:

    python3 scripts/vault_auth_setup.py --username owner --totp --format systemd
"""
from __future__ import annotations

import argparse
import getpass
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain.utils.browser_auth import (  # noqa: E402
    build_otpauth_uri,
    generate_totp_secret,
    hash_password,
    validate_username_for_setup,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate Neural Vault browser auth environment variables."
    )
    parser.add_argument("--username", default="owner", help="Authorized username (default: owner)")
    parser.add_argument(
        "--issuer",
        default="Neural Vault",
        help="TOTP issuer label shown in authenticator apps",
    )
    parser.add_argument(
        "--totp",
        action="store_true",
        help="Generate a TOTP 2FA secret and otpauth:// URI",
    )
    parser.add_argument(
        "--format",
        choices=("env", "systemd"),
        default="env",
        help="Output format: dotenv or systemd [Service] drop-in",
    )
    parser.add_argument(
        "--generate-password",
        action="store_true",
        help="Generate a random 24-character password instead of prompting",
    )
    args = parser.parse_args(argv)

    username = args.username.strip()
    if not validate_username_for_setup(username):
        print(
            "Error: --username must be 1-64 characters from [A-Za-z0-9._@-]",
            file=sys.stderr,
        )
        return 2

    if args.generate_password:
        password = secrets.token_urlsafe(18)
    else:
        pw1 = getpass.getpass(f"Password for {username}: ")
        pw2 = getpass.getpass("Confirm password: ")
        if pw1 != pw2:
            print("Error: passwords do not match", file=sys.stderr)
            return 2
        if len(pw1) < 12:
            print("Error: password must be at least 12 characters", file=sys.stderr)
            return 2
        password = pw1

    pw_hash = hash_password(password)
    session_secret = secrets.token_urlsafe(48)
    totp_secret = generate_totp_secret() if args.totp else ""

    pairs = [
        ("VAULT_AUTH_USERNAME", username),
        ("VAULT_AUTH_PASSWORD_HASH", pw_hash),
        ("VAULT_AUTH_SESSION_SECRET", session_secret),
    ]
    if totp_secret:
        pairs.append(("VAULT_AUTH_TOTP_SECRET", totp_secret))

    if args.format == "systemd":
        print("[Service]")
        for key, val in pairs:
            # systemd Environment= does not expand $, only % specifiers.
            escaped = val.replace("%", "%%")
            print(f'Environment="{key}={escaped}"')
    else:
        for key, val in pairs:
            # Single-quote values containing $ so docker compose .env files
            # do not treat $32768 as a variable reference.
            if "$" in val:
                print(f"{key}='{val}'")
            else:
                print(f"{key}={val}")

    if args.generate_password:
        print(f"\n# Generated password (store in your password manager): {password}", file=sys.stderr)
    if totp_secret:
        uri = build_otpauth_uri(totp_secret, account=username, issuer=args.issuer)
        print(f"\n# TOTP secret (Base32): {totp_secret}", file=sys.stderr)
        print(f"# Authenticator URI:    {uri}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
