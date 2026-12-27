# brain/profiles.py
"""Company agent profiles and API key hashing. Used when COMPANY_VAULT=1."""
from __future__ import annotations

import hashlib
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional

from brain.auth_company import secrets_equal
from brain.database import read_query, write_query

KEY_PREFIX_LEN = 12
_KEY_BYTES = 32
# Compared when the lookup misses so unknown keys still pay compare_digest.
_DUMMY_HASH = hashlib.sha256(b"company-vault-unknown-key").hexdigest()


@dataclass(frozen=True)
class AgentProfile:
    id: str
    slug: str
    display_name: str
    employee_email: Optional[str]
    surface: str
    key_prefix: str
    active: bool


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.strip().encode("utf-8")).hexdigest()


def generate_api_key() -> str:
    return "cvk_" + secrets.token_urlsafe(_KEY_BYTES)


def key_prefix(raw_key: str) -> str:
    return raw_key.strip()[:KEY_PREFIX_LEN]


def _row_to_profile(row: dict) -> AgentProfile:
    return AgentProfile(
        id=row["id"],
        slug=row["slug"],
        display_name=row["display_name"],
        employee_email=row.get("employee_email"),
        surface=row["surface"],
        key_prefix=row["key_prefix"],
        active=bool(row.get("active", 1)),
    )


def resolve_profile_by_key(raw_key: str) -> Optional[AgentProfile]:
    """Active profile whose api_key_hash matches. Unknown and revoked return None."""
    if not raw_key or not raw_key.strip():
        return None
    digest = hash_api_key(raw_key)
    rows = read_query(
        """SELECT id, slug, display_name, employee_email, surface,
                  key_prefix, active, api_key_hash
           FROM agent_profiles
           WHERE api_key_hash = ? AND active = 1
           LIMIT 1""",
        (digest,),
    )
    stored = rows[0]["api_key_hash"] if rows else _DUMMY_HASH
    if not secrets_equal(digest, stored):
        return None
    if not rows:
        return None
    return _row_to_profile(rows[0])


def list_profiles(include_inactive: bool = False) -> List[AgentProfile]:
    sql = (
        """SELECT id, slug, display_name, employee_email, surface, key_prefix, active
           FROM agent_profiles"""
        + ("" if include_inactive else " WHERE active = 1")
        + " ORDER BY display_name"
    )
    return [_row_to_profile(row) for row in read_query(sql)]


def issue_profile(
    *,
    slug: str,
    display_name: str,
    surface: str,
    employee_email: Optional[str] = None,
    raw_key: Optional[str] = None,
) -> tuple[AgentProfile, str]:
    """Create or rotate a profile key. Returns (profile, raw_key_once)."""
    slug = slug.strip().lower().replace(" ", "-")
    if not slug or not display_name.strip() or not surface.strip():
        raise ValueError("slug, display_name, and surface are required")

    raw = raw_key or generate_api_key()
    digest = hash_api_key(raw)
    prefix = key_prefix(raw)
    now = datetime.now(timezone.utc).isoformat()

    existing = read_query(
        "SELECT id FROM agent_profiles WHERE slug = ? LIMIT 1", (slug,)
    )
    if existing:
        pid = existing[0]["id"]
        write_query(
            """UPDATE agent_profiles
               SET display_name = ?, employee_email = ?, surface = ?,
                   api_key_hash = ?, key_prefix = ?, active = 1, updated_at = ?
               WHERE id = ?""",
            (
                display_name.strip(),
                (employee_email or "").strip() or None,
                surface.strip().lower(),
                digest,
                prefix,
                now,
                pid,
            ),
        )
    else:
        pid = str(uuid.uuid4())
        write_query(
            """INSERT INTO agent_profiles
                 (id, slug, display_name, employee_email, surface,
                  api_key_hash, key_prefix, active, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)""",
            (
                pid,
                slug,
                display_name.strip(),
                (employee_email or "").strip() or None,
                surface.strip().lower(),
                digest,
                prefix,
                now,
                now,
            ),
        )

    profile = resolve_profile_by_key(raw)
    if profile is None:
        raise RuntimeError("profile issued but resolve failed")
    return profile, raw


def ensure_seed_profiles() -> List[tuple[str, str, str]]:
    """Idempotent seed loader from VAULT_PROFILES_FILE (JSON array). Does not run at process start.

    Returns [(slug, prefix, status)] where status is 'exists' or 'issued'.
    The raw key is not included. Callers that just issued a key must read it
    from issue_profile, not from this status string.
    """
    import json
    import os
    from pathlib import Path

    raw_path = (os.environ.get("VAULT_PROFILES_FILE") or "").strip()
    if not raw_path:
        return []
    path = Path(raw_path)
    if not path.is_file():
        return []
    seeds = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(seeds, list):
        return []
    out: List[tuple[str, str, str]] = []
    for seed in seeds:
        if not isinstance(seed, dict) or not seed.get("slug"):
            continue
        rows = read_query(
            "SELECT key_prefix FROM agent_profiles WHERE slug = ? LIMIT 1",
            (seed["slug"],),
        )
        if rows:
            out.append((seed["slug"], rows[0]["key_prefix"], "exists"))
            continue
        profile, _raw = issue_profile(**seed)
        out.append((profile.slug, profile.key_prefix, "issued"))
    return out
