#!/usr/bin/env python3
"""Ingest ~/.config/neural-vault/skills/*/SKILL.md files into the vault as two-tier notes.

Two-tier shape:
- body = first 350 chars (description + opening prose) — returned in search
- metadata.full_body = full SKILL.md content — only returned by read_note

Classification: routes each skill body through the local-agents vault.classify
capability at VAULT_CLASSIFY_URL. Falls back to subject:skill
if the classifier hiccups.

Idempotent on content_hash via /ingest/classified.

Token plumbing: reads ~/.config/neural-vault/classify.env (chmod 600). NEVER echos
tokens. Set DRY_RUN=1 to preview without POSTing.

Usage:
    python3 scripts/ingest_skills.py [--limit N] [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import ssl
import sys
import time
from pathlib import Path
from urllib import request as urlreq, error as urlerr

SKILLS_DIR = Path(os.environ.get("VAULT_SKILLS_DIR", "~/.config/neural-vault/skills")).expanduser()
SECRETS_FILE = Path(os.environ.get("VAULT_SECRETS_PATH", "~/.config/neural-vault/classify.env")).expanduser()
TAXONOMY_FILE = Path(__file__).resolve().parent.parent / "docs" / "taxonomy.yaml"
CLASSIFY_URL = os.environ.get("VAULT_CLASSIFY_URL", "http://localhost:8100/agents/v1/vault/classify")
INGEST_URL = "http://localhost:8100/ingest/classified"

BODY_MAX_CHARS = 350
REQUEST_TIMEOUT = 120
RETRY_ATTEMPTS = 3


def load_secrets() -> dict[str, str]:
    """Parse classify.env without leaking values."""
    if not SECRETS_FILE.exists():
        sys.exit(f"missing {SECRETS_FILE} — fetch tokens first")
    out: dict[str, str] = {}
    for line in SECRETS_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    for needed in ("INGEST_CLASSIFIED_TOKEN", "LOCAL_AGENTS_TOKEN"):
        if not out.get(needed):
            sys.exit(f"missing {needed} in {SECRETS_FILE}")
    return out


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Extract YAML frontmatter (name, description). Returns (meta, body)."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    fm_text = text[3:end].strip()
    body = text[end + 4:].lstrip("\n")
    meta: dict[str, str] = {}
    for line in fm_text.splitlines():
        m = re.match(r"^([A-Za-z_-]+):\s*(.+)$", line)
        if m:
            meta[m.group(1).strip()] = m.group(2).strip()
    return meta, body


def short_body(meta: dict, full: str) -> str:
    """Produce 200-400 char summary: description + first prose paragraph."""
    desc = meta.get("description", "").strip()
    # First non-heading paragraph from the body
    paras: list[str] = []
    for chunk in full.split("\n\n"):
        chunk = chunk.strip()
        if not chunk or chunk.startswith("#") or chunk.startswith("```"):
            continue
        paras.append(chunk)
        if len(paras) >= 1:
            break
    extra = paras[0] if paras else ""
    combined = (desc + "\n\n" + extra).strip() if desc else extra
    combined = re.sub(r"\s+", " ", combined).strip()
    if len(combined) > BODY_MAX_CHARS:
        combined = combined[:BODY_MAX_CHARS - 1].rstrip() + "…"
    return combined or desc[:BODY_MAX_CHARS]


def http_json(url: str, payload: dict, token: str) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urlreq.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    ctx = ssl.create_default_context()
    last_err: Exception | None = None
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            with urlreq.urlopen(req, timeout=REQUEST_TIMEOUT, context=ctx) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except urlerr.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            last_err = RuntimeError(f"HTTP {e.code}: {err_body[:200]}")
            if e.code in (400, 401, 403, 422):
                raise last_err  # don't retry client errors
        except (urlerr.URLError, TimeoutError, OSError) as e:
            last_err = e
        if attempt < RETRY_ATTEMPTS:
            time.sleep(2 ** attempt)
    raise last_err if last_err else RuntimeError("unknown failure")


def classify_skill(title: str, body: str, taxonomy_yaml: str, source_path: str, token: str) -> dict:
    """Call local-agents vault.classify, return normalized fields.

    Wire shape matches /v1/vault/classify: content + taxonomy_yaml +
    source_type + source_url. The local-agents service prepends taxonomy
    to the LM Studio prompt so the model returns axis-prefixed tags.
    """
    # The classifier expects the *content to classify*. Prepend title for context.
    content = f"# {title}\n\n{body}"
    payload = {
        "content": content,
        "taxonomy_yaml": taxonomy_yaml,
        "source_type": "claude_skill",
        "source_url": source_path,
    }
    try:
        resp = http_json(CLASSIFY_URL, payload, token)
    except Exception as e:
        return {
            "primary_tag": "kind:tool",
            "secondary_tags": ["origin:claude-skill"],
            "confidence": 0.0,
            "rationale": f"classifier_failed: {e}"[:300],
            "hub_id": None,
            "strength": 3.0,
        }
    if resp.get("error"):
        return {
            "primary_tag": "kind:tool",
            "secondary_tags": ["origin:claude-skill"],
            "confidence": 0.0,
            "rationale": f"classifier_error: {resp['error']}"[:300],
            "hub_id": None,
            "strength": 3.0,
        }
    # Normalize axis prefix
    primary = (resp.get("primary_tag") or "kind:tool").strip()
    if ":" not in primary:
        primary = f"subject:{primary}"
    secondary = resp.get("secondary_tags") or []
    if "origin:claude-skill" not in secondary:
        secondary = list(secondary) + ["origin:claude-skill"]
    return {
        "primary_tag": primary,
        "secondary_tags": secondary,
        "confidence": float(resp.get("confidence") or 0.8),
        "rationale": (resp.get("classify_rationale") or "")[:500],
        "hub_id": resp.get("hub_id"),
        "strength": float(resp.get("strength") or 3.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-existing", action="store_true", default=True,
                    help="(default) /ingest/classified is idempotent; this only matters for the dry-run preview")
    args = ap.parse_args()

    secrets = load_secrets()
    ingest_token = secrets["INGEST_CLASSIFIED_TOKEN"]
    classify_token = secrets["LOCAL_AGENTS_TOKEN"]

    if not TAXONOMY_FILE.exists():
        sys.exit(f"missing taxonomy: {TAXONOMY_FILE}")
    taxonomy_yaml = TAXONOMY_FILE.read_text()

    skill_files = sorted(SKILLS_DIR.glob("*/SKILL.md"))
    only = os.environ.get("ONLY_SKILLS", "").strip()
    if only:
        wanted = {s.strip() for s in only.split(",") if s.strip()}
        skill_files = [f for f in skill_files if f.parent.name in wanted]
    if args.limit > 0:
        skill_files = skill_files[: args.limit]

    print(f"Found {len(skill_files)} SKILL.md files", flush=True)

    stats = {"ok": 0, "skipped": 0, "errors": 0}
    for i, sf in enumerate(skill_files, 1):
        skill_name = sf.parent.name
        # Resolve symlink target so we know the canonical source
        canonical = sf.resolve()
        try:
            text = canonical.read_text(encoding="utf-8")
        except Exception as e:
            print(f"  [{i}/{len(skill_files)}] {skill_name}: read failed: {e}", flush=True)
            stats["errors"] += 1
            continue

        meta, body_text = parse_frontmatter(text)
        title = f"Skill: {skill_name}"
        body = short_body(meta, body_text)
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

        if args.dry_run:
            print(f"  [{i}/{len(skill_files)}] {skill_name}")
            print(f"        title={title}")
            print(f"        body[{len(body)}c]={body[:120]}...")
            print(f"        hash={content_hash[:16]}  source={canonical}")
            stats["ok"] += 1
            continue

        cls = classify_skill(title, body, taxonomy_yaml, str(canonical), classify_token)

        payload = {
            "content_hash": content_hash,
            "title": title,
            "body": body,
            "primary_tag": cls["primary_tag"],
            "secondary_tags": cls["secondary_tags"],
            "hub_id": cls["hub_id"],
            "confidence": cls["confidence"],
            "strength": cls["strength"],
            "rationale": cls["rationale"],
            "source_path": str(canonical),
            "source_type": "claude_skill",
            "run_id": "skills_ingester_2026_05_17",
            "metadata": {
                "source_path": str(canonical),
                "source_type": "claude_skill",
                "skill_name": skill_name,
                "frontmatter_name": meta.get("name", ""),
                "frontmatter_description": meta.get("description", ""),
                "full_body": text,
            },
        }

        try:
            resp = http_json(INGEST_URL, payload, ingest_token)
        except Exception as e:
            print(f"  [{i}/{len(skill_files)}] {skill_name}: ingest failed: {e}", flush=True)
            stats["errors"] += 1
            continue

        if resp.get("skipped_reason") == "exists":
            stats["skipped"] += 1
            status = "skip"
        elif resp.get("written"):
            stats["ok"] += 1
            status = "ok"
        else:
            stats["errors"] += 1
            status = "fail"
        print(f"  [{i}/{len(skill_files)}] {skill_name}: {status} tag={cls['primary_tag']} hub={cls['hub_id']}", flush=True)

    print(f"\nDONE: {stats}", flush=True)


if __name__ == "__main__":
    main()
