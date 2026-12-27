#!/usr/bin/env python3
"""Ingest MCP servers + their tools as two-tier notes.

Source of truth:
- Parent MCP notes: enumerated via `claude mcp list` (the actual connected set).
- Child tool notes: enumerated via JSON-RPC tools/list for HTTP MCPs; for
  stdio MCPs we read from a curated catalog file (~/.config/neural-vault/mcp_tool_catalog.json)
  if present, else skip with a warning. Tool descriptions come from the
  tools/list response.

Two-tier shape:
- Parent note body: short MCP description (URL + transport + tool count)
- Parent metadata.full_body: full registry block + tool list

- Child tool body: tool description trimmed to ~350 chars
- Child metadata.full_body: full tool JSON-RPC schema
- Child metadata.parent_id: id of parent MCP note

Classification: routes each note through local-agents vault.classify.

Usage:
    python3 scripts/ingest_mcps.py [--limit N] [--dry-run] [--parents-only]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import ssl
import subprocess
import sys
import time
from pathlib import Path
from urllib import request as urlreq, error as urlerr

SECRETS_FILE = Path(os.environ.get("VAULT_SECRETS_PATH", "~/.config/neural-vault/classify.env")).expanduser()
TAXONOMY_FILE = Path(__file__).resolve().parent.parent / "docs" / "taxonomy.yaml"
CLASSIFY_URL = os.environ.get("VAULT_CLASSIFY_URL", "http://localhost:8100/agents/v1/vault/classify")
INGEST_URL = "http://localhost:8100/ingest/classified"

BODY_MAX_CHARS = 350
REQUEST_TIMEOUT = 120
RETRY_ATTEMPTS = 3
RUN_ID = "mcps_ingester_2026_05_17"


def load_secrets() -> dict[str, str]:
    if not SECRETS_FILE.exists():
        sys.exit(f"missing {SECRETS_FILE}")
    out: dict[str, str] = {}
    for line in SECRETS_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    for needed in ("INGEST_CLASSIFIED_TOKEN", "LOCAL_AGENTS_TOKEN"):
        if not out.get(needed):
            sys.exit(f"missing {needed}")
    return out


def http_json(url: str, payload: dict, token: str, timeout: int = REQUEST_TIMEOUT) -> dict:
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
            with urlreq.urlopen(req, timeout=timeout, context=ctx) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except urlerr.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            last_err = RuntimeError(f"HTTP {e.code}: {err_body[:200]}")
            if e.code in (400, 401, 403, 422):
                raise last_err
        except (urlerr.URLError, TimeoutError, OSError) as e:
            last_err = e
        if attempt < RETRY_ATTEMPTS:
            time.sleep(2 ** attempt)
    raise last_err if last_err else RuntimeError("unknown failure")


_SECRET_QS_KEYS = re.compile(r"(?i)(token|secret|key|password|bearer|auth|credential|api_key|apikey)")


def redact_target(target: str) -> str:
    """Strip secrets from URLs (query string params with token/secret/etc)."""
    if not target.startswith(("http://", "https://")):
        return target
    if "?" not in target:
        return target
    base, qs = target.split("?", 1)
    parts = []
    for kv in qs.split("&"):
        if "=" in kv:
            k, _v = kv.split("=", 1)
            if _SECRET_QS_KEYS.search(k):
                parts.append(f"{k}=<REDACTED>")
            else:
                parts.append(kv)
        else:
            parts.append(kv)
    return f"{base}?{'&'.join(parts)}"


def list_mcps() -> list[dict]:
    """Parse `claude mcp list` into structured rows."""
    result = subprocess.run(["claude", "mcp", "list"], capture_output=True, text=True, timeout=60)
    rows: list[dict] = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line or "Checking MCP" in line:
            continue
        # Format: "<name>: <command_or_url> - <status>"
        m = re.match(r"^(.+?):\s+(.+?)\s+-\s+(.+)$", line)
        if not m:
            continue
        name = m.group(1).strip()
        target = redact_target(m.group(2).strip())
        status = m.group(3).strip()
        transport = "http" if target.startswith(("http://", "https://")) else "stdio"
        rows.append({
            "name": name,
            "target": target,
            "status": status,
            "transport": transport,
            "connected": "Connected" in status,
        })
    return rows


def slugify(s: str, max_len: int = 60) -> str:
    s = re.sub(r"[^\w\s-]", "", s.lower())
    s = re.sub(r"[\s_-]+", "_", s).strip("_")
    return (s or "untitled")[:max_len]


def classify(title: str, body: str, taxonomy_yaml: str, source: str, source_type: str, token: str) -> dict:
    content = f"# {title}\n\n{body}"
    payload = {
        "content": content,
        "taxonomy_yaml": taxonomy_yaml,
        "source_type": source_type,
        "source_url": source,
    }
    try:
        resp = http_json(CLASSIFY_URL, payload, token)
    except Exception as e:
        return _fallback_classification(f"classifier_failed: {e}")
    if resp.get("error"):
        return _fallback_classification(f"classifier_error: {resp['error']}")
    primary = (resp.get("primary_tag") or "subject:tool").strip()
    if ":" not in primary:
        primary = f"subject:{primary}"
    secondary = resp.get("secondary_tags") or []
    if "origin:mcp" not in secondary:
        secondary = list(secondary) + ["origin:mcp"]
    return {
        "primary_tag": primary,
        "secondary_tags": secondary,
        "confidence": float(resp.get("confidence") or 0.8),
        "rationale": (resp.get("classify_rationale") or "")[:500],
        "hub_id": resp.get("hub_id"),
        "strength": float(resp.get("strength") or 3.0),
    }


def _fallback_classification(reason: str) -> dict:
    return {
        "primary_tag": "subject:tool",
        "secondary_tags": ["origin:mcp"],
        "confidence": 0.0,
        "rationale": reason[:300],
        "hub_id": None,
        "strength": 3.0,
    }


def ingest_note(payload: dict, token: str) -> dict:
    return http_json(INGEST_URL, payload, token)


def build_parent_note(mcp: dict, tools: list[dict] | None) -> tuple[str, str, dict, str]:
    """Returns (title, body, metadata, content_hash)."""
    tool_count = len(tools) if tools else 0
    name = mcp["name"]
    title = f"MCP: {name}"

    summary_lines = [
        f"MCP server. Transport: {mcp['transport']}. Status: {mcp['status']}.",
        f"Endpoint: {mcp['target']}",
        f"Tool count: {tool_count}" if tool_count else "Tool listing not enumerated (stdio or fetch failed).",
    ]
    full_body_parts = [
        f"# {title}",
        "",
        *summary_lines,
        "",
    ]
    if tools:
        full_body_parts.append("## Tools")
        full_body_parts.append("")
        for t in tools:
            tname = t.get("name", "?")
            desc = (t.get("description") or "").strip().splitlines()[0:1]
            desc_line = desc[0] if desc else ""
            full_body_parts.append(f"- **{tname}** — {desc_line[:200]}")
        full_body_parts.append("")
    full_body = "\n".join(full_body_parts).strip()

    body = re.sub(r"\s+", " ", " ".join(summary_lines)).strip()
    if len(body) > BODY_MAX_CHARS:
        body = body[:BODY_MAX_CHARS - 1].rstrip() + "…"

    content_hash = hashlib.sha256(full_body.encode("utf-8")).hexdigest()

    metadata = {
        "source_type": "mcp_server",
        "source_path": mcp["target"],
        "mcp_name": name,
        "mcp_transport": mcp["transport"],
        "mcp_status": mcp["status"],
        "tool_count": tool_count,
        "full_body": full_body,
    }
    return title, body, metadata, content_hash


def build_tool_note(parent_id: str, mcp_name: str, tool: dict) -> tuple[str, str, dict, str]:
    tname = tool.get("name", "unknown")
    desc = (tool.get("description") or "").strip()
    schema = tool.get("inputSchema") or tool.get("parameters") or {}
    title = f"MCP tool: {mcp_name}.{tname}"
    body = re.sub(r"\s+", " ", desc).strip()
    if len(body) > BODY_MAX_CHARS:
        body = body[:BODY_MAX_CHARS - 1].rstrip() + "…"
    if not body:
        body = f"Tool exposed by MCP server {mcp_name}."

    full_body = (
        f"# {title}\n\n"
        f"**Parent MCP**: {mcp_name}\n\n"
        f"## Description\n\n{desc or '(none provided)'}\n\n"
        f"## Input schema\n\n```json\n{json.dumps(schema, indent=2)[:8000]}\n```"
    )
    content_hash = hashlib.sha256(full_body.encode("utf-8")).hexdigest()

    metadata = {
        "source_type": "mcp_tool",
        "mcp_name": mcp_name,
        "tool_name": tname,
        "parent_id": parent_id,
        "full_body": full_body,
    }
    return title, body, metadata, content_hash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--parents-only", action="store_true",
                    help="Skip child tool notes (parents only)")
    ap.add_argument("--tools-catalog", default=str(Path.home() / ".config" / "neural-vault" / "mcp_tool_catalog.json"),
                    help="JSON file mapping mcp_name -> [{name, description, inputSchema}, ...]")
    args = ap.parse_args()

    secrets = load_secrets()
    ingest_token = secrets["INGEST_CLASSIFIED_TOKEN"]
    classify_token = secrets["LOCAL_AGENTS_TOKEN"]
    taxonomy_yaml = TAXONOMY_FILE.read_text()

    catalog: dict[str, list[dict]] = {}
    cat_path = Path(args.tools_catalog)
    if cat_path.exists():
        try:
            catalog = json.loads(cat_path.read_text())
            print(f"Loaded tool catalog with {len(catalog)} MCPs from {cat_path}")
        except Exception as e:
            print(f"WARN: failed to parse {cat_path}: {e}")

    mcps = list_mcps()
    if args.limit > 0:
        mcps = mcps[: args.limit]
    print(f"Found {len(mcps)} MCP servers (via `claude mcp list`)", flush=True)

    parent_stats = {"ok": 0, "skipped": 0, "errors": 0}
    child_stats = {"ok": 0, "skipped": 0, "errors": 0}

    for i, mcp in enumerate(mcps, 1):
        name = mcp["name"]
        tools = catalog.get(name) or catalog.get(name.replace(":", "_")) or []
        title, body, metadata, content_hash = build_parent_note(mcp, tools)

        if args.dry_run:
            print(f"  [{i}/{len(mcps)}] PARENT {name}")
            print(f"        title={title}")
            print(f"        body={body[:120]}...")
            print(f"        tools={len(tools)}")
            parent_stats["ok"] += 1
            continue

        # Classify against the richer full_body so the model has signal beyond
        # "this is an MCP server". The note body persisted in search stays short.
        cls = classify(title, metadata["full_body"], taxonomy_yaml, mcp["target"], "mcp_server", classify_token)
        parent_payload = {
            "content_hash": content_hash,
            "title": title,
            "body": body,
            "primary_tag": cls["primary_tag"],
            "secondary_tags": cls["secondary_tags"],
            "hub_id": cls["hub_id"],
            "confidence": cls["confidence"],
            "strength": cls["strength"],
            "rationale": cls["rationale"],
            "source_path": mcp["target"],
            "source_type": "mcp_server",
            "run_id": RUN_ID,
            "metadata": metadata,
        }
        try:
            resp = ingest_note(parent_payload, ingest_token)
        except Exception as e:
            print(f"  [{i}/{len(mcps)}] PARENT {name}: ingest failed: {e}")
            parent_stats["errors"] += 1
            continue

        parent_note_id = resp.get("note_id")
        status = "skip" if resp.get("skipped_reason") == "exists" else ("ok" if resp.get("written") else "fail")
        parent_stats[{"skip": "skipped", "ok": "ok", "fail": "errors"}[status]] += 1
        print(f"  [{i}/{len(mcps)}] PARENT {name}: {status} id={parent_note_id} tag={cls['primary_tag']}", flush=True)

        if args.parents_only or not tools:
            continue

        for j, tool in enumerate(tools, 1):
            ct_title, ct_body, ct_meta, ct_hash = build_tool_note(parent_note_id, name, tool)
            ct_cls = classify(ct_title, ct_body, taxonomy_yaml, mcp["target"], "mcp_tool", classify_token)
            ct_payload = {
                "content_hash": ct_hash,
                "title": ct_title,
                "body": ct_body,
                "primary_tag": ct_cls["primary_tag"],
                "secondary_tags": list(set(ct_cls["secondary_tags"] + [f"mcp:{name}"])),
                "hub_id": ct_cls["hub_id"],
                "confidence": ct_cls["confidence"],
                "strength": ct_cls["strength"],
                "rationale": ct_cls["rationale"],
                "source_path": f"{mcp['target']}#{tool.get('name','')}",
                "source_type": "mcp_tool",
                "run_id": RUN_ID,
                "metadata": ct_meta,
            }
            try:
                cr = ingest_note(ct_payload, ingest_token)
            except Exception as e:
                print(f"        TOOL {tool.get('name')}: ingest failed: {e}")
                child_stats["errors"] += 1
                continue
            cstatus = "skip" if cr.get("skipped_reason") == "exists" else ("ok" if cr.get("written") else "fail")
            child_stats[{"skip": "skipped", "ok": "ok", "fail": "errors"}[cstatus]] += 1
            if cstatus != "ok" or j <= 3 or j == len(tools):
                print(f"        TOOL [{j}/{len(tools)}] {tool.get('name')}: {cstatus}")

    print(f"\nPARENTS: {parent_stats}")
    print(f"CHILDREN: {child_stats}")


if __name__ == "__main__":
    main()
