#!/usr/bin/env python3
"""Build ~/.config/neural-vault/mcp_tool_catalog.json by handshaking authenticatable MCPs.

For each MCP with a bearer/auth header visible via `claude mcp get`, performs
the MCP streamable-http handshake (initialize → notifications/initialized →
tools/list) and writes the result to the catalog file consumed by
ingest_mcps.py.

Supply server names as arguments. Hosted OAuth servers may
use OAuth tokens not in user config — they require browser flow and are out
of scope for this script.

Token handling: parses tokens out of `claude mcp get` output, NEVER echos
them, NEVER writes them to the catalog (catalog has tool names + schemas
only).
"""
from __future__ import annotations

import json
import re
import ssl
import subprocess
import sys
from pathlib import Path
from urllib import request as urlreq, error as urlerr

CATALOG_FILE = Path.home() / ".config" / "neural-vault" / "mcp_tool_catalog.json"


def get_mcp_config(name: str) -> dict | None:
    """Run `claude mcp get <name>` and parse URL + headers."""
    try:
        result = subprocess.run(
            ["claude", "mcp", "get", name],
            capture_output=True, text=True, timeout=30,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    url = None
    headers: dict[str, str] = {}
    in_headers = False
    for line in result.stdout.splitlines():
        line = line.rstrip()
        m = re.match(r"^\s+URL:\s+(.+)$", line)
        if m:
            url = m.group(1).strip()
        if re.match(r"^\s+Headers:\s*$", line):
            in_headers = True
            continue
        if in_headers:
            hm = re.match(r"^\s+([A-Za-z0-9_-]+):\s+(.+)$", line)
            if hm:
                headers[hm.group(1)] = hm.group(2).strip()
            else:
                in_headers = False
    if not url:
        return None
    return {"url": url, "headers": headers}


def mcp_handshake(url: str, headers: dict[str, str]) -> list[dict] | None:
    """Initialize MCP session, then call tools/list. Returns list of tools."""
    base_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    base_headers.update(headers)
    ctx = ssl.create_default_context()

    def post(body: dict, extra_headers: dict | None = None, expect_response: bool = True):
        h = dict(base_headers)
        if extra_headers:
            h.update(extra_headers)
        data = json.dumps(body).encode("utf-8")
        req = urlreq.Request(url, data=data, headers=h, method="POST")
        with urlreq.urlopen(req, timeout=30, context=ctx) as resp:
            resp_headers = dict(resp.headers.items())
            raw = resp.read().decode("utf-8")
        if not expect_response:
            return resp_headers, None
        # SSE-formatted responses prefix data with "data: "
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("data: "):
                line = line[6:]
            if line.startswith("{"):
                try:
                    return resp_headers, json.loads(line)
                except json.JSONDecodeError:
                    continue
        return resp_headers, None

    # 1. initialize
    init_body = {
        "jsonrpc": "2.0",
        "method": "initialize",
        "id": 1,
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "build_mcp_tool_catalog", "version": "1.0"},
        },
    }
    resp_headers, init_resp = post(init_body)
    session_id = resp_headers.get("mcp-session-id") or resp_headers.get("Mcp-Session-Id")
    if not session_id:
        return None
    sid_header = {"mcp-session-id": session_id}

    # 2. notifications/initialized (no id, no response)
    try:
        post({"jsonrpc": "2.0", "method": "notifications/initialized"},
             sid_header, expect_response=False)
    except urlerr.HTTPError:
        pass  # some servers return 202

    # 3. tools/list
    _h, tools_resp = post({"jsonrpc": "2.0", "method": "tools/list", "id": 2}, sid_header)
    if not tools_resp:
        return None
    return tools_resp.get("result", {}).get("tools", [])


def main():
    catalog: dict[str, list[dict]] = {}
    if CATALOG_FILE.exists():
        try:
            catalog = json.loads(CATALOG_FILE.read_text())
        except Exception:
            catalog = {}

    if len(sys.argv) < 2:
        sys.exit("usage: build_mcp_tool_catalog.py SERVER_NAME [SERVER_NAME ...]")
    for name in sys.argv[1:]:
        cfg = get_mcp_config(name)
        if not cfg:
            print(f"  [{name}] no config found, skipping")
            continue
        print(f"  [{name}] reading tool metadata...", end=" ", flush=True)
        try:
            tools = mcp_handshake(cfg["url"], cfg["headers"])
        except Exception as e:
            print(f"FAILED: {type(e).__name__}")
            continue
        if not tools:
            print("no tools returned")
            continue
        # Strip any potentially sensitive fields (we only store name/desc/schema)
        clean = []
        for t in tools:
            clean.append({
                "name": t.get("name"),
                "description": t.get("description", ""),
                "inputSchema": t.get("inputSchema", {}),
            })
        catalog[name] = clean
        print(f"{len(clean)} tools")

    CATALOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    CATALOG_FILE.write_text(json.dumps(catalog, indent=2))
    print(f"\nWrote catalog to {CATALOG_FILE} ({len(catalog)} MCPs)")


if __name__ == "__main__":
    main()
