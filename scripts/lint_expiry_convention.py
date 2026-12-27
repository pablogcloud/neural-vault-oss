#!/usr/bin/env python3
"""Client-side lint check for the provenance/source_url/valid_until convention
documented in AGENTS.md.

Why client-side: the brain's own /lint/run (brain/api/lint.py) only checks
orphans/stale/duplicates/missing-links. Adding a real convention check there
means writing to brain/models.py + brain/api/lint.py, which is out of scope
here (server code) — see AGENTS.md "Known gaps" and task 8. This script is
the stopgap: read-only, hits the same HTTP API the `vault` CLI uses, and
reports coverage so someone can eyeball drift before task 8 wires up a real
server-side gate.

Since there's no GET-all-notes endpoint, this samples via
/memory/notes-by-category across a fixed category list (same one `vault
read` falls back to) rather than walking the whole vault — a full sweep
would need pagination across every category, which /memory/notes-by-category
doesn't enumerate on its own (another documented gap).

Usage:
  python3 scripts/lint_expiry_convention.py [--categories subject,industry,practice] [--sample 200]
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

CONFIG_PATH = Path.home() / ".config" / "neural-vault" / "config.json"
DEFAULT_CATEGORIES = ["subject", "industry", "practice", "type", "general", "unclassified"]


def load_config() -> dict:
    cfg = json.loads(CONFIG_PATH.read_text())
    if not cfg.get("base_url") or not cfg.get("token"):
        raise SystemExit(f"{CONFIG_PATH} missing base_url/token")
    return cfg


def fetch_category(cfg: dict, category: str, limit: int) -> dict:
    url = f"{cfg['base_url'].rstrip('/')}/memory/notes-by-category?category={category}&limit={limit}&offset=0"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {cfg['token']}"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--categories", default=",".join(DEFAULT_CATEGORIES))
    parser.add_argument("--sample", type=int, default=200, help="notes per category to sample")
    args = parser.parse_args()

    cfg = load_config()
    categories = [c.strip() for c in args.categories.split(",") if c.strip()]

    print(f"{'category':<14} {'sampled':>8} {'has_provenance':>15} {'has_valid_until':>16}")
    totals = {"sampled": 0, "provenance": 0, "valid_until": 0}
    for cat in categories:
        try:
            page = fetch_category(cfg, cat, args.sample)
        except Exception as e:
            print(f"{cat:<14} ERROR: {e}")
            continue
        notes = page.get("notes", [])
        has_prov = 0
        has_valid = 0
        for n in notes:
            tags = n.get("tags") or "[]"
            if isinstance(tags, str):
                try:
                    tags = json.loads(tags)
                except json.JSONDecodeError:
                    tags = []
            tag_str = " ".join(tags)
            if "provenance:" in tag_str:
                has_prov += 1
            if "valid_until:" in tag_str:
                has_valid += 1
        print(f"{cat:<14} {len(notes):>8} {has_prov:>15} {has_valid:>16}  (of {page.get('total', '?')} total in category)")
        totals["sampled"] += len(notes)
        totals["provenance"] += has_prov
        totals["valid_until"] += has_valid

    print()
    if totals["sampled"]:
        print(f"Sampled {totals['sampled']} notes across {len(categories)} categories: "
              f"{totals['provenance']} carry a provenance: tag, {totals['valid_until']} carry a valid_until: tag.")
        print("Low numbers are EXPECTED for pre-AGENTS.md content — this convention only "
              "started 2026-07-04. Use this to watch adoption trend over time, not as a hard gate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
