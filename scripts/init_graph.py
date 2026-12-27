#!/usr/bin/env python3
"""Generate graph.json from all vault notes — nodes from frontmatter, edges from wikilinks."""

import json
import os
import re
import yaml
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict

ROOT = Path(os.environ.get("VAULT_DIR", "~/.neural-vault")).expanduser()
VAULT_DIR = ROOT / "notes"
STATE_DIR = ROOT / ".state"


def parse_frontmatter(content: str) -> dict:
    """Extract YAML frontmatter from markdown."""
    match = re.match(r'^---\s*\n(.*?)\n---\s*\n', content, re.DOTALL)
    if match:
        try:
            return yaml.safe_load(match.group(1)) or {}
        except yaml.YAMLError:
            return {}
    return {}


def extract_wikilinks(content: str) -> list[str]:
    """Find all [[wikilink]] targets in content."""
    return re.findall(r'\[\[([^\]]+)\]\]', content)


def build_graph():
    """Scan all vault notes, build node/edge graph, write graph.json."""
    nodes = []
    edges = []
    node_ids = set()
    hub_counts = defaultdict(int)
    strengths = []

    # Walk all notes
    for root, _dirs, files in os.walk(VAULT_DIR):
        for fname in sorted(files):
            if not fname.endswith(".md"):
                continue
            filepath = Path(root) / fname
            content = filepath.read_text(encoding="utf-8")
            fm = parse_frontmatter(content)

            stem = fname.replace(".md", "")
            title = fm.get("title", stem)
            category = fm.get("category", "unknown")
            strength = fm.get("strength", 5)
            tags = fm.get("tags", [])
            last_useful = fm.get("last_useful", "")

            node = {
                "id": stem,
                "label": title,
                "type": category,
                "strength": strength,
                "tags": tags,
                "last_useful": str(last_useful) if last_useful else "",
            }
            nodes.append(node)
            node_ids.add(stem)
            strengths.append(strength)

            # Extract edges from wikilinks
            links = extract_wikilinks(content)
            for target in links:
                edges.append({"source": stem, "target": target, "weight": 1})
                hub_counts[stem] += 1
                hub_counts[target] += 1

    # Filter edges to only those where both source and target exist
    valid_edges = [e for e in edges if e["source"] in node_ids and e["target"] in node_ids]

    # Compute hubs (top 10 by connection count)
    top_hubs = sorted(hub_counts.items(), key=lambda x: x[1], reverse=True)[:10]
    hub_list = [{"id": h[0], "connections": h[1]} for h in top_hubs]

    avg_strength = sum(strengths) / len(strengths) if strengths else 0

    graph = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "meta": {
            "total_notes": len(nodes),
            "total_links": len(valid_edges),
            "avg_strength": round(avg_strength, 2),
            "hubs": hub_list,
        },
        "nodes": nodes,
        "edges": valid_edges,
    }

    # Write
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = STATE_DIR / "graph.json"
    out_path.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nGraph exported to {out_path}")
    print(f"  Nodes: {graph['meta']['total_notes']}")
    print(f"  Edges: {graph['meta']['total_links']}")
    print(f"  Avg strength: {graph['meta']['avg_strength']}")
    print(f"  Top hubs:")
    for h in hub_list[:5]:
        print(f"    {h['id']}: {h['connections']} connections")


if __name__ == "__main__":
    build_graph()
