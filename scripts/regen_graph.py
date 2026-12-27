#!/usr/bin/env python3
"""Regenerate graph.json from brain.db, including personality nodes."""

import json
import sqlite3
from datetime import datetime, timezone
from collections import defaultdict

DB = "/data/neural-vault/brain.db"
OUT = "/data/public/graph.json"
OUT_VIEWER = "/data/neural-vault/viewer/graph.json"


def note_rows(cursor):
    """Rows that graph.json may include. A retracted note is not a row."""
    try:
        cursor.execute(
            "SELECT id, title, category, tags, strength, updated_at FROM notes "
            "WHERE retracted_at IS NULL"
        )
    except Exception as exc:
        if "retracted_at" not in str(exc).lower():
            raise
        cursor.execute(
            "SELECT id, title, category, tags, strength, updated_at FROM notes"
        )
    return cursor.fetchall()


def main():
    conn = sqlite3.connect(DB)
    c = conn.cursor()

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    seven_days_ago = datetime.now(timezone.utc).strftime("%Y-%m-%dT00:00:00")

    nodes = []
    edges = []
    node_ids = set()
    category_counts = defaultdict(int)
    strengths = []

    # 1. Load all notes as nodes — set last_useful from updated_at for recent notes
    for nid, title, category, tags_json, strength, updated_at in note_rows(c):
        try:
            tags = json.loads(tags_json) if tags_json else []
        except (json.JSONDecodeError, TypeError):
            tags = []

        # Set last_useful for notes updated in the last 7 days
        last_useful = ""
        if updated_at and updated_at >= seven_days_ago:
            last_useful = updated_at[:10]  # just the date part

        node = {
            "id": nid,
            "label": title or nid,
            "type": category or "unknown",
            "strength": strength or 5,
            "tags": tags,
            "last_useful": last_useful,
            "loaded_count": 0,
            "useful_count": 0,
            "connections": 0,
        }
        nodes.append(node)
        node_ids.add(nid)
        category_counts[category or "unknown"] += 1
        strengths.append(strength or 5)

    # 2. Load personality facets as nodes — always active, set last_useful to today
    c.execute("SELECT id, domain, key, value, confidence FROM personality")
    for pid, domain, key, value, confidence in c.fetchall():
        full_id = "personality:" + pid
        label = "%s / %s" % (domain, key.replace("_", " "))
        node = {
            "id": full_id,
            "label": label,
            "type": "personality",
            "strength": 8,  # personality nodes are important
            "tags": [domain, key],
            "last_useful": today,  # personality is always active
            "loaded_count": 0,
            "useful_count": 0,
            "connections": 0,
        }
        nodes.append(node)
        node_ids.add(full_id)
        category_counts["personality"] += 1
        strengths.append(8)

    # 2b. Load toolbox items — use last_used if set
    c.execute("SELECT id, name, category, last_used FROM toolbox")
    for tid, name, cat, last_used in c.fetchall():
        full_id = "toolbox:" + tid
        last_useful = ""
        if last_used:
            last_useful = last_used[:10]
        node = {
            "id": full_id,
            "label": name or tid,
            "type": "tools",
            "strength": 6,
            "tags": [cat] if cat else [],
            "last_useful": last_useful,
            "loaded_count": 0,
            "useful_count": 0,
            "connections": 0,
        }
        nodes.append(node)
        node_ids.add(full_id)
        category_counts["tools"] = category_counts.get("tools", 0) + 1
        strengths.append(6)

    # 3. Load all links as edges
    c.execute("SELECT source_id, target_id, base_strength FROM links")
    raw_edges = []
    for src, tgt, strength in c.fetchall():
        if src in node_ids and tgt in node_ids:
            raw_edges.append({"source": src, "target": tgt, "weight": strength or 0.5})

    # Deduplicate edges (A->B and B->A count as one)
    seen = set()
    for e in raw_edges:
        key = tuple(sorted([e["source"], e["target"]]))
        if key not in seen:
            seen.add(key)
            edges.append(e)

    # Compute degree for each node
    degree = defaultdict(int)
    for e in edges:
        degree[e["source"]] += 1
        degree[e["target"]] += 1

    for node in nodes:
        node["connections"] = degree.get(node["id"], 0)

    # Top hubs
    top_hubs = sorted(degree.items(), key=lambda x: x[1], reverse=True)[:10]
    hub_list = [{"id": h[0], "connections": h[1]} for h in top_hubs]

    avg_strength = sum(strengths) / len(strengths) if strengths else 0

    graph = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "meta": {
            "total_notes": len(nodes),
            "total_links": len(edges),
            "avg_strength": round(avg_strength, 2),
            "hubs": hub_list,
            "categories": dict(category_counts),
        },
        "nodes": nodes,
        "edges": edges,
    }

    data = json.dumps(graph, indent=2, ensure_ascii=False)

    with open(OUT, "w", encoding="utf-8") as f:
        f.write(data)
    print("Wrote %s" % OUT)

    with open(OUT_VIEWER, "w", encoding="utf-8") as f:
        f.write(data)
    print("Wrote %s" % OUT_VIEWER)

    # Count nodes with last_useful set
    last_useful_count = sum(1 for n in nodes if n.get("last_useful"))

    print("\n=== Graph Stats ===")
    print("  Nodes: %d" % len(nodes))
    print("  Edges: %d" % len(edges))
    print("  Nodes with last_useful: %d" % last_useful_count)
    print("  Personality nodes: %d" % category_counts.get("personality", 0))
    print("  Categories: %s" % dict(category_counts))
    print("  Top hubs:")
    for h in hub_list[:5]:
        print("    %s: %d connections" % (h["id"], h["connections"]))


if __name__ == "__main__":
    main()
