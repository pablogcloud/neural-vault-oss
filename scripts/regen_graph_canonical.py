#!/usr/bin/env python3
"""CANONICAL graph.json generator for Neural Vault viewer.

ALWAYS use this script to regenerate the viewer graph. Never write
ad-hoc graph export code -- it will miss fields the viewer requires.

Viewer v1 expects:
  - nodes[].type (NOT category)
  - nodes[].label (NOT title)
  - nodes[].strength, .connections, .last_useful, .tags
  - meta.categories (dict of type -> count)
  - meta.total_notes, meta.total_links

Viewer v2 (2026-07, schema_version=2) additionally emits a server-side
precomputed 3D layout plus freshness / expiry / toolbox-heat fields. Every
addition is backward compatible -- the v1 viewer ignores unknown fields.
  meta gains:        generated_at, layout, layout_engine, schema_version,
                     has_toolbox_nodes
  every node gains:  x, y, z (deterministic 3D coords), created, valid_until
  toolbox nodes add: use_count

The NumPy layout uses sampled repulsion to bound the work for large graphs.
It avoids running a Python loop for every pair of nodes.
Determinism comes from a fixed seed plus hash-derived initial positions, which
anchor each note's identity so the mental map persists across hourly regens.
"""
import hashlib
import json
import math
import os
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from brain.utils.facets import is_behavioural_facet  # noqa: E402

# P14: scale knobs. Defaults reproduce the pre-P14 behaviour so existing
# callers see no change. Env-var overrides let the operator (or the link
# worker that shells out to this script) bound output as the vault grows.
#
#   GRAPH_MIN_CONN_COUNT   minimum connections to keep a generic note (was 2)
#   GRAPH_MIN_STRENGTH     fallback minimum strength for low-degree notes (was 5)
#   GRAPH_MAX_NODES        hard cap on total node count (0 = unbounded)
#
# When MAX_NODES is set and exceeded, low-priority categories drop off
# first; pinned categories (clusters/guards/personality) always survive.
MIN_CONN_COUNT = int(os.environ.get("GRAPH_MIN_CONN_COUNT", "2"))
MIN_STRENGTH = float(os.environ.get("GRAPH_MIN_STRENGTH", "5"))
MAX_NODES = int(os.environ.get("GRAPH_MAX_NODES", "0"))

# Pinned categories never drop, regardless of degree/strength.
_PINNED_CATEGORIES = ("clusters", "guards", "personality")

# v2 layout / schema knobs.
SCHEMA_VERSION = 2
LAYOUT_SEED = int(os.environ.get("GRAPH_LAYOUT_SEED", "42"))
LAYOUT_ITERATIONS = int(os.environ.get("GRAPH_LAYOUT_ITERATIONS", "40"))
LAYOUT_SAMPLES = int(os.environ.get("GRAPH_LAYOUT_SAMPLES", "128"))
# The FR loop works at unit scale (k = 1/cbrt(n), coords land in ~[-3, 3]) but
# the viewer's camera, node radii, and label sprites are built for the legacy
# client-side world (~±500). Rendering unit-scale coords puts every node inside
# a 6-unit cube — one giant blob. Normalize the finished layout so the pooled
# per-axis RMS hits this target; relative structure is unchanged.
LAYOUT_TARGET_RMS = float(os.environ.get("GRAPH_LAYOUT_TARGET_RMS", "200"))
OUT_PATH = os.environ.get("GRAPH_OUT_PATH", "/data/public/graph.json")


def _default_read_fn(sql, params=()):
    """Lazily resolve brain.database.read_query.

    Kept lazy (rather than a module-level import) so the module imports cleanly
    under pytest without the brain package/DB present -- tests inject their own
    read_fn and never touch the real store.
    """
    try:
        from brain.database import read_query
    except ImportError:
        sys.path.insert(0, "/data/neural-vault")
        sys.path.insert(0, ".")
        from brain.database import read_query
    return read_query(sql, params)


def _hash_pos(node_id):
    """Deterministic 3D position in [-1, 1)^3 derived from the node id.

    Used both as the force layout's initial positions (identity anchoring for
    run-to-run stability) and as the standalone fallback if numpy is missing.
    """
    h = hashlib.sha1(node_id.encode("utf-8")).digest()
    return [int.from_bytes(h[4 * j:4 * j + 4], "big") / 2 ** 32 * 2 - 1
            for j in range(3)]


def compute_layout_3d(node_ids, edges, iterations=None, samples=None, seed=None):
    """Deterministic 3D force-directed layout.

    Returns (coords, engine) where coords maps node id -> (x, y, z) of rounded
    floats and engine names the algorithm actually used.
    """
    iterations = LAYOUT_ITERATIONS if iterations is None else iterations
    samples = LAYOUT_SAMPLES if samples is None else samples
    seed = LAYOUT_SEED if seed is None else seed

    # Canonical node order so the layout is a pure function of the node/edge
    # SET, not of DB row order. Without this, SQLite scan order flows into the
    # seeded index sampling below and coords would drift between regens.
    node_ids = sorted(node_ids)
    n = len(node_ids)
    if n == 0:
        return {}, "empty"

    try:
        import numpy as np
    except ImportError:
        # Degraded but contract-complete: every node still gets x/y/z —
        # world-scaled like the numpy path so the fallback isn't a blob either.
        raw = {nid: _hash_pos(nid) for nid in node_ids}
        rms = math.sqrt(
            sum(c * c for p in raw.values() for c in p) / (3 * len(raw)))
        s = LAYOUT_TARGET_RMS / rms if rms > 1e-9 else 1.0
        return ({nid: tuple(round(c * s, 2) for c in p)
                 for nid, p in raw.items()}, "hash-fallback")

    idx = {nid: i for i, nid in enumerate(node_ids)}
    pos = np.array([_hash_pos(nid) for nid in node_ids], dtype=float)
    pairs = [(idx[s], idx[t]) for s, t in edges if s in idx and t in idx]
    E = np.array(pairs, dtype=np.int64) if pairs else np.empty((0, 2), np.int64)
    src, dst = E[:, 0], E[:, 1]

    rng = np.random.default_rng(seed)
    k = 1.0 / np.cbrt(n)          # ideal edge length
    samples = max(1, min(samples, n))   # guard GRAPH_LAYOUT_SAMPLES=0 (div by zero)
    for it in range(iterations):
        disp = np.zeros((n, 3))
        # Repulsion from a deterministic random sample -- O(n*samples) instead
        # of the O(n^2) all-pairs that makes a full force layout too slow here.
        samp = rng.integers(0, n, size=(n, samples))
        delta = pos[:, None, :] - pos[samp]              # (n, samples, 3)
        d2 = (delta * delta).sum(-1) + 1e-9
        f = (k * k) / d2 * (n / samples)                 # unbias the subsample
        disp += (delta * f[:, :, None]).sum(1)
        # Attraction along edges -- O(E).
        if len(E):
            d = pos[src] - pos[dst]
            dl = np.sqrt((d * d).sum(-1)) + 1e-9
            contrib = d * (dl / k)[:, None]
            np.add.at(disp, src, -contrib)
            np.add.at(disp, dst, contrib)
        # Cool, step-limit, recenter.
        length = np.sqrt((disp * disp).sum(-1)) + 1e-9
        temp = 0.1 * (1.0 - it / iterations)
        pos += disp * (np.minimum(length, temp) / length)[:, None]
        pos -= pos.mean(0)

    # Rescale the unit-scale layout to the viewer's world (see LAYOUT_TARGET_RMS).
    rms = float(np.sqrt((pos * pos).mean()))
    if rms > 1e-9:
        pos *= LAYOUT_TARGET_RMS / rms

    coords = {nid: (round(float(pos[i, 0]), 2),
                    round(float(pos[i, 1]), 2),
                    round(float(pos[i, 2]), 2)) for nid, i in idx.items()}
    return coords, "numpy-stochastic-fr-3d"


def build_graph(read_fn):
    """Build the full graph dict (nodes + edges + v2 meta). No I/O."""
    recent = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()

    # P14: single aggregation join instead of a per-row correlated subquery.
    notes = read_fn("""
        SELECT n.id, n.title, n.category, n.strength, n.updated_at,
               n.created_at, n.valid_until,
               COALESCE(d.conn_count, 0) AS conn_count
        FROM notes n
        LEFT JOIN (
            SELECT id, SUM(c) AS conn_count FROM (
                SELECT source_id AS id, COUNT(*) AS c FROM links GROUP BY source_id
                UNION ALL
                SELECT target_id AS id, COUNT(*) AS c FROM links GROUP BY target_id
            ) GROUP BY id
        ) d ON d.id = n.id
        WHERE n.retracted_at IS NULL
    """)

    kept = []
    for n in notes:
        if n["category"] in _PINNED_CATEGORIES:
            kept.append(n)
        elif n["conn_count"] >= MIN_CONN_COUNT or (n["strength"] or 0) >= MIN_STRENGTH:
            kept.append(n)

    # P14: cap output if MAX_NODES is set (pinned-first, then degree/strength).
    if MAX_NODES > 0 and len(kept) > MAX_NODES:
        def _rank(n):
            pinned = 0 if n["category"] in _PINNED_CATEGORIES else 1
            return (pinned, -(n["conn_count"] or 0), -(n["strength"] or 0))
        kept.sort(key=_rank)
        kept = kept[:MAX_NODES]

    kept_ids = set(n["id"] for n in kept)
    cat_counts = Counter()
    nodes = []

    for n in kept:
        cat = n["category"]
        cat_counts[cat] += 1
        node = {
            "id": n["id"],
            "label": (n["title"] or n["id"])[:80],
            "type": cat,
            "strength": n["strength"] or 4.0,
            "connections": n["conn_count"],
            "created": (n["created_at"] or "")[:10] or None,
            "valid_until": (n["valid_until"][:10] if n["valid_until"] else None),
        }
        if n["updated_at"] and n["updated_at"] > recent:
            node["last_useful"] = n["updated_at"][:10]
        nodes.append(node)

    # Only behavioral facets belong in the graph. Session start uses
    # active_topic_* rows as recency signals.
    personality = read_fn(
        "SELECT id, domain, key, confidence, last_reinforced, first_seen FROM personality")
    for p in personality:
        if not is_behavioural_facet(p["domain"], p["key"]):
            continue
        pid = "personality:" + p["id"]
        kept_ids.add(pid)
        cat_counts["personality"] += 1
        nodes.append({
            "id": pid,
            "label": p["domain"] + "." + p["key"],
            "type": "personality",
            "strength": (p["confidence"] or 0.5) * 10,
            "last_useful": (p["last_reinforced"] or "")[:10],
            "created": (p["first_seen"] or "")[:10] or None,
            "valid_until": None,
        })

    # Toolbox nodes (procedural memory) -- these ARE graph nodes, type "skills",
    # and carry use_count for the viewer's toolbox-heat panel.
    toolbox = read_fn("SELECT id, name, use_count, last_used FROM toolbox")
    has_toolbox = bool(toolbox)
    for t in toolbox:
        tid = "toolbox:" + t["id"]
        kept_ids.add(tid)
        cat_counts["skills"] += 1
        node = {
            "id": tid,
            "label": (t["name"] or t["id"])[:40],
            "type": "skills",
            "strength": (t["use_count"] or 0) + 2,
            "connections": 0,
            "use_count": t["use_count"] or 0,
            "created": (t["last_used"][:10] if t["last_used"] else None),
            "valid_until": None,
        }
        if t["last_used"]:
            node["last_useful"] = t["last_used"][:10]
        nodes.append(node)

    # Edges (only between kept nodes). Carry `relation` so the viewer can
    # style edges by type (solution_to, derives_from, anchors, ...) and so the
    # semantic mining (e.g. solution_to) is visible in the exported graph.
    all_links = read_fn("SELECT source_id, target_id, relation FROM links")
    edges = [{"source": l["source_id"], "target": l["target_id"], "relation": l["relation"]}
             for l in all_links if l["source_id"] in kept_ids and l["target_id"] in kept_ids]

    # Precompute the 3D layout over the final node/edge set.
    node_ids = [nd["id"] for nd in nodes]
    coords, engine = compute_layout_3d(
        node_ids, [(e["source"], e["target"]) for e in edges])
    for nd in nodes:
        x, y, z = coords.get(nd["id"], (0.0, 0.0, 0.0))
        nd["x"], nd["y"], nd["z"] = x, y, z

    return {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_notes": len(nodes),
            "total_links": len(edges),
            "categories": dict(cat_counts),
            "relations": dict(Counter(e["relation"] for e in edges)),
            "layout": "precomputed",
            "layout_engine": engine,
            "schema_version": SCHEMA_VERSION,
            "has_toolbox_nodes": has_toolbox,
        },
        "nodes": nodes,
        "edges": edges,
    }


def _note_ids(graph):
    ids = []
    for node in graph.get("nodes") or []:
        node_id = node.get("id") if isinstance(node, dict) else None
        if not isinstance(node_id, str):
            continue
        if node_id.startswith("toolbox:") or node_id.startswith("personality:"):
            continue
        ids.append(node_id)
    return ids


def _without_ids(graph, drop):
    """Return a graph that does not contain drop. Meta counts follow the nodes."""
    if not drop:
        return graph
    nodes = [node for node in graph.get("nodes") or [] if node.get("id") not in drop]
    edges = [
        edge for edge in graph.get("edges") or []
        if edge.get("source") not in drop and edge.get("target") not in drop
    ]
    meta = dict(graph.get("meta") or {})
    meta["total_notes"] = len(nodes)
    meta["total_links"] = len(edges)
    meta["categories"] = dict(Counter(node.get("type") for node in nodes))
    return {"meta": meta, "nodes": nodes, "edges": edges}


def _visible_note_ids(execute, ids):
    """Ids that are still live. execute(sql, params) returns rows with an id."""
    visible = set()
    for start in range(0, len(ids), 400):
        chunk = ids[start:start + 400]
        placeholders = ",".join("?" for _ in chunk)
        rows = execute(
            f"SELECT id FROM notes WHERE retracted_at IS NULL AND id IN ({placeholders})",
            tuple(chunk),
        )
        for row in rows:
            if isinstance(row, dict):
                visible.add(row.get("id"))
            elif hasattr(row, "keys"):
                visible.add(row["id"])
            else:
                visible.add(row[0])
    return visible


def _atomic_write(graph, out_path):
    """Replace out_path in one syscall. A crash must not leave a partial file."""
    out_dir = os.path.dirname(out_path) or "."
    fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=".graph.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(graph, handle)
        os.chmod(tmp, 0o644)
        os.replace(tmp, out_path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _publish_under_lock(graph, out_path):
    """Re-read tombstones under the retract write lock, then replace the file.

    An export that read notes before retract must not put those nodes back
    after retract has committed. The file replace happens before the lock
    is released, so retract cannot land between the check and the replace.
    """
    from brain.database import transaction

    note_ids = _note_ids(graph)
    with transaction(immediate=True) as conn:
        def execute(sql, params=()):
            return conn.execute(sql, params).fetchall()

        if note_ids:
            visible = _visible_note_ids(execute, note_ids)
            drop = {note_id for note_id in note_ids if note_id not in visible}
            graph = _without_ids(graph, drop)
        _atomic_write(graph, out_path)
    return graph


def generate(out_path=None, read_fn=None, before_publish=None):
    """Build the graph and write it atomically to out_path.

    before_publish runs after the snapshot is built and before the locked
    replace. Tests use it to retract while the snapshot is still in memory.
    """
    if out_path is None:
        out_path = OUT_PATH
    using_store = read_fn is None
    if read_fn is None:
        read_fn = _default_read_fn

    graph = build_graph(read_fn)
    if before_publish is not None:
        before_publish(graph)

    if using_store:
        graph = _publish_under_lock(graph, out_path)
    else:
        # Injected readers (unit tests) have no vault lock. Filter with the
        # same reader so a stub can still hide a tombstoned id.
        try:
            visible = _visible_note_ids(read_fn, _note_ids(graph))
            drop = {note_id for note_id in _note_ids(graph) if note_id not in visible}
            graph = _without_ids(graph, drop)
        except Exception:
            # A reader that does not implement the visibility query keeps the
            # snapshot. Production publish always uses the lock above.
            pass
        _atomic_write(graph, out_path)

    meta = graph["meta"]
    print("Exported: %d nodes, %d edges (%d KB) layout=%s" % (
        meta["total_notes"], meta["total_links"],
        len(json.dumps(graph)) // 1024, meta["layout_engine"]))
    for cat, count in sorted(meta["categories"].items(), key=lambda x: -x[1]):
        print("  %-20s %d" % (cat, count))
    return graph


if __name__ == "__main__":
    generate()
