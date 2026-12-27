# brain/workers/cluster_worker.py
"""v3 SQLite clustering: deterministic label propagation over note links.

Pure Python, O(V + E) per pass over the in-memory adjacency map. No pairwise
matrices, no sklearn, no external APIs — safe on a 2-CPU / 7 GB host with
40k+ notes. Auto-generated cluster notes (``cluster_v3_<sha1>``) are reconciled
incrementally in short batched transactions so live writers never block.
User notes are never modified or deleted.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import random
import re
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone

from brain.database import get_connection, transaction

logger = logging.getLogger("clusters")

_STOPWORDS = set(
    "the and for with from this that into your you are was were has have had "
    "will would can could should may might must than then them they their "
    "our its it is as at by on of to in a an be been being were was".split()
)
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]*")
_WRITE_BATCH_SIZE = 25


def _truthy(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _columns(conn, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _table_exists(conn, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?", (name,)
    ).fetchone() is not None


def _is_cancelled(cancel_event: threading.Event | None) -> bool:
    return cancel_event is not None and cancel_event.is_set()


def _load_notes(conn, notes_cols: set[str]) -> list[dict]:
    # Use case-sensitive GLOB (not LIKE, where '_' is a wildcard) and exclude
    # only genuine cluster records so ordinary user notes like `clustered` or
    # `cluster-abc` are always included as normal notes.
    clauses = ["NOT (id GLOB 'cluster_v3_*')"]
    if "is_cluster" in notes_cols:
        clauses.append("COALESCE(is_cluster, 0) = 0")
    if "category" in notes_cols:
        clauses.append("category != 'cluster'")
    if "retracted_at" in notes_cols:
        clauses.append("retracted_at IS NULL")
    cols = ["id", "title"]
    if "category" in notes_cols:
        cols.append("category")
    if "strength" in notes_cols:
        cols.append("strength")
    rows = conn.execute(
        f"SELECT {', '.join(cols)} FROM notes WHERE {' AND '.join(clauses)} ORDER BY id"
    ).fetchall()
    return [dict(row) for row in rows]


def _load_edges(conn, links_cols: set[str], note_ids: set[str], min_strength: float):
    """Undirected adjacency {id: {neighbor: weight}} plus the edge count."""
    strength_col = "effective_strength" if "effective_strength" in links_cols else "base_strength"
    adjacency: dict[str, dict[str, float]] = {note_id: {} for note_id in note_ids}
    considered = 0
    for row in conn.execute(
        f"SELECT source_id, target_id, {strength_col} AS w FROM links "
        f"WHERE {strength_col} >= ?",
        (min_strength,),
    ).fetchall():
        src, dst, weight = row["source_id"], row["target_id"], float(row["w"] or 0.0)
        if src == dst or src not in note_ids or dst not in note_ids:
            continue
        considered += 1
        if weight > adjacency[src].get(dst, 0.0):
            adjacency[src][dst] = weight
            adjacency[dst][src] = weight
    return adjacency, considered


def _label_propagation(
    nodes,
    adjacency,
    *,
    iterations: int = 15,
    seed: int = 42,
    cancel_event: threading.Event | None = None,
):
    """Deterministic weighted label propagation (async updates, seeded order)."""
    labels = {node: node for node in nodes}
    rng = random.Random(seed)
    node_set = set(nodes)
    for _ in range(iterations):
        if _is_cancelled(cancel_event):
            return []
        order = sorted(node_set)
        rng.shuffle(order)
        changed = False
        for node in order:
            tally: Counter = Counter()
            for neighbor, weight in adjacency.get(node, {}).items():
                if neighbor in node_set:
                    tally[labels[neighbor]] += weight
            if not tally:
                continue
            best = min(tally.items(), key=lambda item: (-item[1], item[0]))[0]
            if best != labels[node]:
                labels[node] = best
                changed = True
        if not changed:
            break
    groups: dict[str, list[str]] = defaultdict(list)
    for node, label in labels.items():
        groups[label].append(node)
    return [sorted(members) for members in groups.values()]


def _split_oversize(
    members,
    adjacency,
    *,
    max_cluster_size: int,
    cancel_event: threading.Event | None = None,
):
    """One stricter LPA pass (edges >= 0.70); balanced chunking if still huge."""
    member_set = set(members)
    strict = {
        node: {n: w for n, w in adjacency.get(node, {}).items() if w >= 0.70 and n in member_set}
        for node in members
    }
    pieces = _label_propagation(members, strict, cancel_event=cancel_event)
    out: list[list[str]] = []
    for piece in pieces:
        if len(piece) <= max_cluster_size:
            out.append(piece)
            continue
        ordered = sorted(piece)
        chunks = math.ceil(len(ordered) / max_cluster_size) if max_cluster_size > 0 else 1
        size = math.ceil(len(ordered) / chunks)
        out.extend(ordered[i:i + size] for i in range(0, len(ordered), size))
    return out


def _tokens(text: str) -> list[str]:
    return [
        tok for tok in _TOKEN_RE.findall((text or "").casefold())
        if len(tok) >= 3 and not tok.isdigit() and tok not in _STOPWORDS
    ]


def _precompute_title_stats(communities, note_by_id) -> tuple[dict[str, list[str]], Counter]:
    """Tokenize each clustered note title once and compute global community DF once (O(N))."""
    title_tokens: dict[str, list[str]] = {}
    doc_freq: Counter = Counter()
    for community in communities:
        seen_tokens: set[str] = set()
        for member in community:
            toks = title_tokens.get(member)
            if toks is None:
                toks = _tokens(note_by_id[member].get("title") or "")
                title_tokens[member] = toks
            seen_tokens.update(toks)
        doc_freq.update(seen_tokens)
    return title_tokens, doc_freq


def _cluster_title(
    members,
    note_by_id,
    title_tokens: dict[str, list[str]],
    doc_freq: Counter,
    total_communities: int,
) -> tuple[str, str]:
    """Top tokens by in-community count x IDF across communities + dominant category."""
    cats = Counter((note_by_id[m].get("category") or "general") for m in members)
    dominant = sorted(cats.items(), key=lambda item: (-item[1], item[0]))[0][0]
    total = max(1, total_communities)
    scored: Counter = Counter()
    for member in members:
        for tok in title_tokens.get(member, ()):
            scored[tok] += math.log((total + 1) / (doc_freq[tok] + 1)) + 1.0
    ranked = [tok for tok, _ in sorted(scored.items(), key=lambda item: (-item[1], item[0]))]
    chosen = ranked[:4] if len(ranked) > 3 else ranked[:3]
    if not chosen:
        return f"Cluster ({dominant})", dominant
    words = ", ".join(tok.replace("_", " ").replace("-", " ").title() for tok in chosen)
    return f"{words} ({dominant})", dominant


def _avg_strength(members, note_by_id) -> float:
    values = [
        float(note_by_id[m]["strength"])
        for m in members
        if note_by_id[m].get("strength") is not None
    ]
    return sum(values) / len(values) if values else 4.0


def _cluster_row(
    members,
    note_by_id,
    title_tokens: dict[str, list[str]],
    doc_freq: Counter,
    total_communities: int,
    now: str,
) -> dict:
    title, dominant = _cluster_title(members, note_by_id, title_tokens, doc_freq, total_communities)
    ordered = sorted(members)
    digest = hashlib.sha1(",".join(ordered).encode("utf-8")).hexdigest()[:12]
    member_lines = "\n".join(
        f"- {note_by_id[m].get('title') or m}" for m in ordered[:25]
    )
    body = f"# {title}\n\n**{len(ordered)} notes** (dominant category: `{dominant}`)\n\n{member_lines}"
    return {
        "id": f"cluster_v3_{digest}",
        "title": title,
        "category": "cluster",
        "body": body,
        "tags": '["kind:cluster","auto-cluster"]',
        "strength": _avg_strength(ordered, note_by_id),
        "is_cluster": 1,
        "created_at": now,
        "updated_at": now,
        "provenance": "cron",
        "members": ordered,
    }


def _existing_v3_clusters(
    conn, notes_cols: set[str], links_cols: set[str]
) -> dict[str, tuple[str, list[str]]]:
    """Read current active v3 auto-generated clusters and their managed member lists."""
    clauses = ["id GLOB 'cluster_v3_*'", "tags LIKE '%\"auto-cluster\"%'"]
    if "is_cluster" in notes_cols:
        clauses.append("is_cluster = 1")
    if "retracted_at" in notes_cols:
        clauses.append("retracted_at IS NULL")
    rows = conn.execute(f"SELECT id, title FROM notes WHERE {' AND '.join(clauses)}").fetchall()
    if not rows:
        return {}
    titles = {row["id"]: row["title"] for row in rows}
    members_by_cluster: dict[str, list[str]] = {cid: [] for cid in titles}
    if "created_by_run_id" in links_cols:
        link_where = "source_id GLOB 'cluster_v3_*' AND created_by_run_id = 'cluster_worker'"
    elif "provenance" in links_cols:
        link_where = "source_id GLOB 'cluster_v3_*' AND provenance = 'domain_cohesion'"
    else:
        link_where = "source_id GLOB 'cluster_v3_*' AND relation = 'related_to'"
    for row in conn.execute(
        f"SELECT source_id, target_id FROM links WHERE {link_where}"
    ).fetchall():
        cid = row["source_id"]
        if cid in members_by_cluster:
            members_by_cluster[cid].append(row["target_id"])
    return {cid: (titles[cid], sorted(mems)) for cid, mems in members_by_cluster.items()}


def _retire_cluster_ids_batched(
    stale_ids: list[str],
    notes_cols: set[str],
    now: str,
    *,
    cancel_event: threading.Event | None = None,
) -> int:
    """Tombstone obsolete owned cluster rows in small transactions (never hard-delete notes)."""
    if not stale_ids:
        return 0
    has_retracted = "retracted_at" in notes_cols
    has_reason = "retract_reason" in notes_cols
    retired = 0
    for start in range(0, len(stale_ids), _WRITE_BATCH_SIZE):
        if _is_cancelled(cancel_event):
            break
        batch = stale_ids[start:start + _WRITE_BATCH_SIZE]
        placeholders = ", ".join("?" for _ in batch)
        with transaction(immediate=True) as conn:
            conn.execute(
                f"DELETE FROM links WHERE source_id IN ({placeholders}) "
                f"OR target_id IN ({placeholders})",
                (*batch, *batch),
            )
            if _table_exists(conn, "vec_chunks_v2"):
                try:
                    conn.execute(
                        f"DELETE FROM vec_chunks_v2 WHERE note_id IN ({placeholders})",
                        tuple(batch),
                    )
                except Exception:
                    logger.warning("cluster vec_chunks_v2 cleanup failed", exc_info=True)
            if has_retracted and has_reason:
                set_cluster = ", is_cluster = 1" if "is_cluster" in notes_cols else ""
                conn.execute(
                    f"UPDATE notes SET retracted_at = ?, retract_reason = ?, updated_at = ?{set_cluster} "
                    f"WHERE id IN ({placeholders})",
                    (now, "superseded-cluster", now, *batch),
                )
            elif has_retracted:
                set_cluster = ", is_cluster = 1" if "is_cluster" in notes_cols else ""
                conn.execute(
                    f"UPDATE notes SET retracted_at = ?, updated_at = ?{set_cluster} "
                    f"WHERE id IN ({placeholders})",
                    (now, now, *batch),
                )
        retired += len(batch)
        if start + _WRITE_BATCH_SIZE < len(stale_ids):
            time.sleep(0.01)

    # Single set-based FTS cleanup only if chunks actually contains obsolete cluster rows.
    if not _is_cancelled(cancel_event):
        conn = get_connection()
        if _table_exists(conn, "chunks"):
            placeholders = ", ".join("?" for _ in stale_ids)
            try:
                has_any = conn.execute(
                    f"SELECT 1 FROM chunks WHERE note_id IN ({placeholders}) LIMIT 1",
                    tuple(stale_ids),
                ).fetchone()
                if has_any is not None:
                    with transaction(immediate=True) as wconn:
                        wconn.execute(
                            f"DELETE FROM chunks WHERE note_id IN ({placeholders})",
                            tuple(stale_ids),
                        )
            except Exception:
                logger.warning("cluster chunks cleanup failed", exc_info=True)
    return retired


def _reconcile_clusters(
    planned: list[dict],
    notes_cols: set[str],
    links_cols: set[str],
    now: str,
    *,
    migrate_legacy_clusters: bool = False,
    cancel_event: threading.Event | None = None,
) -> tuple[int, int, int]:
    """Incrementally reconcile v3 clusters in short batched transactions."""
    conn = get_connection()
    existing = _existing_v3_clusters(conn, notes_cols, links_cols)
    admin_retracted: set[str] = set()
    if "retracted_at" in notes_cols and "retract_reason" in notes_cols:
        admin_retracted = {
            row[0]
            for row in conn.execute(
                """SELECT id FROM notes
                    WHERE id GLOB 'cluster_v3_*'
                      AND retracted_at IS NOT NULL
                      AND COALESCE(retract_reason, '') != 'superseded-cluster'"""
            ).fetchall()
        }
    active_planned = [row for row in planned if row["id"] not in admin_retracted]
    planned_by_id = {row["id"]: row for row in active_planned}

    obsolete_v3 = sorted(set(existing) - set(planned_by_id))
    to_upsert = [
        row for row in active_planned
        if row["id"] not in existing
        or existing[row["id"]][0] != row["title"]
        or existing[row["id"]][1] != row["members"]
    ]
    unchanged = len(active_planned) - len(to_upsert)

    legacy_ids: list[str] = []
    if migrate_legacy_clusters:
        # Narrowly scoped legacy v2 cluster retirement: requires literal 'cluster_*'
        # prefix (GLOB, never LIKE), cluster(s) category, and kind:cluster tag.
        legacy_retract = " AND retracted_at IS NULL" if "retracted_at" in notes_cols else ""
        legacy_ids = [
            row[0]
            for row in conn.execute(
                f"""SELECT id FROM notes
                    WHERE id GLOB 'cluster_*'
                      AND NOT (id GLOB 'cluster_v3_*')
                      AND category IN ('cluster', 'clusters')
                      AND (tags LIKE '%"kind:cluster"%' OR tags LIKE '%"auto_generated"%')
                      {legacy_retract}"""
            ).fetchall()
        ]

    # Tombstone obsolete v3 clusters + opted-in legacy v2 clusters cleanly.
    removed_ids = sorted(set(obsolete_v3) | set(legacy_ids))
    if removed_ids:
        _retire_cluster_ids_batched(removed_ids, notes_cols, now, cancel_event=cancel_event)

    # Also ensure any remaining genuine legacy v2 clusters carry is_cluster=1
    # when not migrating them away, without touching ordinary user notes.
    if not migrate_legacy_clusters and "is_cluster" in notes_cols and not _is_cancelled(cancel_event):
        with transaction(immediate=True) as wconn:
            wconn.execute(
                """UPDATE notes SET is_cluster = 1
                    WHERE id GLOB 'cluster_*'
                      AND NOT (id GLOB 'cluster_v3_*')
                      AND category IN ('cluster', 'clusters')
                      AND (tags LIKE '%"kind:cluster"%' OR tags LIKE '%"auto_generated"%')
                      AND COALESCE(is_cluster, 0) = 0"""
            )

    note_fields = [f for f in ("id", "title", "category", "body", "tags", "strength",
                               "is_cluster", "created_at", "updated_at", "provenance",
                               "retracted_at", "retract_reason")
                   if f in notes_cols]
    if not note_fields:
        note_fields = ["id", "title", "category", "body", "tags", "strength",
                       "created_at", "updated_at"]
    placeholders = ", ".join("?" for _ in note_fields)
    update_cols = [f for f in note_fields if f not in ("id", "created_at")]
    update_clause = ", ".join(f"{f} = excluded.{f}" for f in update_cols)
    link_fields = [f for f in ("source_id", "target_id", "relation", "base_strength",
                               "effective_strength", "created_at", "provenance",
                               "created_by_run_id")
                   if f in links_cols]
    link_placeholders = ", ".join("?" for _ in link_fields)
    has_run_id = "created_by_run_id" in links_cols
    has_link_provenance = "provenance" in links_cols

    written = 0
    for start in range(0, len(to_upsert), _WRITE_BATCH_SIZE):
        if _is_cancelled(cancel_event):
            break
        batch = to_upsert[start:start + _WRITE_BATCH_SIZE]
        batch_ids = [row["id"] for row in batch]
        id_placeholders = ", ".join("?" for _ in batch_ids)
        with transaction(immediate=True) as wconn:
            if has_run_id:
                wconn.execute(
                    f"DELETE FROM links WHERE source_id IN ({id_placeholders}) "
                    "AND created_by_run_id = 'cluster_worker'",
                    tuple(batch_ids),
                )
            elif has_link_provenance:
                wconn.execute(
                    f"DELETE FROM links WHERE source_id IN ({id_placeholders}) "
                    "AND provenance = 'domain_cohesion'",
                    tuple(batch_ids),
                )
            else:
                wconn.execute(
                    f"DELETE FROM links WHERE source_id IN ({id_placeholders}) "
                    "AND relation = 'related_to'",
                    tuple(batch_ids),
                )
            # Preserve admin retractions: only un-retract rows previously retired by cluster_worker.
            conflict_guard = (
                " WHERE notes.retracted_at IS NULL OR notes.retract_reason = 'superseded-cluster'"
                if ("retracted_at" in notes_cols and "retract_reason" in notes_cols)
                else ""
            )
            wconn.executemany(
                f"INSERT INTO notes ({', '.join(note_fields)}) VALUES ({placeholders}) "
                f"ON CONFLICT(id) DO UPDATE SET {update_clause}{conflict_guard}",
                [tuple(row.get(f) for f in note_fields) for row in batch],
            )
            link_rows = []
            for row in batch:
                for member_id in row["members"]:
                    values = {
                        "source_id": row["id"], "target_id": member_id,
                        "relation": "related_to", "base_strength": 0.8,
                        "effective_strength": 0.8, "created_at": now,
                        "provenance": "domain_cohesion",
                        "created_by_run_id": "cluster_worker",
                    }
                    link_rows.append(tuple(values[f] for f in link_fields))
            if link_rows:
                wconn.executemany(
                    f"INSERT OR IGNORE INTO links ({', '.join(link_fields)}) "
                    f"VALUES ({link_placeholders})",
                    link_rows,
                )
        written += len(batch)
        if start + _WRITE_BATCH_SIZE < len(to_upsert):
            time.sleep(0.01)

    return written, unchanged, len(removed_ids)


def refresh_clusters(
    *,
    min_strength: float = 0.55,
    max_hub_degree: int = 250,
    min_cluster_size: int = 4,
    max_cluster_size: int = 120,
    dry_run: bool = False,
    migrate_legacy_clusters: bool = False,
    cancel_event: threading.Event | None = None,
) -> dict:
    """Rebuild auto cluster notes from the strong-link graph. See module docstring."""
    started = time.perf_counter()
    conn = get_connection()
    notes_cols = _columns(conn, "notes")
    links_cols = _columns(conn, "links")
    notes = _load_notes(conn, notes_cols)
    note_by_id = {note["id"]: note for note in notes}
    adjacency, edges_considered = _load_edges(conn, links_cols, set(note_by_id), min_strength)

    if _is_cancelled(cancel_event):
        return {"cancelled": True, "elapsed_ms": int((time.perf_counter() - started) * 1000)}

    # Mega-hubs collapse label propagation; exclude them from the graph.
    hubs = {nid for nid, nbrs in adjacency.items() if len(nbrs) > max_hub_degree}
    live_nodes = sorted(set(note_by_id) - hubs)
    live_adjacency = {
        nid: {n: w for n, w in adjacency.get(nid, {}).items() if n not in hubs}
        for nid in live_nodes
    }
    communities: list[list[str]] = []
    for group in _label_propagation(live_nodes, live_adjacency, cancel_event=cancel_event):
        if _is_cancelled(cancel_event):
            return {"cancelled": True, "elapsed_ms": int((time.perf_counter() - started) * 1000)}
        pieces = (
            _split_oversize(
                group, live_adjacency, max_cluster_size=max_cluster_size, cancel_event=cancel_event
            )
            if len(group) > max_cluster_size
            else [group]
        )
        communities.extend(p for p in pieces if len(p) >= min_cluster_size)
    communities.sort(key=lambda members: sorted(members)[0] if members else "")
    title_tokens, doc_freq = _precompute_title_stats(communities, note_by_id)
    now = datetime.now(timezone.utc).isoformat()
    planned = [
        _cluster_row(members, note_by_id, title_tokens, doc_freq, len(communities), now)
        for members in communities
    ]
    members_clustered = sum(len(members) for members in communities)

    clusters_written = 0
    clusters_unchanged = 0
    clusters_removed = 0
    if not dry_run and not _is_cancelled(cancel_event):
        clusters_written, clusters_unchanged, clusters_removed = _reconcile_clusters(
            planned,
            notes_cols,
            links_cols,
            now,
            migrate_legacy_clusters=migrate_legacy_clusters,
            cancel_event=cancel_event,
        )

    return {
        "notes_considered": len(notes),
        "edges_considered": edges_considered,
        "clusters_total": len(planned),
        "clusters_written": clusters_written,
        "clusters_unchanged": clusters_unchanged,
        "clusters_removed": clusters_removed,
        "members_clustered": members_clustered,
        "coverage_pct": round(100.0 * members_clustered / len(notes), 2) if notes else 0.0,
        "dry_run": dry_run,
        "cancelled": _is_cancelled(cancel_event),
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
    }


async def cluster_loop() -> None:
    """Daily cluster refresh; errors are logged, never fatal to the supervisor."""
    if not _truthy("CLUSTER_WORKER_ENABLED", "1"):
        logger.info("cluster worker disabled (CLUSTER_WORKER_ENABLED)")
        return
    from brain.workers._boot import wait_for_health_bind

    await wait_for_health_bind()
    await asyncio.sleep(max(0, _int_env("CLUSTER_INITIAL_DELAY_SECONDS", 180)))
    interval = max(1, _int_env("CLUSTER_INTERVAL_HOURS", 24)) * 3600
    while True:
        cancel_event = threading.Event()
        try:
            result = await asyncio.to_thread(refresh_clusters, cancel_event=cancel_event)
            logger.info("cluster refresh: %s", result)
        except asyncio.CancelledError:
            cancel_event.set()
            raise
        except Exception:
            logger.exception("cluster refresh failed")
        await asyncio.sleep(interval)
