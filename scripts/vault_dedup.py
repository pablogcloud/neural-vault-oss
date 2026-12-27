#!/usr/bin/env python3
"""P6 — Semantic dedup proposer.

Detect near-duplicate notes (cosine ≥ SIM_THRESHOLD within the same primary
axis tag) and emit `merge_candidate` proposals to JSONL. With
`--apply-accepted`, mark the lower-strength notes as superseded via
`is_cluster=1` + a `related_to` link to the canonical. Never DELETE — vault
philosophy.

Algorithm:
  1. Pull notes carrying a primary axis tag (subject/industry/practice)
     with vec_chunks_v2 embeddings. Exclude hubs and existing cluster nodes.
  2. Bucket by primary tag.
  3. Within each bucket, greedy cosine cluster at SIM_THRESHOLD.
  4. For clusters of size ≥ 2: canonical = highest strength (ties → oldest
     created_at). Duplicates = rest.
  5. Emit proposal record; apply on demand.

Re-uses greedy_cosine_cluster from vault_curate to avoid duplicating logic.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

LOG = logging.getLogger("vault-dedup")

SIM_THRESHOLD = 0.92          # cosine ≥ this = "duplicate" (within same axis tag)
MIN_BODY_BYTES = 200          # skip notes shorter than this (avoid stub clustering)
MAX_CLUSTER_SIZE = 10         # above this: emit review_required, not auto-merge
MIN_AXIS_BUCKET_SIZE = 3      # skip buckets too small for dupes (3+ to make sense)
MERGE_LINK_STRENGTH = 0.95    # base_strength on the superseded_by-style link

PROPOSALS_PATH = REPO_ROOT / ".planning" / "vault-dedup-proposals.jsonl"
APPLIED_PATH = REPO_ROOT / ".planning" / "vault-dedup-applied.jsonl"

PRIMARY_AXES = ("subject", "industry", "practice")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class MergeProposal:
    run_id: str
    axis_tag: str
    canonical_id: str
    duplicate_ids: List[str]
    cluster_size: int
    pairwise_cosine: List[List[float]]
    canonical_strength: float
    duplicate_strengths: List[float]
    canonical_title: str
    duplicate_titles: List[str]
    verdict: str  # "merge_candidate" | "review_required"
    created_at: str


# ---------------------------------------------------------------------------
# DB I/O
# ---------------------------------------------------------------------------


def _decode_embedding(raw: Any) -> np.ndarray:
    """vec_chunks_v2.embedding may be JSON-text or raw bytes (float32)."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(bytes(raw), dtype=np.float32)
        return arr
    if isinstance(raw, str):
        return np.array(json.loads(raw), dtype=np.float32)
    raise ValueError(f"unsupported embedding type: {type(raw).__name__}")


def fetch_eligible_notes() -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Notes with primary axis tag + embedding, excluding hubs and clusters."""
    from brain.database import read_query

    rows = read_query(
        """
        SELECT n.id, n.title, n.body, n.tags, n.strength, n.created_at,
               v.embedding
        FROM notes n
        JOIN vec_chunks_v2 v ON v.note_id = n.id
        WHERE n.id NOT LIKE 'hub_%'
          AND COALESCE(n.is_cluster, 0) = 0
          AND length(coalesce(n.body, '')) >= ?
          AND (
              n.tags LIKE '%"subject:%'
           OR n.tags LIKE '%"industry:%'
           OR n.tags LIKE '%"practice:%'
          )
        ORDER BY n.id
        """,
        (MIN_BODY_BYTES,),
    )
    if not rows:
        return [], np.zeros((0, 384), dtype=np.float32)

    kept: List[Dict[str, Any]] = []
    vecs: List[np.ndarray] = []
    for r in rows:
        try:
            vecs.append(_decode_embedding(r["embedding"]))
            kept.append(r)
        except Exception as e:  # noqa: BLE001
            LOG.warning("dropping note %s: bad embedding (%s)", r["id"], e)

    if not vecs:
        return [], np.zeros((0, 384), dtype=np.float32)

    embeddings = np.stack(vecs)
    # Re-normalize defensively (MiniLM output is already L2-normalized;
    # vec0 storage roundtrips may have drift).
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.where(norms > 0, norms, 1.0)
    return kept, embeddings


def primary_tag_of(note: Dict[str, Any]) -> Optional[str]:
    """Extract the first primary-axis tag from a note's JSON tags array."""
    try:
        tags = json.loads(note.get("tags") or "[]")
    except json.JSONDecodeError:
        return None
    for t in tags:
        if isinstance(t, str) and ":" in t and t.split(":", 1)[0] in PRIMARY_AXES:
            return t
    return None


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------


def bucket_by_primary_tag(
    notes: List[Dict[str, Any]],
    embeddings: np.ndarray,
) -> Dict[str, Tuple[List[Dict[str, Any]], np.ndarray]]:
    """Group note+embedding pairs by their primary axis tag."""
    by_tag: Dict[str, Tuple[List[int], List[np.ndarray]]] = {}
    for i, note in enumerate(notes):
        tag = primary_tag_of(note)
        if not tag:
            continue
        bucket = by_tag.setdefault(tag, ([], []))
        bucket[0].append(i)
        bucket[1].append(embeddings[i])

    out: Dict[str, Tuple[List[Dict[str, Any]], np.ndarray]] = {}
    for tag, (idxs, vecs) in by_tag.items():
        if len(idxs) < MIN_AXIS_BUCKET_SIZE:
            continue
        out[tag] = ([notes[i] for i in idxs], np.stack(vecs))
    return out


def find_dup_clusters(
    bucket_notes: List[Dict[str, Any]],
    bucket_embeddings: np.ndarray,
    threshold: float = SIM_THRESHOLD,
) -> List[List[int]]:
    """Single-linkage cosine clustering within one axis bucket.

    Connected-components on the threshold graph: i and j are linked when
    cosine(emb[i], emb[j]) >= threshold. Each connected component with
    size ≥ 2 is a dup cluster.

    Single-linkage (not greedy-walk like vault_curate) because at the higher
    dedup threshold (0.92) overlapping neighborhoods are common and a greedy
    walk would place the same note in multiple clusters — incorrect for the
    supersession semantics we apply downstream.
    """
    n = len(bucket_embeddings)
    if n == 0:
        return []
    sims = bucket_embeddings @ bucket_embeddings.T

    # Union-find over indices linked by similarity above threshold.
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # Iterate over upper triangle only (sims is symmetric, sims[i][i]=1).
    edges = np.argwhere(np.triu(sims >= threshold, k=1))
    for i, j in edges:
        union(int(i), int(j))

    by_root: Dict[int, List[int]] = {}
    for idx in range(n):
        by_root.setdefault(find(idx), []).append(idx)
    return [members for members in by_root.values() if len(members) >= 2]


# Sentinel for missing created_at in tiebreak sort. ISO strings sort
# lexically; "9999-12-31" sorts after any real timestamp, making
# undated notes the LEAST preferred for canonical on strength ties.
_NO_CREATED_AT_SENTINEL = "9999-12-31T00:00:00Z"


def pick_canonical(cluster_notes: List[Dict[str, Any]]) -> Tuple[int, List[int]]:
    """Return (canonical_index, duplicate_indices).

    Canonical = highest strength. Ties → oldest created_at (a note with
    no created_at sorts LAST, so it's never preferred over a dated note).
    """
    def sort_key(i: int) -> Tuple[float, str]:
        n = cluster_notes[i]
        # Negate strength so max() works as picking highest first;
        # created_at sorts oldest first ascending.
        return (
            -float(n.get("strength") or 0.0),
            str(n.get("created_at") or _NO_CREATED_AT_SENTINEL),
        )

    indices = list(range(len(cluster_notes)))
    indices.sort(key=sort_key)
    canonical_idx = indices[0]
    duplicate_idxs = indices[1:]
    return canonical_idx, duplicate_idxs


# ---------------------------------------------------------------------------
# Proposal emission
# ---------------------------------------------------------------------------


def build_proposal(
    run_id: str,
    axis_tag: str,
    cluster_notes: List[Dict[str, Any]],
    cluster_embs: np.ndarray,
    threshold: float = SIM_THRESHOLD,
) -> Optional[MergeProposal]:
    """Build a merge proposal for one cluster, or None if no duplicate
    survives the per-pair canonical gate.

    The find_dup_clusters step uses single-linkage clustering, which can
    chain unrelated notes via transitive >= threshold edges (A-B 0.93,
    B-C 0.93, A-C 0.70 → all one cluster). Supersession semantics require
    that every superseded duplicate is itself >= threshold to the
    canonical it points to; otherwise we'd be claiming "duplicate" on a
    pair that doesn't meet the duplicate bar. Filter here.
    """
    canonical_idx, dup_idxs = pick_canonical(cluster_notes)
    canonical = cluster_notes[canonical_idx]
    canonical_emb = cluster_embs[canonical_idx]

    # Per-pair gate: only keep duplicates that meet the threshold against
    # the canonical specifically (not just within the single-linkage cluster).
    cos_to_canon = (cluster_embs @ canonical_emb).astype(float)
    kept_dup_idxs = [i for i in dup_idxs if cos_to_canon[i] >= threshold]
    if not kept_dup_idxs:
        return None
    duplicates = [cluster_notes[i] for i in kept_dup_idxs]

    pairwise = (cluster_embs @ cluster_embs.T).round(4).tolist()
    surviving_size = 1 + len(duplicates)
    verdict = "merge_candidate" if surviving_size <= MAX_CLUSTER_SIZE else "review_required"
    return MergeProposal(
        run_id=run_id,
        axis_tag=axis_tag,
        canonical_id=canonical["id"],
        duplicate_ids=[d["id"] for d in duplicates],
        cluster_size=surviving_size,
        pairwise_cosine=pairwise,
        canonical_strength=float(canonical.get("strength") or 0.0),
        duplicate_strengths=[float(d.get("strength") or 0.0) for d in duplicates],
        canonical_title=str(canonical.get("title") or ""),
        duplicate_titles=[str(d.get("title") or "") for d in duplicates],
        verdict=verdict,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def write_proposal(rec: MergeProposal) -> None:
    PROPOSALS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PROPOSALS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dataclasses.asdict(rec)) + "\n")


# ---------------------------------------------------------------------------
# Apply mode
# ---------------------------------------------------------------------------


def apply_proposal(rec: MergeProposal, *, run_id: str, dry_run: bool = False) -> Dict[str, Any]:
    """Mark duplicates is_cluster=1 and insert related_to links to canonical.

    Never deletes. Idempotent: re-applying a proposal whose duplicates are
    already is_cluster=1 produces zero-row UPDATEs (no harm).
    """
    from brain.database import transaction

    if rec.verdict != "merge_candidate":
        return {"applied": False, "reason": "verdict_not_merge_candidate"}

    now = datetime.now(timezone.utc).isoformat()
    evidence = json.dumps({
        "kind": "semantic_dedup",
        "canonical_id": rec.canonical_id,
        "axis_tag": rec.axis_tag,
        "cluster_size": rec.cluster_size,
        "run_id": run_id,
    })

    if dry_run:
        return {
            "applied": False,
            "would_update_notes": rec.duplicate_ids,
            "would_insert_links": [
                {"source_id": d, "target_id": rec.canonical_id} for d in rec.duplicate_ids
            ],
        }

    rows_updated = 0
    links_inserted = 0
    with transaction() as conn:
        for dup_id in rec.duplicate_ids:
            cur = conn.execute(
                "UPDATE notes SET is_cluster = 1, updated_at = ? WHERE id = ?",
                (now, dup_id),
            )
            rows_updated += cur.rowcount
            cur = conn.execute(
                """INSERT OR IGNORE INTO links
                     (source_id, target_id, relation,
                      base_strength, effective_strength,
                      provenance, evidence_json, created_at, created_by_run_id)
                   VALUES (?, ?, 'related_to', ?, ?, 'manual', ?, ?, ?)""",
                (
                    dup_id,
                    rec.canonical_id,
                    MERGE_LINK_STRENGTH,
                    MERGE_LINK_STRENGTH,
                    evidence,
                    now,
                    run_id,
                ),
            )
            links_inserted += cur.rowcount
    return {
        "applied": True,
        "duplicate_ids": rec.duplicate_ids,
        "canonical_id": rec.canonical_id,
        "rows_updated": rows_updated,
        "links_inserted": links_inserted,
    }


def log_applied(record: Dict[str, Any]) -> None:
    APPLIED_PATH.parent.mkdir(parents=True, exist_ok=True)
    with APPLIED_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    p = argparse.ArgumentParser(description="P6: semantic dedup proposer")
    p.add_argument("--apply-accepted", action="store_true",
                   help="apply merge_candidate proposals (supersede duplicates)")
    p.add_argument("--dry-run", action="store_true",
                   help="with --apply-accepted: print writes that WOULD happen but don't commit")
    p.add_argument("--threshold", type=float, default=SIM_THRESHOLD,
                   help=f"cosine threshold (default {SIM_THRESHOLD})")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    )

    run_id = f"dedup_{int(time.time())}"
    LOG.info("vault-dedup start | run_id=%s | apply=%s | threshold=%.2f",
             run_id, args.apply_accepted, args.threshold)

    LOG.info("loading eligible notes + embeddings...")
    notes, embeddings = fetch_eligible_notes()
    LOG.info("eligible: %d notes", len(notes))
    if not notes:
        LOG.info("nothing to dedup; exiting clean")
        return 0

    buckets = bucket_by_primary_tag(notes, embeddings)
    LOG.info("axis buckets ≥ %d: %d", MIN_AXIS_BUCKET_SIZE, len(buckets))

    proposals: List[MergeProposal] = []
    dropped_chained = 0
    for tag, (bucket_notes, bucket_embs) in buckets.items():
        clusters = find_dup_clusters(bucket_notes, bucket_embs, args.threshold)
        for cluster_idxs in clusters:
            cluster_notes = [bucket_notes[i] for i in cluster_idxs]
            cluster_embs = bucket_embs[cluster_idxs]
            prop = build_proposal(run_id, tag, cluster_notes, cluster_embs, args.threshold)
            if prop is None:
                dropped_chained += 1
                LOG.debug(
                    "%s | dropped %d-node cluster: no duplicate met threshold vs. canonical",
                    tag, len(cluster_notes),
                )
                continue
            proposals.append(prop)
            write_proposal(prop)
            LOG.info(
                "%s | %s | size=%d canonical=%s",
                tag, prop.verdict, prop.cluster_size, prop.canonical_id,
            )

    LOG.info(
        "proposals emitted: %d | clusters dropped (chaining filter): %d",
        len(proposals), dropped_chained,
    )

    if args.apply_accepted:
        applied = 0
        skipped = 0
        for prop in proposals:
            result = apply_proposal(prop, run_id=run_id, dry_run=args.dry_run)
            log_applied({"run_id": run_id, "proposal": dataclasses.asdict(prop), "result": result})
            if result.get("applied"):
                applied += 1
            else:
                skipped += 1
        mode = "DRY-RUN" if args.dry_run else "LIVE"
        LOG.info("%s apply complete | applied=%d skipped=%d", mode, applied, skipped)

    return 0


if __name__ == "__main__":
    sys.exit(main())
