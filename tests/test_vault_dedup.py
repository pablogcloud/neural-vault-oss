"""Dedup proposer tests — stub the DB layer so no live brain.db needed."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import vault_dedup as v  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _note(id_, *, title, tags, strength=3.0, created_at="2026-01-01T00:00:00Z", body="x" * 300):
    return {
        "id": id_,
        "title": title,
        "body": body,
        "tags": json.dumps(tags),
        "strength": strength,
        "created_at": created_at,
    }


def _embed(seed: int, dim: int = 384, jitter: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(size=dim).astype(np.float32)
    if jitter:
        base = base + rng.normal(scale=jitter, size=dim).astype(np.float32)
    return base / np.linalg.norm(base)


def _near(seed: int, dim: int = 384, eps: float = 0.05) -> np.ndarray:
    """Build a vector very close to the seed's vector — cosine ≥ 0.95."""
    base = _embed(seed, dim)
    rng = np.random.default_rng(seed + 1000)
    noise = rng.normal(scale=eps, size=dim).astype(np.float32)
    perturbed = base + noise
    return perturbed / np.linalg.norm(perturbed)


# ---------------------------------------------------------------------------
# bucket_by_primary_tag
# ---------------------------------------------------------------------------


def test_bucket_splits_by_primary_axis_tag():
    notes = [
        _note("a", title="A", tags=["subject:acme"]),
        _note("b", title="B", tags=["subject:acme"]),
        _note("c", title="C", tags=["subject:acme"]),
        _note("d", title="D", tags=["industry:design"]),
        _note("e", title="E", tags=["industry:design"]),
        _note("f", title="F", tags=["industry:design"]),
    ]
    emb = np.stack([_embed(i) for i in range(len(notes))])
    buckets = v.bucket_by_primary_tag(notes, emb)
    assert set(buckets.keys()) == {"subject:acme", "industry:design"}
    assert len(buckets["subject:acme"][0]) == 3
    assert len(buckets["industry:design"][0]) == 3


def test_bucket_drops_small_buckets():
    notes = [
        _note("a", title="A", tags=["subject:acme"]),
        _note("b", title="B", tags=["subject:acme"]),
        _note("c", title="C", tags=["industry:design"]),  # bucket of 1
    ]
    emb = np.stack([_embed(i) for i in range(len(notes))])
    buckets = v.bucket_by_primary_tag(notes, emb)
    # MIN_AXIS_BUCKET_SIZE = 3; both buckets are too small
    assert buckets == {} or all(len(n) >= v.MIN_AXIS_BUCKET_SIZE for n, _ in buckets.values())


def test_bucket_uses_first_primary_axis_tag():
    notes = [_note("a", title="A", tags=["region:mexico", "subject:acme", "industry:design"])]
    emb = np.stack([_embed(0)])
    # Only 1 note → bucket dropped, but verify tag-extraction logic
    assert v.primary_tag_of(notes[0]) in {"subject:acme", "industry:design"}


# ---------------------------------------------------------------------------
# find_dup_clusters
# ---------------------------------------------------------------------------


def test_dup_clusters_finds_near_duplicates():
    base = _embed(seed=1)
    near1 = _near(seed=1, eps=0.02)
    near2 = _near(seed=1, eps=0.03)
    far = _embed(seed=2)
    emb = np.stack([base, near1, near2, far])
    notes = [_note(f"n{i}", title=f"N{i}", tags=["subject:test"]) for i in range(4)]
    clusters = v.find_dup_clusters(notes, emb, threshold=0.92)
    # Expect one cluster containing the three near-duplicates
    cluster_sizes = [len(c) for c in clusters]
    assert 3 in cluster_sizes
    # `far` is not in any cluster (cosine to others is roughly zero)
    flat = {i for c in clusters for i in c}
    assert 3 not in flat


def test_dup_clusters_excludes_singletons():
    """Singleton notes (no neighbor above threshold) are NOT dup clusters."""
    emb = np.stack([_embed(seed=i) for i in range(5)])  # all far apart
    notes = [_note(f"n{i}", title=f"N{i}", tags=["subject:test"]) for i in range(5)]
    clusters = v.find_dup_clusters(notes, emb, threshold=0.92)
    assert clusters == []


# ---------------------------------------------------------------------------
# pick_canonical
# ---------------------------------------------------------------------------


def test_pick_canonical_highest_strength():
    notes = [
        _note("a", title="A", tags=["subject:t"], strength=1.0),
        _note("b", title="B", tags=["subject:t"], strength=5.0),  # canonical
        _note("c", title="C", tags=["subject:t"], strength=3.0),
    ]
    canon, dups = v.pick_canonical(notes)
    assert notes[canon]["id"] == "b"
    assert set(notes[i]["id"] for i in dups) == {"a", "c"}


def test_pick_canonical_ties_broken_by_created_at():
    notes = [
        _note("a", title="A", tags=["subject:t"], strength=3.0, created_at="2025-01-01"),  # canonical (older)
        _note("b", title="B", tags=["subject:t"], strength=3.0, created_at="2026-01-01"),
    ]
    canon, dups = v.pick_canonical(notes)
    assert notes[canon]["id"] == "a"
    assert notes[dups[0]]["id"] == "b"


def test_pick_canonical_undated_loses_strength_tie():
    """Regression: a note with no created_at must NOT win a strength tie
    over a dated note. Previously str(None or '') sorted lexically first,
    incorrectly canonicalizing the undated note."""
    dated = _note("dated", title="D", tags=["subject:t"], strength=3.0, created_at="2025-06-01")
    undated = dict(_note("undated", title="U", tags=["subject:t"], strength=3.0))
    undated["created_at"] = None
    notes = [undated, dated]
    canon, _ = v.pick_canonical(notes)
    assert notes[canon]["id"] == "dated"


# ---------------------------------------------------------------------------
# build_proposal verdict
# ---------------------------------------------------------------------------


def test_proposal_verdict_merge_candidate_for_small_cluster():
    notes = [_note(f"n{i}", title=f"N{i}", tags=["subject:t"], strength=float(i)) for i in range(3)]
    emb = np.stack([_near(seed=1, eps=0.01 * i) for i in range(3)])
    prop = v.build_proposal("test", "subject:t", notes, emb)
    assert prop.verdict == "merge_candidate"
    assert prop.cluster_size == 3


def test_proposal_verdict_review_required_for_large_cluster():
    n = v.MAX_CLUSTER_SIZE + 2
    notes = [_note(f"n{i}", title=f"N{i}", tags=["subject:t"], strength=float(i)) for i in range(n)]
    emb = np.stack([_near(seed=1, eps=0.001 * i) for i in range(n)])
    prop = v.build_proposal("test", "subject:t", notes, emb)
    assert prop.verdict == "review_required"


def _chain_vectors(alpha: float = 0.95, dim: int = 384, seed: int = 11) -> np.ndarray:
    """Build A, B, C such that cos(A,B)=cos(B,C)=alpha and cos(A,C)=alpha^2.

    Construction: pick A on the unit sphere. Build B = alpha*A + s*u1 where
    u1 ⊥ A and s = sqrt(1-alpha²). Build C = alpha*B + s*u2 where u2 is
    perpendicular to both A and B. Then:
      cos(A,B) = alpha
      cos(B,C) = alpha
      cos(A,C) = A · (alpha*B + s*u2) = alpha * cos(A,B) = alpha²
    """
    rng = np.random.default_rng(seed)
    a = rng.normal(size=dim).astype(np.float64)
    a = a / np.linalg.norm(a)

    # u1 orthogonal to a
    u1 = rng.normal(size=dim).astype(np.float64)
    u1 = u1 - (u1 @ a) * a
    u1 = u1 / np.linalg.norm(u1)
    s = float(np.sqrt(1 - alpha * alpha))
    b = alpha * a + s * u1

    # u2 orthogonal to both a and b
    u2 = rng.normal(size=dim).astype(np.float64)
    u2 = u2 - (u2 @ a) * a
    u2 = u2 - (u2 @ b) * b
    u2 = u2 / np.linalg.norm(u2)
    c = alpha * b + s * u2

    return np.stack([a, b, c]).astype(np.float32)


def test_proposal_drops_chained_pair_below_threshold_to_canonical():
    """Regression: single-linkage can chain A-B@0.95, B-C@0.95 with A-C@0.90.
    The per-pair gate must drop C because cos(A,C) = 0.9025 < 0.92, and C
    must NOT end up as a duplicate of A. B survives (cos(A,B) = 0.95)."""
    cluster_embs = _chain_vectors(alpha=0.95)
    cos_ab = float(cluster_embs[0] @ cluster_embs[1])
    cos_bc = float(cluster_embs[1] @ cluster_embs[2])
    cos_ac = float(cluster_embs[0] @ cluster_embs[2])
    assert cos_ab >= 0.92 and cos_bc >= 0.92 and cos_ac < 0.92, (cos_ab, cos_bc, cos_ac)

    notes = [
        _note("A", title="A", tags=["subject:t"], strength=5.0),  # canonical
        _note("B", title="B", tags=["subject:t"], strength=2.0),
        _note("C", title="C", tags=["subject:t"], strength=1.0),
    ]
    prop = v.build_proposal("test", "subject:t", notes, cluster_embs, threshold=0.92)
    assert prop is not None
    assert prop.canonical_id == "A"
    assert "B" in prop.duplicate_ids
    assert "C" not in prop.duplicate_ids
    assert prop.cluster_size == 2


def test_proposal_returns_none_when_all_dups_fail_canonical_gate():
    """If chaining means NO duplicate is close enough to canonical, drop the
    proposal entirely. Use alpha=0.94 → cos(A,C)=0.8836 < 0.92 AND make A
    the canonical such that only B passes — then promote B's strength to
    force A canonical AND verify the gate still rejects C."""
    # alpha=0.93 → cos(A,B)=0.93, cos(B,C)=0.93, cos(A,C)=0.8649 < 0.92.
    cluster_embs = _chain_vectors(alpha=0.93)
    cos_ab = float(cluster_embs[0] @ cluster_embs[1])
    cos_ac = float(cluster_embs[0] @ cluster_embs[2])
    assert cos_ab >= 0.92 and cos_ac < 0.92, (cos_ab, cos_ac)

    # Force B to be canonical: B has highest strength. Then cos(B,A) >= 0.92
    # AND cos(B,C) >= 0.92 → both A and C survive. To get a NONE case we
    # need the chain pivoted so that the canonical has NO dup within reach.
    # Construction: 4-node chain A-B-C-D with A canonical, and only D in the
    # cluster (impossible via clustering alone, but simulate the leak).
    # Easier: keep 3-node, lower alpha so cos(A,B) is just barely above 0.92
    # but cos(A,C) is well below.
    cluster_embs = _chain_vectors(alpha=0.93)
    # Make C canonical (low-strength D doesn't exist; we want A and B to
    # both fail the gate vs. canonical C). cos(C,B) = 0.93 ✓ (passes),
    # cos(C,A) = 0.8649 (fails). So B survives → proposal still emits.
    # To get a true None: build a star where canonical is the "outside"
    # node and all bridges lead away from it. Simplest demonstration: use
    # cluster of just (canonical, chained-far-node) with cosine < 0.92.
    a = cluster_embs[0]
    c_vec = cluster_embs[2]  # far from a
    just_two_embs = np.stack([a, c_vec])
    assert float(a @ c_vec) < 0.92
    notes_pair = [
        _note("A", title="A", tags=["subject:t"], strength=5.0),
        _note("C", title="C", tags=["subject:t"], strength=1.0),
    ]
    prop = v.build_proposal("test", "subject:t", notes_pair, just_two_embs, threshold=0.92)
    assert prop is None


# ---------------------------------------------------------------------------
# apply_proposal — dry-run path only (live path requires DB)
# ---------------------------------------------------------------------------


def test_apply_dry_run_returns_plan_without_writes():
    notes = [_note(f"n{i}", title=f"N{i}", tags=["subject:t"], strength=float(i)) for i in range(3)]
    emb = np.stack([_near(seed=1, eps=0.01 * i) for i in range(3)])
    prop = v.build_proposal("test", "subject:t", notes, emb)
    result = v.apply_proposal(prop, run_id="test", dry_run=True)
    assert result["applied"] is False
    assert set(result["would_update_notes"]) == set(prop.duplicate_ids)
    assert len(result["would_insert_links"]) == len(prop.duplicate_ids)


def test_apply_skips_review_required():
    n = v.MAX_CLUSTER_SIZE + 2
    notes = [_note(f"n{i}", title=f"N{i}", tags=["subject:t"], strength=float(i)) for i in range(n)]
    emb = np.stack([_near(seed=1, eps=0.001 * i) for i in range(n)])
    prop = v.build_proposal("test", "subject:t", notes, emb)
    assert prop.verdict == "review_required"
    result = v.apply_proposal(prop, run_id="test", dry_run=True)
    assert result["applied"] is False
    assert result["reason"] == "verdict_not_merge_candidate"


# ---------------------------------------------------------------------------
# End-to-end with stubbed fetch
# ---------------------------------------------------------------------------


def test_end_to_end_emits_proposals(tmp_path: Path, monkeypatch):
    """Run main()'s core path with a stubbed fetch_eligible_notes."""
    # Build 4 notes: 3 near-duplicate in subject:acme, 1 far
    near_emb = [_near(seed=42, eps=0.02 + 0.005 * i) for i in range(3)]
    far_emb = _embed(seed=7)
    notes = [
        _note("dup_1", title="Dup 1", tags=["subject:acme"], strength=2.0),
        _note("dup_2", title="Dup 2", tags=["subject:acme"], strength=5.0),  # canonical
        _note("dup_3", title="Dup 3", tags=["subject:acme"], strength=1.0),
        _note("far", title="Far", tags=["subject:acme"]),
    ]
    embeddings = np.stack([*near_emb, far_emb])

    monkeypatch.setattr(v, "fetch_eligible_notes", lambda: (notes, embeddings))
    monkeypatch.setattr(v, "PROPOSALS_PATH", tmp_path / "proposals.jsonl")

    # Run main with no --apply-accepted
    import sys as _sys
    saved_argv = _sys.argv
    _sys.argv = ["vault_dedup.py"]
    try:
        rc = v.main()
    finally:
        _sys.argv = saved_argv

    assert rc == 0
    proposals_path = tmp_path / "proposals.jsonl"
    assert proposals_path.exists()
    rows = [json.loads(line) for line in proposals_path.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["canonical_id"] == "dup_2"  # highest strength
    assert set(rows[0]["duplicate_ids"]) == {"dup_1", "dup_3"}
    assert "far" not in rows[0]["duplicate_ids"]
    assert rows[0]["verdict"] == "merge_candidate"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
