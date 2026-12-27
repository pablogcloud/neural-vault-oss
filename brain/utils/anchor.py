# brain/utils/anchor.py
"""Fallback edge for notes that would otherwise commit with zero links.

Called inside the caller's open transaction when the classifier did not
supply a hub_id. Guarantees exactly one edge (when any eligible target
exists) so the graph does not accumulate permanent orphans.

Does NOT open its own transaction and never commits. Never raises —
sqlite-vec KNN failures and empty databases both degrade gracefully.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger("anchor")

# Same cap link_worker uses — refuse ordinary targets already at the ceiling.
MAX_LINKS_PER_NODE = 80

# Hubs legitimately accumulate far more edges than ordinary notes (production
# hubs sit in the hundreds-to-thousands). Still refuse unbounded saturation:
# if a hub is already at/above this cap, tier 2 falls through to tier 3
# rather than piling another edge onto an overloaded hub.
MAX_HUB_LINKS = 5000

# Tier 1: nearest eligible KNN neighbour must be this close or closer.
SEMANTIC_DISTANCE_THRESHOLD = 0.95

# Tier 3: weak nearest neighbour — still bounded. Beyond this distance the
# neighbour is near-orthogonal; an honest orphan is better than fabricated
# structure. (L2 on unit-ish embeddings; 1.2 sits past tier-1's 0.95.)
TIER3_MAX_DISTANCE = 1.2

# How many neighbours to pull; filters may discard some.
KNN_TOP_K = 30

TIER2_STRENGTH = 0.7
TIER3_STRENGTH = 0.3

# Default hub anchor rules. Override or extend via VAULT_ANCHOR_RULES_FILE (YAML
# mapping hub_id -> list of keywords). Matching is whole-token only (see
# _tag_tokens). Prefer no hub over a wrong hub: unmatched notes fall through to
# tier 3 semantic KNN.
_DEFAULT_HUB_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (
        "hub_neural_vault",
        (
            "neural-vault",
            "neural_vault",
            "neural vault",
            "synaptic",
        ),
    ),
    (
        "hub_engineering",
        (
            "engineering",
            "backend",
            "frontend",
            "devops",
            "infrastructure",
        ),
    ),
    (
        "hub_projects",
        (
            "operations",
            "portfolio",
            "project",
            "product",
            "client-work",
            "client_work",
        ),
    ),
)


def _load_hub_rules() -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
    import os
    from pathlib import Path

    raw_path = (os.environ.get("VAULT_ANCHOR_RULES_FILE") or "").strip()
    if not raw_path:
        return _DEFAULT_HUB_RULES
    path = Path(raw_path)
    if not path.is_file():
        return _DEFAULT_HUB_RULES
    try:
        import yaml

        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(data, dict):
            rules = []
            for hub_id, keywords in data.items():
                if isinstance(hub_id, str) and isinstance(keywords, list):
                    kw = tuple(str(k).strip().lower() for k in keywords if str(k).strip())
                    if kw:
                        rules.append((hub_id.strip(), kw))
            if rules:
                return tuple(rules)
    except Exception:
        pass
    return _DEFAULT_HUB_RULES


_HUB_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = _load_hub_rules()

# Split tag/category text into matchable tokens without shredding compounds
# into character substrings. Colon separates axis:value; hyphen/underscore
# compounds stay as whole tokens AND yield normalized -/_ variants.
_TOKEN_SPLIT = re.compile(r"[:\s]+")


def resolve_fallback_anchor(
    conn: sqlite3.Connection,
    note_id: str,
    embedding: Optional[Sequence[float]],
    tags: Optional[Sequence[str]],
    category: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Return ONE edge descriptor, or None if no eligible target exists.

    Resolution order (first hit wins):
      TIER 1 — semantic KNN, L2 distance <= 0.95, relation related_to
      TIER 2 — hub by tag/category keyword, relation derives_from
      TIER 3 — nearest eligible KNN with distance <= 1.2, related_to

    Return shape: {"target_id", "relation", "strength", "evidence"}.
    """
    try:
        return _resolve(conn, note_id, embedding, tags, category)
    except Exception as e:
        # Absolute last line of defence: never block a note insert.
        logger.debug("resolve_fallback_anchor failed for %s: %s", note_id, e)
        return None


def _resolve(
    conn: sqlite3.Connection,
    note_id: str,
    embedding: Optional[Sequence[float]],
    tags: Optional[Sequence[str]],
    category: Optional[str],
) -> Optional[Dict[str, Any]]:
    # --- TIER 1 / material for TIER 3: semantic neighbours ----------------
    nearest: Optional[Tuple[str, float]] = None
    knn = _knn_candidates(conn, embedding, note_id, k=KNN_TOP_K)
    for cand_id, distance in knn:
        if not _is_eligible_target(conn, cand_id):
            continue
        nearest = (cand_id, distance)
        break

    if nearest is not None and nearest[1] <= SEMANTIC_DISTANCE_THRESHOLD:
        target_id, distance = nearest
        return {
            "target_id": target_id,
            "relation": "related_to",
            "strength": _distance_to_strength(distance),
            "evidence": {
                "kind": "orphan_guard",
                "tier": 1,
                "distance": round(float(distance), 6),
            },
        }

    # --- TIER 2: hub by tag / category (degree-capped via MAX_HUB_LINKS) --
    hub_id = _resolve_hub(conn, tags, category)
    if hub_id and hub_id != note_id and _is_eligible_hub(conn, hub_id):
        return {
            "target_id": hub_id,
            "relation": "derives_from",
            "strength": TIER2_STRENGTH,
            "evidence": {
                "kind": "orphan_guard",
                "tier": 2,
                "distance": None,
            },
        }

    # --- TIER 3: weak semantic, bounded by TIER3_MAX_DISTANCE -------------
    if nearest is not None and nearest[1] <= TIER3_MAX_DISTANCE:
        target_id, distance = nearest
        return {
            "target_id": target_id,
            "relation": "related_to",
            "strength": TIER3_STRENGTH,
            "evidence": {
                "kind": "orphan_guard",
                "tier": 3,
                "distance": round(float(distance), 6),
            },
        }

    return None


def _knn_candidates(
    conn: sqlite3.Connection,
    embedding: Optional[Sequence[float]],
    note_id: Optional[str],
    k: int = KNN_TOP_K,
) -> List[Tuple[str, float]]:
    """Top-K nearest notes via sqlite-vec. Empty on any failure.

    Uses the shared k-ladder (brain.utils.vec_knn) so intermittent
    sqlite-vec 0.1.1 OperationalError (~3.6%) does not force a worse
    anchor tier. Distance thresholds are unchanged.
    """
    if not embedding:
        return []
    try:
        from brain.utils.vec_knn import vec_knn

        emb = (
            json.dumps(list(embedding))
            if not isinstance(embedding, str)
            else embedding
        )
        # +1 so self-match (when the note is already in vec_chunks_v2) does
        # not consume a useful slot.
        kk = k + 1 if note_id else k
        rows = vec_knn(conn, emb, kk)
    except Exception as e:
        logger.debug("vec KNN failed in anchor helper: %s", e)
        return []

    out: List[Tuple[str, float]] = []
    for r in rows:
        cand_id = r[0] if not isinstance(r, sqlite3.Row) else r["note_id"]
        dist = r[1] if not isinstance(r, sqlite3.Row) else r["distance"]
        if note_id and cand_id == note_id:
            continue
        try:
            out.append((str(cand_id), float(dist)))
        except (TypeError, ValueError):
            continue
        if len(out) >= k:
            break
    return out


BEHAVIOUR_HUB_ID = "hub_behaviour"

# Categories whose hub membership is STRUCTURAL rather than a similarity guess.
# A `lesson` belongs to the behaviour hub because of what it is, so this edge is
# additive: it is written whether or not the orphan guard also anchored the note
# semantically, and whether or not a classifier supplied its own hub_id.
#
# Without this, `hub_behaviour` decays. The 356 lessons that exist today were
# anchored by a one-time backfill (scripts/promote_facets.py); every lesson
# created afterwards would arrive unanchored, and nothing re-runs promotion —
# the same one-time-backfill-without-a-mechanism shape as the orphan bug.
_CATEGORY_HUBS = {"lesson": BEHAVIOUR_HUB_ID}


def category_hub_for(category: Optional[str]) -> Optional[str]:
    """Return the structural hub id for *category*, or None if it has none.

    Normalises case and surrounding whitespace: `category_for_primary_tag`
    passes the tag value through verbatim, so `kind:Lesson` and `kind:lesson `
    would otherwise silently fail to anchor while `kind:lesson` anchored.
    """
    if not category:
        return None
    return _CATEGORY_HUBS.get(category.strip().casefold())


def anchor_category_hub(
    conn: sqlite3.Connection,
    note_id: str,
    category: Optional[str],
    now: str,
) -> bool:
    """Anchor *note_id* to its category's structural hub. True if a row landed.

    Writes nothing and returns False when the category has no structural hub,
    or when the hub note does not exist — never emits an edge to a missing
    note, which would break the note-to-note invariant that `link_worker`,
    `graph_neighbors` and `_bulk_synaptic_scores` all rely on.

    Caller supplies the open transaction; this never commits.
    """
    hub_id = category_hub_for(category)
    if hub_id is None:
        return False
    # BOTH endpoints must be real notes. Checking only the hub left the helper
    # able to write a dangling edge when handed a note_id that does not exist —
    # today's callers happen to insert the note first, but the invariant has to
    # hold here, not by luck at the call site.
    if not _note_exists(conn, note_id) or not _note_exists(conn, hub_id):
        return False
    before = conn.total_changes
    conn.execute(
        """INSERT OR IGNORE INTO links
             (source_id, target_id, relation, base_strength, effective_strength,
              provenance, evidence_json, created_at)
           VALUES (?, ?, 'derives_from', 0.7, 0.7, 'manual', ?, ?)""",
        (
            note_id,
            hub_id,
            json.dumps({"kind": "category_hub", "category": category}),
            now,
        ),
    )
    return conn.total_changes > before


def sync_category_hub(
    conn: sqlite3.Connection,
    note_id: str,
    previous_category: Optional[str],
    new_category: Optional[str],
    now: str,
) -> Dict[str, bool]:
    """Re-point a note's structural hub edge after its category changed.

    Reclassification used to leave the edge untouched, so a note reclassified
    INTO `lesson` never anchored, and one reclassified OUT of it kept an edge
    asserting a membership that was no longer true.

    Returns {"removed": bool, "added": bool}. Caller owns the transaction.
    """
    result = {"removed": False, "added": False}
    old_hub = category_hub_for(previous_category)
    new_hub = category_hub_for(new_category)
    if old_hub == new_hub:
        # Nothing structural changed; still ensure the edge exists, since the
        # note may pre-date the anchoring mechanism.
        if new_hub is not None:
            result["added"] = anchor_category_hub(conn, note_id, new_category, now)
        return result

    if old_hub is not None:
        before = conn.total_changes
        # Delete ONLY edges this mechanism created. Matching on
        # (source, target, relation) alone would also destroy a hand-curated
        # semantic `derives_from` edge to the same hub. 'lesson_to_behaviour_hub'
        # is what the original promote_facets backfill stamped; 'category_hub'
        # is what anchor_category_hub writes now.
        conn.execute(
            """DELETE FROM links
               WHERE source_id = ? AND target_id = ? AND relation = 'derives_from'
                 AND json_extract(evidence_json, '$.kind')
                     IN ('category_hub', 'lesson_to_behaviour_hub')""",
            (note_id, old_hub),
        )
        result["removed"] = conn.total_changes > before

    if new_hub is not None:
        result["added"] = anchor_category_hub(conn, note_id, new_category, now)

    return result


def _is_eligible_target(conn: sqlite3.Connection, target_id: str) -> bool:
    """Exclude self-already-handled, clusters, and degree-capped nodes."""
    try:
        row = conn.execute(
            "SELECT is_cluster, category FROM notes WHERE id = ?",
            (target_id,),
        ).fetchone()
    except Exception:
        # is_cluster column may be missing on ancient DBs — fall back.
        try:
            row = conn.execute(
                "SELECT 0 AS is_cluster, category FROM notes WHERE id = ?",
                (target_id,),
            ).fetchone()
        except Exception:
            return False
    if not row:
        return False
    is_cluster = row[0] if not isinstance(row, sqlite3.Row) else row["is_cluster"]
    category = row[1] if not isinstance(row, sqlite3.Row) else row["category"]
    if is_cluster:
        return False
    if (category or "").strip().lower() == "clusters":
        return False
    if _degree(conn, target_id) >= MAX_LINKS_PER_NODE:
        return False
    return True


def _is_eligible_hub(conn: sqlite3.Connection, hub_id: str) -> bool:
    """Hubs use MAX_HUB_LINKS (not MAX_LINKS_PER_NODE). False → fall to tier 3."""
    if not _note_exists(conn, hub_id):
        return False
    if _degree(conn, hub_id) >= MAX_HUB_LINKS:
        return False
    return True


def _degree(conn: sqlite3.Connection, note_id: str) -> int:
    row = conn.execute(
        """SELECT
             (SELECT COUNT(*) FROM links WHERE source_id = ?) +
             (SELECT COUNT(*) FROM links WHERE target_id = ?) AS deg""",
        (note_id, note_id),
    ).fetchone()
    if not row:
        return 0
    return int(row[0] if not isinstance(row, sqlite3.Row) else row["deg"])


def _resolve_hub(
    conn: sqlite3.Connection,
    tags: Optional[Sequence[str]],
    category: Optional[str],
) -> Optional[str]:
    """Match a configured hub only when its note exists in this vault."""
    tokens = _tag_tokens(tags, category)
    if not tokens:
        return None
    for hub_id, keywords in _HUB_RULES:
        if any(_keyword_matches(kw, tokens) for kw in keywords):
            if _note_exists(conn, hub_id):
                return hub_id
            # Matched a project keyword but hub row is absent — keep looking.
    return None


def _tag_tokens(tags: Optional[Sequence[str]], category: Optional[str]) -> Set[str]:
    """Whole tokens from tags/category — never raw substring haystacks.

    For ``subject:notebook`` yields {subject:notebook, subject, notebook,
    notebook with -/_ variants} — not the substring ``note``.
    For ``hobby:trading-cards`` yields the compound ``trading-cards`` (and
    underscore form) but NOT bare ``trading``, so trading-card hobbies do
    not false-positive onto an unrelated project hub.
    """
    tokens: Set[str] = set()

    def _add_segment(seg: str) -> None:
        seg = seg.strip().lower()
        if not seg:
            return
        tokens.add(seg)
        # Normalize hyphen/underscore so neural-vault matches neural_vault.
        if "-" in seg or "_" in seg:
            tokens.add(seg.replace("-", "_"))
            tokens.add(seg.replace("_", "-"))
        # Space-separated multi-word segments ("client work", "neural vault")
        # also register as a single token already; nothing more to split.

    if category:
        _add_segment(str(category))

    for raw in tags or []:
        t = str(raw).strip().lower()
        if not t:
            continue
        tokens.add(t)  # full tag as written
        # Split on colon / whitespace only — keep hyphenated compounds whole.
        for part in _TOKEN_SPLIT.split(t):
            _add_segment(part)

    return tokens


def _keyword_matches(keyword: str, tokens: Set[str]) -> bool:
    """True when the keyword equals a whole token (or its -/_ normal form)."""
    kw = keyword.strip().lower()
    if not kw:
        return False
    if kw in tokens:
        return True
    # Keywords with spaces already stored as multi-word tokens when present.
    if "-" in kw or "_" in kw:
        if kw.replace("-", "_") in tokens or kw.replace("_", "-") in tokens:
            return True
    return False


def _note_exists(conn: sqlite3.Connection, note_id: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM notes WHERE id = ? LIMIT 1", (note_id,)
    ).fetchone()
    return row is not None


def _distance_to_strength(distance: float) -> float:
    """Map L2 distance → strength in [0.3, 0.7]. Closer = stronger."""
    # At d=0 → 0.7; at d=threshold → 0.3; beyond clamps to 0.3.
    t = min(max(float(distance), 0.0) / SEMANTIC_DISTANCE_THRESHOLD, 1.0)
    return round(0.7 - 0.4 * t, 4)
