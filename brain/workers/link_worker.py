# brain/workers/link_worker.py
"""Synaptic link discovery worker — ports daemon/neural_vault_daemon.py logic to brain.db."""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from brain.config import (
    LINK_INTERVAL,
    VAULT_DIR,
)
from brain.database import (
    DatabaseSwappedError,
    get_connection,
    read_query,
    write_query,
)

logger = logging.getLogger("links")

# Thresholds (matching proven daemon values)
NLP_SIM_THRESHOLD = 0.25
EMBEDDING_SIM_THRESHOLD = 0.5
MIN_SHARED_NOUNS = 2
MAX_NEW_NOTES_PER_RUN = 200
# P7: sqlite-vec KNN candidate gathering. Top-K=30 caps the per-source
# inner loop at 30 regardless of the number of stored notes. Distance <= 1.0 maps to
# cosine similarity >= 0.5 for unit-norm embeddings (1 - d^2/2).
KNN_TOP_K = 30
KNN_DISTANCE_THRESHOLD = 1.0
# Hard cap: refuse to create new auto-links when either endpoint already has
# this many connections. Prevents hub explosion. 80 is well past useful for a
# graph viewer but leaves headroom for genuine hubs like personality nodes.
MAX_LINKS_PER_NODE = 80
# Notes flagged as auto-aggregated topic summaries (notes.is_cluster=1) are
# excluded as both source and target of NLP-derived auto-links. Their
# kitchen-sink vocabulary fuzzy-matches everything and used to produce
# 8000+ degree wildcards (the April 2026 explosion). The category-based
# check is kept as a fallback for any unmigrated rows.
EXCLUDED_AUTO_LINK_CATEGORIES = frozenset({"cluster", "clusters", "artifact", "unsorted"})

TYPED_RELATIONS = frozenset(
    {"solution_to", "superseded_by", "contradicts", "applies_to", "anchors"}
)

RELATION_SYNAPTIC_WEIGHTS = {
    "solution_to": 2.5,
    "applies_to": 2.0,
    "superseded_by": 1.5,
    "contradicts": 1.5,
    "anchors": 1.5,
    "derives_from": 1.2,
    "references": 1.1,
    "related_to": 1.0,
}

# Untyped auto-links stop at this per-node count; typed edges remain
# governed only by MAX_LINKS_PER_NODE.
MAX_RELATED_LINKS_PER_NODE = 20


def _related_degree_map_from_rows(rows) -> Dict[str, int]:
    """Count ``related_to`` degree per node from (source_id, target_id) rows."""
    counts: Dict[str, int] = {}
    for row in rows or []:
        try:
            source_id, target_id = row[0], row[1]
        except Exception:  # noqa: BLE001
            try:
                source_id, target_id = row["source_id"], row["target_id"]
            except Exception:  # noqa: BLE001
                continue
        counts[source_id] = counts.get(source_id, 0) + 1
        counts[target_id] = counts.get(target_id, 0) + 1
    return counts


def _can_create_related_link(
    related_map: Dict[str, int],
    source_id: str,
    target_id: str,
    limit: int = MAX_RELATED_LINKS_PER_NODE,
) -> bool:
    return (
        related_map.get(source_id, 0) < limit
        and related_map.get(target_id, 0) < limit
    )

# State file for tracking last run (simple, no extra table needed)
_STATE_FILE = VAULT_DIR / ".state" / "link_worker_last_run"

# Per-process run ID. Stamped into links.created_by_run_id so a bad batch
# can be reverted with `DELETE FROM links WHERE created_by_run_id = ?`.
_RUN_ID = f"link_worker-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


# ---------------------------------------------------------------------------
# spaCy helpers — lazy-loaded to avoid import errors if not installed
# ---------------------------------------------------------------------------

_nlp = None

COMMON_WORDS = frozenset({
    "file", "code", "system", "data", "time", "thing", "way", "work",
    "part", "place", "case", "point", "fact", "issue", "problem",
    "number", "group", "result", "level", "line", "end", "type",
    "change", "state", "value", "name", "area", "example", "use",
    "note", "step", "need", "set", "key", "list", "item", "day",
    "user", "mode", "run", "lot", "bit", "version", "option",
    "author", "commit", "date", "detail", "files", "repository",
    "subject", "hash", "branch", "merge", "pull", "push", "tag",
    "app", "api", "component", "module", "function", "method",
    "class", "object", "string", "return", "error", "response",
    "request", "route", "path", "page", "src", "test", "config",
    "update", "add", "remove", "create", "delete", "get", "post",
    "fix", "bug", "feature", "refactor", "style", "build",
    "owner", "codebase", "project", "package", "dependency",
})


def _get_nlp():
    """Lazy-load spaCy model."""
    global _nlp
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
        except Exception as e:
            logger.warning("spaCy not available, NLP linking disabled: %s", e)
            return None
    return _nlp


def _strip_markdown(text: str) -> str:
    """Remove markdown formatting and URLs."""
    import re
    text = re.sub(r'---\s*\n.*?\n---\s*\n', '', text, count=1, flags=re.DOTALL)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'\[\[([^\]]+)\]\]', r'\1', text)
    text = re.sub(r'[#*`~>\-|]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _extract_weighted_tokens(text: str) -> Dict[str, float]:
    """Extract POS-weighted token lemmas. Returns {lemma: max_weight}."""
    nlp = _get_nlp()
    if nlp is None:
        return {}
    clean = _strip_markdown(text)[:10_000]
    doc = nlp(clean)
    pos_weights = {"NOUN": 1.0, "PROPN": 1.0, "VERB": 0.7, "ADJ": 0.4}
    tokens: Dict[str, float] = {}
    for tok in doc:
        if tok.pos_ not in pos_weights:
            continue
        if tok.is_stop or len(tok.lemma_) < 3:
            continue
        lemma = tok.lemma_.lower()
        weight = pos_weights[tok.pos_]
        tokens[lemma] = max(tokens.get(lemma, 0.0), weight)
    return tokens


def _compute_weighted_similarity(
    tokens_a: Dict[str, float], tokens_b: Dict[str, float]
) -> float:
    """Weighted Jaccard similarity: sum(min weights) / sum(max weights)."""
    all_keys = set(tokens_a) | set(tokens_b)
    if not all_keys:
        return 0.0
    min_sum = sum(min(tokens_a.get(k, 0.0), tokens_b.get(k, 0.0)) for k in all_keys)
    max_sum = sum(max(tokens_a.get(k, 0.0), tokens_b.get(k, 0.0)) for k in all_keys)
    return min_sum / max_sum if max_sum > 0 else 0.0


def _extract_shared_nouns(text_a: str, text_b: str) -> List[str]:
    """Extract shared NOUN/PROPN lemmas between two texts, minus common words."""
    nlp = _get_nlp()
    if nlp is None:
        return []

    def _nouns(text: str) -> set:
        clean = _strip_markdown(text)[:10_000]
        doc = nlp(clean)
        return {
            tok.lemma_.lower()
            for tok in doc
            if tok.pos_ in ("NOUN", "PROPN")
            and not tok.is_stop
            and len(tok.lemma_) >= 3
        }

    nouns_a = _nouns(text_a)
    nouns_b = _nouns(text_b)
    shared = (nouns_a & nouns_b) - COMMON_WORDS
    return sorted(shared)[:5]


# ---------------------------------------------------------------------------
# Embedding helpers (P7: sqlite-vec KNN replaces in-Python cosine sweep)
# ---------------------------------------------------------------------------

def _vec_has_index() -> bool:
    """Cheap probe: does vec_chunks_v2 exist and contain rows?"""
    try:
        conn = get_connection()
        n = conn.execute("SELECT COUNT(*) FROM vec_chunks_v2").fetchone()[0]
        return n > 0
    except Exception as e:
        logger.debug("vec_chunks_v2 not available: %s", e)
        return False


def _vec_knn_candidates(note_id: str, k: int = KNN_TOP_K) -> List[Tuple[str, float]]:
    """Return top-K nearest notes for *note_id* via sqlite-vec.

    Returns [(candidate_id, l2_distance)] sorted ascending. Empty list if
    the source has no embedding or sqlite-vec is unavailable. We pull the
    note's stored embedding and re-feed it to MATCH instead of recomputing
    from the body — vec_chunks_v2 is the canonical embedding store.

    Uses the shared k-ladder (brain.utils.vec_knn) so intermittent
    sqlite-vec 0.1.1 OperationalError does not silently force FTS fallback.
    Thresholds / NLP gates are unchanged — only reliability of KNN improves.
    """
    try:
        from brain.utils.vec_knn import vec_knn

        conn = get_connection()
        row = conn.execute(
            "SELECT embedding FROM vec_chunks_v2 WHERE note_id = ? LIMIT 1",
            (note_id,),
        ).fetchone()
        if not row:
            return []
        emb = row[0]
        # sqlite-vec accepts JSON-list strings; some installs store as bytes
        # (4 bytes per float). Normalise to JSON.
        if isinstance(emb, bytes):
            import struct
            dim = len(emb) // 4
            emb = json.dumps(list(struct.unpack(f"{dim}f", emb)))
        elif isinstance(emb, list):
            emb = json.dumps(emb)
        # else: str passthrough
        # +1 because the source matches itself; ladder retries smaller k.
        rows = vec_knn(conn, emb, k + 1)
        return [(r[0], r[1]) for r in rows if r[0] != note_id][:k]
    except Exception as e:
        logger.debug("vec KNN failed for %s: %s", note_id, e)
        return []


def _get_fts_candidates(note_id: str, body: str, limit: int = 50) -> List[str]:
    """Fall back to FTS5 to find candidate notes similar to the given note."""
    import re
    # Extract key terms from body for FTS query
    words = re.findall(r'\b[a-zA-Z]{4,}\b', _strip_markdown(body)[:2000])
    if not words:
        return []
    # Use top 10 most common words as OR query
    from collections import Counter
    top_words = [w for w, _ in Counter(words).most_common(10)]
    # P5: phrase-quote each token (already alpha-only here, so no colons,
    # but keep the pattern for safety) and order by weighted bm25.
    fts_query = " OR ".join('"' + w + '"' for w in top_words)
    try:
        rows = read_query(
            """SELECT note_id, bm25(chunks, 8.0, 4.0, 1.5) AS rank
               FROM chunks WHERE chunks MATCH ?
               ORDER BY rank LIMIT ?""",
            (fts_query, limit),
        )
        return [r["note_id"] for r in rows if r["note_id"] != note_id]
    except Exception as e:
        logger.debug("FTS fallback failed: %s", e)
        return []


# ---------------------------------------------------------------------------
# State management
# ---------------------------------------------------------------------------

def _read_last_run() -> Optional[datetime]:
    """Read last successful run timestamp from worker_state. P8: pre-P8
    this lived in vault/.state/link_worker_last_run; the file path is now
    a fallback for one-time migration if a recreated container loses the
    state row.
    """
    from brain.workers._state_helper import get_watermark
    ts = get_watermark("link_worker")
    if ts is not None:
        return ts
    # P8 transitional fallback: if the DB row isn't there yet, try the
    # legacy file once. After the next _save_last_run the DB has it.
    try:
        if _STATE_FILE.exists():
            txt = _STATE_FILE.read_text().strip()
            dt = datetime.fromisoformat(txt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
    except (ValueError, OSError) as e:
        logger.debug("Could not read legacy last_run file: %s", e)
    return None


def _save_last_run() -> None:
    """Save current timestamp + run summary into worker_state."""
    from brain.workers._state_helper import save_watermark
    save_watermark("link_worker", payload={"run_id": _RUN_ID})


# ---------------------------------------------------------------------------
# Link strength helpers
# ---------------------------------------------------------------------------

def _map_similarity_to_base_strength(sim: float) -> float:
    """Map NLP similarity (0.25-1.0) to base_strength (0.3-0.9)."""
    # Linear interpolation: 0.25 -> 0.3, 1.0 -> 0.9
    clamped = max(0.25, min(1.0, sim))
    return 0.3 + (clamped - 0.25) * (0.9 - 0.3) / (1.0 - 0.25)


# ---------------------------------------------------------------------------
# Core discovery
# ---------------------------------------------------------------------------

def _get_existing_links() -> set:
    """Get all existing link pairs as a set of (source, target) tuples."""
    rows = read_query("SELECT source_id, target_id FROM links")
    pairs = set()
    for r in rows:
        pairs.add((r["source_id"], r["target_id"]))
        pairs.add((r["target_id"], r["source_id"]))
    return pairs


def _get_existing_applies_to_links() -> set:
    """Get existing applies_to pairs so generic anchors do not block typed skill links."""
    try:
        rows = read_query(
            "SELECT source_id, target_id FROM links WHERE relation = 'applies_to'"
        )
    except Exception:  # noqa: BLE001
        return set()
    pairs = set()
    for r in rows:
        if "source_id" in r and "target_id" in r:
            pairs.add((r["source_id"], r["target_id"]))
            pairs.add((r["target_id"], r["source_id"]))
    return pairs


async def run_link_discovery() -> int:
    """Run one link discovery cycle. Returns number of new links created."""
    logger.info("=== Link discovery starting ===")

    # 1. Get all notes (include category + is_cluster for auto-link exclusion).
    all_notes = read_query(
        "SELECT id, title, body, category, is_cluster, updated_at, created_at FROM notes"
    )
    if not all_notes:
        logger.info("No notes in database")
        return 0

    note_map = {n["id"]: n for n in all_notes}
    all_ids = list(note_map.keys())
    total = len(all_ids)
    logger.info("Total notes: %d", total)

    # 2. Determine which notes are new/modified since last run
    last_run = _read_last_run()
    if last_run:
        new_ids = []
        for nid, note in note_map.items():
            ts = note.get("updated_at") or note.get("created_at")
            if ts:
                try:
                    note_dt = datetime.fromisoformat(ts)
                    if note_dt.tzinfo is None:
                        note_dt = note_dt.replace(tzinfo=timezone.utc)
                    if note_dt > last_run:
                        new_ids.append(nid)
                except ValueError:
                    pass
        logger.info("Notes modified since last run: %d", len(new_ids))
    else:
        # First run — sample a batch
        import random
        new_ids = random.sample(all_ids, min(MAX_NEW_NOTES_PER_RUN, total))
        logger.info("First run, sampling %d notes", len(new_ids))

    # Cap to MAX_NEW_NOTES_PER_RUN
    if len(new_ids) > MAX_NEW_NOTES_PER_RUN:
        import random
        new_ids = random.sample(new_ids, MAX_NEW_NOTES_PER_RUN)
        logger.info("Capped to %d new notes", MAX_NEW_NOTES_PER_RUN)

    if not new_ids:
        logger.info("No new notes to link")
        _save_last_run()
        return 0

    # 3. Probe sqlite-vec — actual KNN happens per-source (no Python-side load).
    has_embeddings = _vec_has_index()
    logger.info("Embeddings available: %s", has_embeddings)

    # 4. Load existing links to avoid duplicates + per-node degree counts.
    # P14: degree_map was an O(M) Python loop over every link row. At 100K
    # links that's 100K dict lookups + 200K iterator hops in Python; SQLite
    # does the same aggregation in C in a fraction of the time.
    existing_pairs = _get_existing_links()
    existing_applies_to = _get_existing_applies_to_links()
    logger.info("Existing link pairs: %d", len(existing_pairs) // 2)
    degree_map: Dict[str, int] = {}
    for rel_row in read_query(
        """SELECT id, SUM(c) AS deg FROM (
               SELECT source_id AS id, COUNT(*) AS c FROM links GROUP BY source_id
               UNION ALL
               SELECT target_id AS id, COUNT(*) AS c FROM links GROUP BY target_id
           ) GROUP BY id"""
    ):
        degree_map[rel_row["id"]] = rel_row["deg"]
    related_map: Dict[str, int] = {}
    for rel_row in read_query(
        """SELECT id, SUM(c) AS deg FROM (
               SELECT source_id AS id, COUNT(*) AS c FROM links
                WHERE relation = 'related_to' GROUP BY source_id
               UNION ALL
               SELECT target_id AS id, COUNT(*) AS c FROM links
                WHERE relation = 'related_to' GROUP BY target_id
           ) GROUP BY id"""
    ):
        related_map[rel_row["id"]] = rel_row["deg"]

    # 5. Check if spaCy is available
    nlp = _get_nlp()
    if nlp is None:
        logger.error("spaCy not available — cannot compute NLP similarity. Aborting.")
        _save_last_run()
        return 0

    # 6. Pre-compute NLP tokens for new notes
    logger.info("Extracting NLP tokens for %d new notes...", len(new_ids))
    new_tokens: Dict[str, Dict[str, float]] = {}
    for nid in new_ids:
        body = note_map[nid].get("body", "")
        title = note_map[nid].get("title", "")
        new_tokens[nid] = _extract_weighted_tokens(f"{title}\n{body}")
        await asyncio.sleep(0)

    # Lazy cache for existing note tokens
    all_tokens: Dict[str, Dict[str, float]] = dict(new_tokens)

    # 7. Compare each new note against all other notes
    new_links = 0
    skipped_threshold = 0
    skipped_nouns = 0
    skipped_no_knn = 0
    skipped_missing_note = 0

    for idx, id_a in enumerate(new_ids):
        if idx > 0 and idx % 50 == 0:
            logger.info("  Progress: %d/%d new notes, %d links so far", idx, len(new_ids), new_links)
            # Yield control periodically to keep asyncio responsive
            await asyncio.sleep(0)

        body_a = note_map[id_a].get("body", "")
        title_a = note_map[id_a].get("title", "")

        # P7: sqlite-vec KNN gives us the top-K nearest neighbors directly
        # from the index. This avoids a full Python scan.
        knn_distance: Dict[str, float] = {}
        if has_embeddings:
            knn = _vec_knn_candidates(id_a, k=KNN_TOP_K)
            if knn:
                knn_distance = {c: d for c, d in knn if d <= KNN_DISTANCE_THRESHOLD}
                candidates = list(knn_distance)
            else:
                # Source note has no embedding yet — fall back to FTS.
                candidates = _get_fts_candidates(id_a, body_a, limit=100)
                skipped_no_knn += 1
        else:
            # sqlite-vec unavailable in this env — FTS-only mode.
            candidates = _get_fts_candidates(id_a, body_a, limit=100)

        # P4: is_cluster is the canonical exclusion flag; category check is
        # a fallback for any rows the backfill missed.
        if note_map[id_a].get("is_cluster"):
            continue
        cat_a = (note_map[id_a].get("category") or "").strip().lower()
        if cat_a in EXCLUDED_AUTO_LINK_CATEGORIES:
            continue
        if degree_map.get(id_a, 0) >= MAX_LINKS_PER_NODE:
            continue
        # No source-side related_to gate here: skill <-> problem/solution
        # applies_to edges bypass MAX_RELATED_LINKS_PER_NODE (per-candidate
        # gate below decides); other pairs are gated per candidate.

        for id_b in candidates:
            if id_a == id_b:
                continue

            # FTS / vec candidate may reference a note_id that has no row in
            # `notes` (incomplete test cleanup leaves dangling chunks/vec rows).
            # Skip silently — these rows can't form valid links anyway.
            tgt = note_map.get(id_b)
            if not tgt:
                skipped_missing_note += 1
                continue

            # Target-side cluster + degree-cap gates.
            if tgt.get("is_cluster"):
                continue
            cat_b = (tgt.get("category") or "").strip().lower()
            if cat_b in EXCLUDED_AUTO_LINK_CATEGORIES:
                continue
            if degree_map.get(id_b, 0) >= MAX_LINKS_PER_NODE:
                continue
            if degree_map.get(id_a, 0) >= MAX_LINKS_PER_NODE:
                # Source got saturated mid-loop; stop iterating its candidates.
                break
            is_skill_pair = (
                cat_a == "skill" and cat_b in ("problem", "solution")
            ) or (
                cat_b == "skill" and cat_a in ("problem", "solution")
            )
            # Skill pairs check for an existing applies_to edge rather than any
            # generic related_to anchor so typed skill links can still be created.
            if is_skill_pair:
                if (id_a, id_b) in existing_applies_to:
                    continue
            elif (id_a, id_b) in existing_pairs:
                continue
            if not is_skill_pair and not _can_create_related_link(
                related_map, id_a, id_b
            ):
                continue

            # P7: with KNN the candidate set is already filtered by distance,
            # but pull the cached value so it lands in evidence_json on insert.
            emb_distance = knn_distance.get(id_b)

            # Lazy-load NLP tokens for id_b
            if id_b not in all_tokens:
                body_b = tgt.get("body", "")
                title_b = tgt.get("title", "")
                all_tokens[id_b] = _extract_weighted_tokens(f"{title_b}\n{body_b}")

            # NLP similarity
            nlp_sim = _compute_weighted_similarity(all_tokens[id_a], all_tokens[id_b])
            if nlp_sim < NLP_SIM_THRESHOLD:
                skipped_threshold += 1
                continue

            # Shared nouns check — require 2+ meaningful concepts
            shared = _extract_shared_nouns(
                f"{title_a}\n{body_a}",
                f"{tgt.get('title', '')}\n{tgt.get('body', '')}",
            )
            if len(shared) < MIN_SHARED_NOUNS:
                skipped_nouns += 1
                continue

            # P3: relation goes into the enum, the discovered noun list
            # lives in evidence_json. Provenance = 'hebbian' so tier_worker
            # can downweight noisy worker-derived edges.
            base_strength = _map_similarity_to_base_strength(nlp_sim)
            now = datetime.now(timezone.utc).isoformat()
            ev: Dict[str, object] = {
                "shared_nouns": shared,
                "nlp_sim": round(nlp_sim, 4),
            }
            if emb_distance is not None:
                ev["vec_distance"] = round(emb_distance, 4)
            evidence = json.dumps(ev, separators=(",", ":"))

            if is_skill_pair:
                edge_source, edge_target = (
                    (id_a, id_b) if cat_a == "skill" else (id_b, id_a)
                )
                edge_relation = "applies_to"
            else:
                edge_source, edge_target = id_a, id_b
                edge_relation = "related_to"

            try:
                write_query(
                    """INSERT OR IGNORE INTO links
                       (source_id, target_id, relation, base_strength,
                        reinforcement, effective_strength, decay_factor,
                        traversal_count, created_at,
                        provenance, evidence_json, created_by_run_id)
                       VALUES (?, ?, ?, ?, 0.0, ?, 1.0, 0, ?,
                               'hebbian', ?, ?)""",
                    (
                        edge_source, edge_target, edge_relation,
                        base_strength, base_strength, now,
                        evidence, _RUN_ID,
                    ),
                )
                # Track in local sets to avoid duplicates within this run
                existing_pairs.add((id_a, id_b))
                existing_pairs.add((id_b, id_a))
                if is_skill_pair:
                    existing_applies_to.add((id_a, id_b))
                    existing_applies_to.add((id_b, id_a))
                degree_map[id_a] = degree_map.get(id_a, 0) + 1
                degree_map[id_b] = degree_map.get(id_b, 0) + 1
                if edge_relation == "related_to":
                    related_map[id_a] = related_map.get(id_a, 0) + 1
                    related_map[id_b] = related_map.get(id_b, 0) + 1
                new_links += 1
            except DatabaseSwappedError:
                # NOT a duplicate. The write was rolled back because the
                # database file was swapped (or its identity became
                # unverifiable). Swallowing it here would hide the loss AND
                # advance this pass's watermark past these notes, excluding
                # them from every future pass. Abort the pass instead so the
                # watermark is not advanced.
                logger.error(
                    "link pass aborting: database swapped mid-run; watermark NOT advanced"
                )
                raise
            except Exception as e:
                logger.debug("Link insert error (likely duplicate): %s", e)

    logger.info("New links created: %d", new_links)
    logger.info("Skipped (no KNN candidates): %d", skipped_no_knn)
    logger.info("Skipped (below NLP threshold): %d", skipped_threshold)
    logger.info("Skipped (insufficient shared nouns): %d", skipped_nouns)
    if skipped_missing_note:
        logger.warning(
            "Skipped (candidate has no row in `notes`): %d — dangling chunks/vec rows; "
            "consider cleaning vec_chunks_v2/chunks of orphan note_ids",
            skipped_missing_note,
        )

    # 8. Apply decay to all links (batched executemany — same math as
    # brain.api.links.apply_decay; the local N-UPDATE loop was removed).
    from brain.api.links import apply_decay

    decay_result = await apply_decay()
    logger.info("Decay applied to %d links", decay_result.get("updated", 0))

    # Save last run. The static graph export is not written from this worker.
    _save_last_run()

    # Report orphan status
    orphan_count = _count_orphans()
    logger.info("Remaining orphans (0 connections): %d", orphan_count)

    logger.info("=== Link discovery complete ===")
    return new_links


def _count_orphans() -> int:
    """Count notes with zero links."""
    rows = read_query("""
        SELECT COUNT(*) as cnt FROM notes n
        WHERE NOT EXISTS (SELECT 1 FROM links WHERE source_id = n.id)
          AND NOT EXISTS (SELECT 1 FROM links WHERE target_id = n.id)
    """)
    return rows[0]["cnt"] if rows else 0


# ---------------------------------------------------------------------------
# Async loop (registered in scheduler)
# ---------------------------------------------------------------------------

async def link_loop() -> None:
    """Run link discovery on a schedule."""
    from brain.workers._boot import wait_for_health_bind
    await wait_for_health_bind()
    while True:
        try:
            new_links = await run_link_discovery()
            logger.info("Link cycle complete: %d new links", new_links)
        except Exception as e:
            logger.error("Link worker error: %s", e, exc_info=True)
        await asyncio.sleep(LINK_INTERVAL)
