# brain/api/search.py
"""Hybrid BM25 + vector search with synaptic re-ranking."""
from __future__ import annotations

import asyncio
from collections import deque
import json
import logging
import math
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set

from fastapi import APIRouter, Header

from brain.api.freshness import evaluate_freshness
from brain.api.ingest import _bearer_matches
from brain.api.ledger import log_recall_event
from brain.api.outcomes import normalize_agent_id
from brain.access import current_employee_identity, marks_note_access, note_visible
from brain.auth_company import company_vault_enabled
from brain.database import get_connection, read_query
from brain.models import SearchRequest, SearchResponseV2, SearchResult
from brain.note_visibility import retracted_ids
from brain.rights import response_rights

from brain.utils.embeddings import embed
from brain.utils.jev import redact_jev_secrets, score_relevance
from brain.workers.categorization_worker import LATEST_JOB_ORDER_BY_SQL
from brain.utils.vec_knn import (  # noqa: F401 — re-export for lint/tests
    _VEC_HEALTH,
    vec_health,
    vec_knn as _vec_knn,
)

router = APIRouter(prefix="/search", tags=["search"])

logger = logging.getLogger("search")

# Cold-start ranking: a note is boosted for this many days after creation so
# freshly-captured knowledge (which has baseline strength and zero links yet)
# is findable instead of buried under established, heavily-linked notes.
_FRESHNESS_WINDOW_DAYS = 14.0

# Kind utility priors: durable, proven kinds outrank raw captures at equal
# text match. Applied only when the caller did not filter to a category.
KIND_UTILITY_WEIGHTS: Dict[str, float] = {
    "preference": 1.25,
    "lesson": 1.20,
    "skill": 1.20,
    "solution": 1.20,
    "procedure": 1.20,
    "decision": 1.15,
    "reference": 1.00,
    "tool": 1.00,
    "implementation": 1.00,
    "entity": 1.00,
    "insight": 1.00,
    "problem": 0.90,
    "finding": 0.90,
    "plan": 0.80,
    "handoff": 0.80,
    "artifact": 0.55,
    "unsorted": 0.55,
    "cluster": 0.55,
}


def _outcome_factor(outcome_score: float, confirmations: int) -> float:
    """Cross-agent consensus boosts positive outcomes; negatives dampen."""
    if outcome_score > 0:
        bonus = 0.12 if confirmations >= 2 else 0.0
        return 1.0 + min(0.40, 0.20 * outcome_score + bonus)
    if outcome_score < 0:
        return max(0.50, 1.0 + 0.35 * outcome_score)
    return 1.0


_JEV_MAX_RERANK_CANDIDATES = 8
_JEV_RERANK_TITLE_CHARS = 300
_JEV_RERANK_BODY_CHARS = 4000


def _ignored_ledger_callers() -> set[str]:
    raw = os.environ.get(
        "RECALL_LEDGER_IGNORE_CALLERS", "lesson-loop-sync,deploy-smoke"
    )
    return {
        part.strip().casefold() for part in raw.split(",") if part.strip()
    }


def _positive_int_env(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


def _float_env(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, str(default)))
    except ValueError:
        return default
    return value if math.isfinite(value) else default


def _positive_float_env(name: str, default: float) -> float:
    value = _float_env(name, default)
    return value if value > 0 else default


_JEV_RERANK_MAX_CALLS = _positive_int_env("JEV_RERANK_MAX_CALLS", 32)
_JEV_RERANK_WINDOW_SECONDS = _positive_float_env(
    "JEV_RERANK_WINDOW_SECONDS", 60.0
)


class _JevRerankRateLimiter:
    """Process-local sliding-window budget for individual provider calls."""

    def __init__(
        self,
        *,
        max_calls: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_calls = max_calls
        self._window_seconds = window_seconds
        self._clock = clock
        self._calls: Deque[float] = deque()
        self._lock = threading.Lock()

    def try_acquire(self) -> bool:
        now = self._clock()
        cutoff = now - self._window_seconds
        with self._lock:
            while self._calls and self._calls[0] <= cutoff:
                self._calls.popleft()
            if len(self._calls) >= self._max_calls:
                return False
            self._calls.append(now)
            return True


_JEV_RERANK_RATE_LIMIT = _JevRerankRateLimiter(
    max_calls=_JEV_RERANK_MAX_CALLS,
    window_seconds=_JEV_RERANK_WINDOW_SECONDS,
)


def _env_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _jev_rerank_allowed(authorization: Optional[str]) -> bool:
    """Fail closed without changing the baseline search response."""
    if not _env_enabled("JEV_RERANK_ENABLED"):
        return False
    if not os.environ.get("JEV_API_KEY", "").strip():
        return False
    edge_token = os.environ.get("VAULT_API_TOKEN", "").strip()
    return _bearer_matches(
        authorization if isinstance(authorization, str) else None,
        edge_token,
    )


def _freshness(created_at: Optional[str], now: datetime,
               window_days: float = _FRESHNESS_WINDOW_DAYS) -> float:
    """Linear cold-start boost in [0, 1]: 1.0 at creation, 0 after window_days."""
    if not created_at:
        return 0.0
    try:
        dt = datetime.fromisoformat(created_at)
    except ValueError:
        return 0.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    age_days = (now - dt).total_seconds() / 86400.0
    if age_days < 0:
        age_days = 0.0
    return max(0.0, 1.0 - age_days / window_days)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/", response_model=List[SearchResult])
@marks_note_access
async def search(
    req: SearchRequest,
    authorization: Optional[str] = Header(default=None),
) -> List[SearchResult]:
    """Hybrid search with synaptic-aware re-ranking."""
    hits = (await _search_with_ledger(req, authorization, "search")).results
    if company_vault_enabled():
        for hit in hits:
            hit._contract_v3 = True
    return hits


@router.post("/v2", response_model=SearchResponseV2)
@marks_note_access
async def search_v2(
    req: SearchRequest,
    authorization: Optional[str] = Header(default=None),
) -> SearchResponseV2:
    return await _search_with_ledger(req, authorization, "search_v2")


async def _search_with_ledger(
    req: SearchRequest, authorization: Optional[str], trigger: str
) -> SearchResponseV2:
    start = time.monotonic()
    response = SearchResponseV2(results=[], no_match=True)
    response.results = await _ranked_search(req, authorization, response)
    response.no_match = not response.results
    if response.no_match and not response.no_match_reason:
        response.no_match_reason = "no_candidates"
    if (
        not req.record_ledger
        or (req.caller_source or "").strip().casefold()
        in _ignored_ledger_callers()
    ):
        response.recall_event_id = None
    else:
        response.recall_event_id = await asyncio.to_thread(
            log_recall_event,
            req.query,
            session_id=req.session_id,
            caller_source=req.caller_source or "unknown",
            trigger_kind=trigger,
            matched_ids=[hit.note_id for hit in response.results],
            no_match_reason=response.no_match_reason,
            top_raw_vec_sim=response.top_raw_vec_sim,
            top_raw_bm25=response.top_raw_bm25,
            latency_ms=(time.monotonic() - start) * 1000,
        )
    return response


async def _ranked_search(
    req: SearchRequest, authorization: Optional[str], response: SearchResponseV2
) -> List[SearchResult]:
    if (req.category or "").strip().lower() == "skills":
        req.category = "skill"
    reader = current_employee_identity()
    if reader is not None and reader.denied:
        return []

    pool_size = req.limit * 3

    # 1. BM25 full-text search via FTS5.
    # Sanitize query for FTS5: tokens with `:` get parsed as column qualifiers
    # ("no such column: X"); double-quotes break the syntax. Phrase-quote each
    # whitespace-separated token like the proven lint pattern (lint.py:163-172).
    fts_query = _sanitize_fts_query(req.query)
    if not fts_query:
        response.no_match_reason = "empty_query"
        return []

    # P5: fielded chunks (title, body, tags) with explicit bm25 weights.
    # 8.0 / 4.0 / 1.5 surfaces title matches first, then body, then tag-only.
    # Screen retracted and unapproved notes before LIMIT so pending notes cannot
    # displace approved hits from the pool or skew BM25 diagnostics.
    from brain.utils.review_visibility import unapproved_ids

    try:
        bm25_rows = read_query(
            """SELECT note_id, bm25(chunks, 8.0, 4.0, 1.5) AS score
               FROM chunks WHERE chunks MATCH ?
                 AND NOT EXISTS (
                     SELECT 1 FROM notes n
                     WHERE n.id = chunks.note_id
                       AND (n.retracted_at IS NOT NULL
                            OR COALESCE(n.review_status, 'approved') != 'approved')
                 )
               ORDER BY score LIMIT ?""",
            (fts_query, pool_size),
        )
    except sqlite3.OperationalError as exc:
        if "no such column" not in str(exc).lower():
            raise
        try:
            bm25_rows = read_query(
                """SELECT note_id, bm25(chunks, 8.0, 4.0, 1.5) AS score
                   FROM chunks WHERE chunks MATCH ?
                     AND NOT EXISTS (
                         SELECT 1 FROM notes n
                         WHERE n.id = chunks.note_id
                           AND n.retracted_at IS NOT NULL
                     )
                   ORDER BY score LIMIT ?""",
                (fts_query, pool_size),
            )
        except sqlite3.OperationalError as exc2:
            if "no such column" not in str(exc2).lower():
                raise
            bm25_rows = read_query(
                """SELECT note_id, bm25(chunks, 8.0, 4.0, 1.5) AS score
                   FROM chunks WHERE chunks MATCH ?
                   ORDER BY score LIMIT ?""",
                (fts_query, pool_size),
            )
    # bm25() is negative (lower = better), flip to positive for blending.
    bm25_scores: Dict[str, float] = {r["note_id"]: -r["score"] for r in bm25_rows}

    # 2. Vector search via sqlite-vec (retries smaller k on the 0.1.1 KNN bug
    #    instead of silently dropping to BM25-only; see _vec_knn).
    # vec_chunks_v2 uses L2 distance over unit-normalized all-MiniLM-L6-v2
    # vectors: cosine similarity = 1 - (d^2 / 2).
    pending_pad = 0
    try:
        prow = read_query(
            "SELECT COUNT(*) AS c FROM notes WHERE review_status = 'pending' AND retracted_at IS NULL"
        )
        if prow:
            pending_pad = min(int(prow[0].get("c") or 0), 500)
    except Exception:
        pending_pad = 0
    vec_k = pool_size + pending_pad if pending_pad > 0 else pool_size
    query_embedding = embed(req.query)
    conn = get_connection()
    if vec_k > pool_size:
        try:
            vec_rows = _vec_knn(
                conn, query_embedding, vec_k, preferred_fallbacks=(pool_size,)
            )
        except TypeError:
            vec_rows = _vec_knn(conn, query_embedding, vec_k)
    else:
        vec_rows = _vec_knn(conn, query_embedding, vec_k)
    raw_vec_scores: Dict[str, float] = {
        r[0]: max(-1.0, min(1.0, 1.0 - (float(r[1]) ** 2) / 2.0)) for r in vec_rows
    }
    if pending_pad > 0 and raw_vec_scores:
        hidden_vec = unapproved_ids(raw_vec_scores.keys(), read_query) | retracted_ids(
            raw_vec_scores.keys(), read_query
        )
        for hid in hidden_vec:
            raw_vec_scores.pop(hid, None)
    if len(raw_vec_scores) > pool_size:
        top_vec_ids = sorted(raw_vec_scores, key=raw_vec_scores.get, reverse=True)[
            :pool_size
        ]
        vec_scores: Dict[str, float] = {nid: raw_vec_scores[nid] for nid in top_vec_ids}
    else:
        vec_scores = raw_vec_scores

    # Screen before exposing raw maxima. A hidden hit must look like no hit.
    all_ids = set(bm25_scores) | set(vec_scores)
    if req.category or (reader is not None and not reader.admin):
        screened = _bulk_note_meta(list(all_ids))
        all_ids = {
            nid for nid in all_ids if nid in screened
            and (not req.category or screened[nid]["category"] == req.category)
            and (reader is None or reader.admin or note_visible(reader, screened[nid]))
        }
    else:
        all_ids -= retracted_ids(all_ids, read_query)
        all_ids -= unapproved_ids(all_ids, read_query)
    response.top_raw_vec_sim = max((vec_scores[n] for n in all_ids if n in vec_scores), default=None)
    response.top_raw_bm25 = max((bm25_scores[n] for n in all_ids if n in bm25_scores), default=None)
    if not all_ids:
        return []

    # An absent channel cannot pass a zero floor. Reject weak hits before
    # assigning ranks or computing any batch-dependent normalization.
    if req.strict_match:
        min_vec = req.min_vec_sim
        if min_vec is None:
            min_vec = _float_env("SEARCH_MIN_VEC_SIM", 0.30)
        explicit_bm25 = req.min_bm25_score is not None or bool(
            (os.environ.get("SEARCH_MIN_BM25_SCORE") or "").strip()
        )
        min_bm25 = req.min_bm25_score
        if min_bm25 is None:
            min_bm25 = _float_env("SEARCH_MIN_BM25_SCORE", 1.0)
        if not explicit_bm25 and not vec_scores and bm25_scores:
            # SQLite FTS5 bm25() clamps IDF to ~1e-6 on tiny corpora (N < 20),
            # collapsing even exact title matches below 1.0 when vector search
            # is disabled or unindexed. Admit positive FTS5 matches in that
            # tiny-corpus BM25-only regime while keeping strict floors at scale.
            try:
                chunk_count = read_query("SELECT COUNT(*) AS c FROM chunks")[0]["c"]
            except Exception:
                chunk_count = 20
            if chunk_count < 20:
                min_bm25 = 0.0
        all_ids = {
            nid for nid in all_ids
            if (nid in vec_scores and vec_scores[nid] >= min_vec)
            or (nid in bm25_scores and (
                bm25_scores[nid] > 0.0 if min_bm25 == 0.0 and not explicit_bm25 else bm25_scores[nid] >= min_bm25
            ))
        }
        if not all_ids:
            response.no_match_reason = "below_threshold"
            return []

    # 3. Reciprocal Rank Fusion (RRF)
    # Pre-compute ranks (1-indexed; absent = penalty rank)
    bm25_ranked = sorted((n for n in bm25_scores if n in all_ids), key=bm25_scores.get, reverse=True)
    bm25_rank_map: Dict[str, int] = {nid: i + 1 for i, nid in enumerate(bm25_ranked)}

    vec_ranked = sorted((n for n in vec_scores if n in all_ids), key=vec_scores.get, reverse=True)
    vec_rank_map: Dict[str, int] = {nid: i + 1 for i, nid in enumerate(vec_ranked)}

    k = 60  # RRF constant
    fused: Dict[str, float] = {}
    for nid in all_ids:
        br = bm25_rank_map.get(nid, 100)
        vr = vec_rank_map.get(nid, 100)
        fused[nid] = 1.0 / (k + br) + 1.0 / (k + vr)

    # 4. Strength + synaptic + freshness re-ranking
    # Bulk-fetch strength for all candidates in ONE query (was N+1).
    # P12 scaling: at 100K notes the per-id loop dominated wall time.
    id_list = list(all_ids)
    strength_map: Dict[str, float] = _bulk_strengths(id_list)
    # Guard against div-by-zero if every candidate has strength 0 (decayed).
    max_strength = max(strength_map.values(), default=1.0) or 1.0

    # Bulk-fetch synaptic scores in ONE query (was K queries).
    synaptic_cache: Dict[str, float] = _bulk_synaptic_scores(id_list)
    # Freshness needs creation timestamps for every candidate.
    created_map: Dict[str, str] = _bulk_created_at(id_list)
    categorization_map = _bulk_categorization(id_list)

    # Cold-start fix: the raw RRF score lives in ~[0.006, 0.033], so the old
    # `fused*0.3` term was ~40x smaller in magnitude than `str_norm*0.4` — text
    # relevance was effectively ignored and a perfect BM25/vec match on a fresh
    # note sank to the bottom. Normalize RRF to [0, 1] so its weight is real,
    # and add a freshness term so new notes (baseline strength, zero links) are
    # findable. Weights: text leads, strength/synaptic rank established notes,
    # freshness compensates cold-start.
    max_rrf = max(fused.values()) if fused else 1.0
    now = datetime.now(timezone.utc)
    outcomes = _bulk_outcomes(id_list, now)
    freshness_rows = _bulk_freshness(id_list)
    states = {}
    for nid in fused:
        rrf_norm = fused[nid] / max_rrf if max_rrf else 0.0
        str_norm = strength_map.get(nid, 4.0) / max_strength
        syn = synaptic_cache.get(nid, 0.0)
        fresh = _freshness(created_map.get(nid), now)
        states[nid] = evaluate_freshness({
            **freshness_rows.get(nid, {}),
            "created_at": created_map.get(nid),
            "strength": strength_map.get(nid, 4.0),
            "synaptic_score": syn,
        }, now)
        dampening = {"expired": 0.55, "stale": 0.85}.get(states[nid]["freshness_band"], 1.0)
        outcome_score, confirmations = outcomes.get(nid, (0.0, 0))
        cat_status = categorization_map.get(nid, {}).get("status", "completed")
        status_factor = _categorization_status_factor(
            cat_status, categorization_map.get(nid, {}).get("note_category")
        )
        if req.category is None:
            kind_category = (
                freshness_rows.get(nid, {}).get("category")
                or categorization_map.get(nid, {}).get("note_category")
            )
            kind_weight = KIND_UTILITY_WEIGHTS.get(kind_category or "", 1.0)
        else:
            kind_weight = 1.0
        fused[nid] = (
            rrf_norm * 0.4 + str_norm * 0.25 + syn * 0.15 + fresh * 0.20
        ) * status_factor * dampening * _outcome_factor(outcome_score, confirmations) * kind_weight

    # 4b. 1-hop typed edges: solution_to / superseded_by / contradicts.
    # Superseded notes are dampened and their canonical replacement is
    # promoted into fused (when visible) so callers receive the newer note.
    typed_edges = _bulk_typed_edges(id_list)
    typed_meta: Dict[str, dict] = {}
    if typed_edges:
        other_ids: Set[str] = set()
        for _entry in typed_edges.values():
            other_ids.update(_entry.get("solution_to") or [])
            if _entry.get("superseded_by"):
                other_ids.add(_entry["superseded_by"])
            other_ids.update(_entry.get("contradicts") or [])
            other_ids.update(_entry.get("applies_to") or [])
        other_meta = _bulk_note_meta(sorted(other_ids)) if other_ids else {}

        def _visible_other(oid: str) -> bool:
            return oid in other_meta and (
                reader is None or note_visible(reader, other_meta[oid])
            )

        def _resolve_superseded_target(start_id: str) -> str | None:
            """Follow visible superseded_by hops (max 5), aborting on cycles,
            unreadable intermediates, or unfinished chains past the hop cap."""
            visited: Set[str] = {start_id}
            current = start_id
            for _ in range(5):
                nxt = (typed_edges.get(current) or {}).get("superseded_by")
                if not nxt:
                    return current if current != start_id else None
                if nxt in visited:
                    return None  # Cycle detected: do not dampen/promote cycle nodes.
                if nxt not in other_meta:
                    other_meta.update(_bulk_note_meta([nxt]))
                if not _visible_other(nxt):
                    return None  # Never traverse through an unreadable intermediate note.
                visited.add(nxt)
                current = nxt
                if current not in typed_edges:
                    hop_edges = _bulk_typed_edges([current])
                    if hop_edges:
                        typed_edges.update(hop_edges)
            # If the hop-5 node still has a successor, it is itself obsolete; refuse to promote it.
            if (typed_edges.get(current) or {}).get("superseded_by"):
                return None
            return current if current != start_id else None

        pre_scores = dict(fused)
        for nid in list(fused):
            entry = typed_edges.get(nid)
            if not entry:
                continue
            hit_meta: Dict[str, Any] = {}
            hit_category = (
                freshness_rows.get(nid, {}).get("category")
                or categorization_map.get(nid, {}).get("note_category")
            )
            # superseded_by: this note is the source (old), target is the
            # terminal active replacement.
            target_id = _resolve_superseded_target(nid)
            if target_id and _visible_other(target_id):
                hit_meta["superseded_by"] = target_id
                pre_dampen = pre_scores[nid]
                fused[nid] = pre_dampen * 0.40
                target_cat = other_meta[target_id].get("category")
                category_ok = not req.category or target_cat == req.category
                if category_ok:
                    if target_id in fused:
                        # Existing hit inherits at least the superseded note's relevance.
                        fused[target_id] = max(fused[target_id], pre_dampen)
                    elif not req.strict_match or pre_dampen > 0.0:
                        # Promote visible, category-matching canonical replacement at
                        # the superseded note's pre-dampen score (never inventing an
                        # artificial score floor above the query's actual match).
                        fused[target_id] = pre_dampen
                        synaptic_cache.setdefault(target_id, synaptic_cache.get(nid, 0.0))
                        strength_map[target_id] = _bulk_strengths([target_id]).get(
                            target_id, 4.0
                        )
                        created_map[target_id] = _bulk_created_at([target_id]).get(
                            target_id, created_map.get(nid)
                        )
                        freshness_rows[target_id] = _bulk_freshness([target_id]).get(
                            target_id, {}
                        )
                        categorization_map[target_id] = _bulk_categorization(
                            [target_id]
                        ).get(
                            target_id,
                            {"status": "completed", "confidence": None},
                        )
                        states[target_id] = evaluate_freshness(
                            {
                                **freshness_rows.get(target_id, {}),
                                "created_at": created_map.get(target_id),
                                "strength": strength_map.get(target_id, 4.0),
                                "synaptic_score": synaptic_cache.get(target_id, 0.0),
                            },
                            now,
                        )
            # solution_to: attach visible solutions to a problem hit.
            if hit_category == "problem":
                resolved_by = []
                for oid in entry.get("solution_to") or []:
                    if len(resolved_by) >= 2:
                        break
                    if not _visible_other(oid):
                        continue
                    sol = other_meta[oid]
                    if sol.get("category") not in ("solution", "lesson", "procedure"):
                        continue
                    resolved_by.append(
                        {
                            "note_id": oid,
                            "title": sol.get("title") or "",
                            "category": sol.get("category") or "",
                            "snippet": (sol.get("body") or "")[:240],
                        }
                    )
                if resolved_by:
                    hit_meta["resolved_by"] = resolved_by
            # contradicts: surface visible conflicting note ids.
            contra = [
                oid for oid in (entry.get("contradicts") or []) if _visible_other(oid)
            ][:3]
            if contra:
                hit_meta["contradicts"] = contra
            # applicable_skills: active non-expired skill notes linked via applies_to.
            if hit_category in ("problem", "solution", "procedure", "finding"):
                from brain.note_visibility import EXPIRED_SENTINEL, resolved_valid_until

                today_iso = now.date().isoformat()
                applicable: List[Dict[str, Any]] = []
                for oid in entry.get("applies_to") or []:
                    if len(applicable) >= 3:
                        break
                    if not _visible_other(oid):
                        continue
                    skill = other_meta[oid]
                    if skill.get("category") != "skill":
                        continue
                    if skill.get("retracted_at"):
                        continue
                    from brain.utils.review_visibility import is_pending_or_rejected

                    if is_pending_or_rejected(skill):
                        continue
                    until = resolved_valid_until(skill.get("valid_until"), skill.get("tags"))
                    if until == EXPIRED_SENTINEL or (until and until < today_iso):
                        continue
                    applicable.append(
                        {
                            "note_id": oid,
                            "title": skill.get("title") or "",
                            "snippet": (skill.get("body") or "")[:240],
                            "path": _skill_path(skill),
                        }
                    )
                if applicable:
                    hit_meta["applicable_skills"] = applicable
            if hit_meta:
                typed_meta[nid] = hit_meta

    # 5. Build results — drop pending/rejected notes BEFORE top-K slicing so
    # unapproved notes never crowd out approved matches.
    if fused:
        from brain.utils.review_visibility import unapproved_ids

        for hid in unapproved_ids(fused.keys(), read_query):
            fused.pop(hid, None)
    sorted_ids = sorted(fused, key=fused.get, reverse=True)[: req.limit]
    meta_map = _bulk_note_meta(sorted_ids)
    if (
        req.jev_rerank
        and sorted_ids
        and _jev_rerank_allowed(authorization)
    ):
        sorted_ids = await _optional_jev_rerank(
            req.query,
            sorted_ids,
            meta_map,
            fused,
            req.jev_timeout_ms / 1000.0,
        )
    from brain.note_visibility import bare_source_ref, parse_tags, resolved_valid_until

    results: List[SearchResult] = []
    for nid in sorted_ids:
        n = meta_map.get(nid)
        if not n:
            continue
        # The screen above read a different row. Apply the rule to this row.
        if reader is not None and not reader.admin and not note_visible(reader, n):
            continue
        tags = parse_tags(n.get("tags"))
        # Columns are authoritative. A missing column (pre-migration database)
        # still exposes the legacy tag. A present NULL column stays null.
        if "portal_source_ref" in n:
            source_ref = n.get("portal_source_ref") or None
            generation = n.get("portal_generation")
            if generation is not None:
                generation = int(generation)
        else:
            source_ref = bare_source_ref(tags)
            generation = None
        results.append(
            SearchResult(
                note_id=n["id"],
                title=n["title"],
                category=n["category"],
                score=fused[nid],
                synaptic_score=synaptic_cache.get(nid, 0.0),
                snippet=(n["body"] or "")[:200],
                categorization_status=categorization_map.get(nid, {}).get(
                    "status", "completed"
                ),
                categorization_confidence=categorization_map.get(nid, {}).get(
                    "confidence"
                ),
                source_ref=source_ref,
                generation=generation,
                tags=tags,
                sensitivity=n.get("sensitivity"),
                project_ids=_project_ids(n.get("project_ids")),
                division=n.get("division") or None,
                reader_grants=_project_ids(n.get("reader_grants")),
                publication_state=n.get("publication_state"),
                valid_until=resolved_valid_until(n.get("valid_until"), tags),
                owner=n.get("owner"),
                updated_at=n.get("updated_at"),
                source_url=n.get("source_url"),
                rights=response_rights(n.get("rights")),
                **states[nid],
                outcome_score=outcomes.get(nid, (0.0, 0))[0],
                distinct_agent_confirmations=outcomes.get(nid, (0.0, 0))[1],
                resolved_by=typed_meta.get(nid, {}).get("resolved_by"),
                superseded_by=typed_meta.get(nid, {}).get("superseded_by"),
                contradicts=typed_meta.get(nid, {}).get("contradicts"),
                applicable_skills=typed_meta.get(nid, {}).get("applicable_skills"),
            )
        )

    # NOTE: Hebbian reinforcement on read removed. Search logs recall only;
    # reinforcement only happens via explicit /links/reinforce/{id} on a
    # traversal/click/save signal.
    return results


async def _optional_jev_rerank(
    query: str,
    baseline_ids: List[str],
    meta_map: Dict[str, dict],
    baseline_scores: Dict[str, float],
    timeout_seconds: float,
) -> List[str]:
    """Rerank at most eight candidates; any failure preserves baseline order."""
    if (
        not _env_enabled("JEV_RERANK_ENABLED")
        or not os.environ.get("JEV_API_KEY", "").strip()
    ):
        return baseline_ids

    candidate_ids = baseline_ids[:_JEV_MAX_RERANK_CANDIDATES]
    scored_ids = [
        note_id
        for note_id in candidate_ids
        if _JEV_RERANK_RATE_LIMIT.try_acquire()
    ]
    if not scored_ids:
        return baseline_ids

    async def score_one(note_id: str) -> tuple[str, float]:
        note = meta_map[note_id]
        result = await asyncio.to_thread(
            score_relevance,
            query,
            (note["title"] or "")[:_JEV_RERANK_TITLE_CHARS],
            (note["body"] or "")[:_JEV_RERANK_BODY_CHARS],
            timeout_seconds=timeout_seconds,
        )
        return note_id, result.score

    try:
        scored = await asyncio.wait_for(
            asyncio.gather(*(score_one(nid) for nid in scored_ids)),
            timeout=timeout_seconds,
        )
    except Exception as exc:
        logger.warning(
            "optional Jev rerank unavailable; keeping baseline: %s",
            redact_jev_secrets(exc),
        )
        return baseline_ids

    relevance = dict(scored)
    # Missing provider scores are neutral: use the candidate's baseline.
    low = min(baseline_scores[nid] for nid in baseline_ids)
    high = max(baseline_scores[nid] for nid in baseline_ids)
    blended = {
        nid: baseline_scores[nid] * 0.65 + relevance.get(nid, baseline_scores[nid]) * 0.35
        for nid in baseline_ids
    }
    ranked = sorted(baseline_ids, key=blended.get, reverse=True)
    blend_low, blend_high = min(blended.values()), max(blended.values())
    # Map back to the baseline range so returned scores remain comparable
    # with non-reranked results and monotonic with the returned order.
    for nid in baseline_ids:
        baseline_scores[nid] = (
            low + (blended[nid] - blend_low) / (blend_high - blend_low) * (high - low)
            if blend_high > blend_low else high
        )
    return ranked


# Return hubs as neighbors but stop traversal at them. Walking through a
# category hub can link every note in the category to every other note.
HUB_TRAVERSAL_DEGREE = 200

# Unbounded results made a single hub able to return most of the graph.
DEFAULT_NEIGHBOR_LIMIT = 100
# A caller-supplied limit is clamped into this range: `limit=-1` would slice as
# `[:-1]` and return nearly everything, and an enormous limit would restore the
# unbounded response this cap exists to prevent.
MAX_NEIGHBOR_LIMIT = 1000


def _node_degrees(note_ids: Sequence[str]) -> Dict[str, int]:
    """Degrees for a whole frontier in one query.

    One COUNT per node per hop was an N+1: expanding a hub as origin issued a
    degree query for each of its hundreds of children before the result was
    even truncated.
    """
    ids = list(note_ids)
    if not ids:
        return {}
    ph = ",".join("?" for _ in ids)
    rows = read_query(
        f"""SELECT node_id, COUNT(*) AS c FROM (
                SELECT source_id AS node_id FROM links WHERE source_id IN ({ph})
                UNION ALL
                SELECT target_id AS node_id FROM links WHERE target_id IN ({ph})
            ) GROUP BY node_id""",
        tuple(ids) * 2,
    )
    return {r["node_id"]: r["c"] for r in rows}


@router.get("/neighbors/{note_id}")
@marks_note_access
async def graph_neighbors(
    note_id: str, hops: int = 2, limit: int = DEFAULT_NEIGHBOR_LIMIT
) -> List[dict]:
    """Get connected notes within N hops, ordered by effective_strength.

    Hub nodes (degree >= HUB_TRAVERSAL_DEGREE) are returned but not traversed,
    so a shared anchor cannot make every note that shares it look like a
    neighbour. The origin note is always expanded, so asking for a hub's own
    neighbours still works.
    """
    if note_id in retracted_ids([note_id], read_query):
        return []
    reader = current_employee_identity()
    if reader is not None:
        origin = _bulk_note_meta([note_id])
        if reader.denied or note_id not in origin or not note_visible(reader, origin[note_id]):
            return []
    limit = max(1, min(int(limit), MAX_NEIGHBOR_LIMIT))
    visited: Set[str] = set()
    frontier: Set[str] = {note_id}
    all_neighbors: List[dict] = []

    for hop in range(hops):
        next_frontier: Set[str] = set()
        pending = [n for n in frontier if n not in visited]
        # One degree query for the whole frontier, not one per node.
        degrees = _node_degrees([n for n in pending if n != note_id])
        for nid in pending:
            visited.add(nid)
            # Barrier applies to nodes reached during the walk, never to the
            # node the caller actually asked about.
            if nid != note_id and degrees.get(nid, 0) >= HUB_TRAVERSAL_DEGREE:
                continue
            rows = read_query(
                """SELECT target_id AS neighbor_id, effective_strength, relation
                   FROM links WHERE source_id = ?
                   UNION
                   SELECT source_id AS neighbor_id, effective_strength, relation
                   FROM links WHERE target_id = ?
                   ORDER BY effective_strength DESC""",
                (nid, nid),
            )
            from brain.utils.review_visibility import unapproved_ids

            neighbor_ids = [r["neighbor_id"] for r in rows]
            hidden = retracted_ids(neighbor_ids, read_query) | unapproved_ids(neighbor_ids, read_query)
            candidate_ids = [r["neighbor_id"] for r in rows if r["neighbor_id"] not in hidden]
            if reader is not None and not reader.admin:
                if reader.denied:
                    visible_neighbors = set()
                else:
                    neighbor_meta = _bulk_note_meta(candidate_ids)
                    visible_neighbors = {
                        nid
                        for nid in candidate_ids
                        if nid in neighbor_meta and note_visible(reader, neighbor_meta[nid])
                    }
            else:
                visible_neighbors = set(candidate_ids)
            for r in rows:
                tid = r["neighbor_id"]
                if tid not in visible_neighbors:
                    continue
                if tid not in visited:
                    next_frontier.add(tid)
                    all_neighbors.append(
                        {
                            "note_id": tid,
                            "effective_strength": r["effective_strength"],
                            "relation": r["relation"],
                            "hop": hop + 1,
                        }
                    )
        frontier = next_frontier

    # NOTE: Hebbian reinforcement on graph walks removed. Reinforcement only
    # via explicit /links/reinforce/{id}.
    return sorted(
        all_neighbors, key=lambda x: x["effective_strength"], reverse=True
    )[:limit]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FTS_STOPWORDS = frozenset({
    "a", "about", "also", "an", "and", "are", "as", "at", "be", "been", "being",
    "but", "by", "can", "could", "did", "do", "does", "for", "from", "give",
    "had", "has", "have", "he", "her", "hers", "him", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "just", "many", "me", "more", "most",
    "much", "my", "no", "not", "of", "on", "only", "or", "our", "out", "over",
    "she", "should", "so", "some", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "to", "too", "up", "us", "very",
    "was", "we", "were", "what", "when", "where", "which", "who", "whom", "why",
    "will", "with", "would", "you", "your",
})


def _sanitize_fts_query(raw: str) -> str:
    """Phrase-quote each whitespace token so FTS5 doesn't reject `key:value`,
    parens, or other metachars. Drops common English stopwords when content
    tokens exist so natural-language queries do not trigger false BM25 matches
    on 'the'/'and'/'of'. Preserves explicitly quoted 1-char alphanumeric tokens
    (e.g. '"R"') while keeping bare 1-char noise (' x ') as empty_query."""
    if not raw:
        return ""
    cleaned: List[str] = []
    for raw_tok in raw.split():
        if len(raw_tok) < 2:
            continue
        tok = raw_tok.strip("?!.,;()[]{}'\"")
        if len(tok) >= 2 or (len(tok) == 1 and tok.isalnum()):
            cleaned.append(tok)
    if not cleaned:
        return ""
    content = [t for t in cleaned if t.lower() not in _FTS_STOPWORDS]
    tokens = content if content else cleaned
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens)


# ---------------------------------------------------------------------------
# Bulk helpers (P12 scaling)
# ---------------------------------------------------------------------------

def _bulk_strengths(note_ids: List[str]) -> Dict[str, float]:
    """One query for all candidate strengths. Replaces N read_query calls."""
    if not note_ids:
        return {}
    placeholders = ",".join("?" for _ in note_ids)
    rows = read_query(
        f"SELECT id, strength FROM notes WHERE id IN ({placeholders})",
        tuple(note_ids),
    )
    out = {r["id"]: r["strength"] for r in rows}
    # Default for any missing (deleted between candidate selection and now)
    for nid in note_ids:
        out.setdefault(nid, 4.0)
    return out


def _bulk_created_at(note_ids: List[str]) -> Dict[str, str]:
    """One query for all candidate creation timestamps (freshness scoring)."""
    if not note_ids:
        return {}
    placeholders = ",".join("?" for _ in note_ids)
    rows = read_query(
        f"SELECT id, created_at FROM notes WHERE id IN ({placeholders})",
        tuple(note_ids),
    )
    return {r["id"]: r["created_at"] for r in rows}


def _bulk_freshness(note_ids: List[str]) -> Dict[str, dict]:
    placeholders = ",".join("?" for _ in note_ids)
    try:
        rows = read_query(
            f"""SELECT id, category, updated_at, valid_until, last_confirmed_at,
                       stale_after_days, refresh_required
                FROM notes WHERE id IN ({placeholders})""",
            tuple(note_ids),
        )
    except sqlite3.OperationalError as exc:
        if "no such column" not in str(exc).lower():
            raise
        # Legacy schemas may have only some of these fields.
        rows = read_query(f"SELECT * FROM notes WHERE id IN ({placeholders})", tuple(note_ids))
    return {row["id"]: row for row in rows if "id" in row}


def _bulk_outcomes(note_ids: List[str], now: datetime) -> Dict[str, tuple[float, int]]:
    """Latest vote per agent. One neutral prior gives independent votes more weight."""
    placeholders = ",".join("?" for _ in note_ids)
    try:
        rows = read_query(
            f"""SELECT item_id, agent_id, helped, created_at FROM (
                    SELECT item_id, agent_id, helped, created_at, id,
                           ROW_NUMBER() OVER (
                               PARTITION BY item_id, agent_id
                               ORDER BY julianday(created_at) DESC, id DESC
                           ) AS rn
                    FROM note_outcomes
                    WHERE item_type = 'note' AND item_id IN ({placeholders})
                ) WHERE rn = 1 ORDER BY julianday(created_at) DESC, id DESC""",
            tuple(note_ids),
        )
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc).lower():
            raise
        return {}

    totals = {}
    seen = set()
    for row in rows:
        try:
            stamp = datetime.fromisoformat(row["created_at"])
        except (KeyError, TypeError, ValueError):
            continue
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        days = max(0.0, (now - stamp).total_seconds() / 86400)
        weight = 0.5 ** (days / 90.0)
        nid = row["item_id"]
        key = (nid, normalize_agent_id(row["agent_id"]))
        if key in seen:
            continue
        seen.add(key)
        score, count, positive = totals.get(nid, (0.0, 0, 0))
        score += weight if row["helped"] else -weight
        totals[nid] = (score, count + 1, positive + row["helped"])
    return {nid: (score / (count + 1), positive)
            for nid, (score, count, positive) in totals.items()}


def _project_ids(raw) -> List[str]:
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, str)]
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, str)]


def _bulk_note_meta(note_ids: List[str]) -> Dict[str, dict]:
    """One query for the result set's metadata. Replaces top-K N+1 fetches."""
    if not note_ids:
        return {}
    placeholders = ",".join("?" for _ in note_ids)
    from brain.note_visibility import read_visible

    params = tuple(note_ids)
    with_rights = (
        f"""SELECT id, title, category, body, tags,
                   portal_source_ref, portal_generation,
                   sensitivity, project_ids, division, owner, updated_at, source_url,
                   publication_state, reader_grants, valid_until, retracted_at, rights
              FROM notes
             WHERE id IN ({placeholders}) AND retracted_at IS NULL"""
    )
    with_access = (
        f"""SELECT id, title, category, body, tags,
                   portal_source_ref, portal_generation,
                   sensitivity, project_ids, division, owner, updated_at, source_url,
                   publication_state, reader_grants, valid_until, retracted_at
              FROM notes
             WHERE id IN ({placeholders}) AND retracted_at IS NULL"""
    )
    with_portal = (
        f"""SELECT id, title, category, body, tags,
                   portal_source_ref, portal_generation
              FROM notes
             WHERE id IN ({placeholders}) AND retracted_at IS NULL"""
    )
    without_portal = (
        f"""SELECT id, title, category, body, tags FROM notes
             WHERE id IN ({placeholders}) AND retracted_at IS NULL"""
    )
    legacy = (
        f"""SELECT id, title, category, body, tags FROM notes
             WHERE id IN ({placeholders})"""
    )
    try:
        rows = read_visible(with_rights, params, legacy)
    except sqlite3.OperationalError as exc:
        message = str(exc).lower()
        if "no such column" not in message:
            raise
        try:
            rows = read_visible(with_access, params, legacy)
        except sqlite3.OperationalError as access_exc:
            access_message = str(access_exc).lower()
            if "no such column" not in access_message:
                raise
            try:
                rows = read_visible(with_portal, params, legacy)
            except sqlite3.OperationalError as inner:
                inner_message = str(inner).lower()
                if "portal_source_ref" not in inner_message and "portal_generation" not in inner_message:
                    raise
                rows = read_visible(without_portal, params, legacy)
    meta = {r["id"]: dict(r) for r in rows}
    if meta:
        from brain.utils.review_visibility import unapproved_ids

        hidden = unapproved_ids(meta.keys(), read_query)
        for hid in hidden:
            meta.pop(hid, None)
    return meta


def _bulk_categorization(note_ids: List[str]) -> Dict[str, dict]:
    """Load latest job state reconciled with the authoritative note category."""
    if not note_ids:
        return {}
    placeholders = ",".join("?" for _ in note_ids)
    try:
        # Same "latest job" definition as brain.api.notes.get_note(): the
        # single-note read orders by updated_at DESC, id DESC, so this bulk
        # form must pick the identical row per note rather than MAX(id) --
        # otherwise a hash-churn retry that revives an older job back to
        # pending disagrees with search about which job is authoritative.
        rows = read_query(
            f"""SELECT cj.note_id, cj.status, cj.confidence, cj.baseline_category,
                       cj.category AS job_category,
                       n.category AS note_category
                   FROM categorization_jobs cj
                   JOIN notes n ON n.id = cj.note_id
                  WHERE cj.note_id IN ({placeholders})
                    AND cj.id = (
                        SELECT id FROM categorization_jobs
                         WHERE note_id = cj.note_id
                         ORDER BY {LATEST_JOB_ORDER_BY_SQL}
                         LIMIT 1
                    )""",
            tuple(note_ids),
        )
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc).lower():
            raise
        return {
            nid: {"status": "completed", "confidence": None}
            for nid in note_ids
        }
    out: Dict[str, dict] = {}
    for row in rows:
        item = dict(row)
        if (
            item["status"] == "superseded"
            or (
                item["status"] == "completed"
                and item["job_category"] is not None
                and item["job_category"] != item["note_category"]
            )
            or (
                item["note_category"] != item["baseline_category"]
                and item["status"] in {"pending", "processing", "failed", "kept_legacy"}
            )
        ):
            item["status"] = "superseded"
        out[item["note_id"]] = item
    return out


def _categorization_status_factor(
    status: str, category: Optional[str] = "unsorted"
) -> float:
    """Queue penalties apply only to notes still lacking a kind label."""
    if category != "unsorted":
        return 1.0
    return {
        "pending": 0.90,
        "processing": 0.90,
        "failed": 0.80,
        "superseded": 1.0,
    }.get(status, 1.0)


def _bulk_synaptic_scores(note_ids: List[str]) -> Dict[str, float]:
    """Compute synaptic score for every note in *note_ids* against the rest
    of the set, in a single SQL query.

    For each note n, returns SUM(effective_strength) over links where one
    endpoint is n and the other is in note_ids. Normalised to [0, 1].

    This is the K^2 hot path collapsed to one query — at K=100 candidates
    we replace 100 SQL roundtrips with 1.
    """
    if not note_ids:
        return {}
    placeholders = ",".join("?" for _ in note_ids)
    # SUM by source_id + SUM by target_id, then merge in Python.
    # An IN-IN join is exactly the set we need: links whose BOTH endpoints
    # are in the candidate pool. The endpoint-as-source rollup gives us
    # the contribution from each note's outbound edges; same for inbound.
    # Relation-weighted: typed edges (solution_to etc.) count more than a
    # plain related_to. CASE keeps unknown/legacy relations at 1.0.
    weight_case = """CASE relation
        WHEN 'solution_to' THEN 2.5
        WHEN 'applies_to' THEN 2.0
        WHEN 'superseded_by' THEN 1.5
        WHEN 'contradicts' THEN 1.5
        WHEN 'anchors' THEN 1.5
        WHEN 'derives_from' THEN 1.2
        WHEN 'references' THEN 1.1
        ELSE 1.0 END"""
    rows = read_query(
        f"""SELECT source_id AS nid, SUM(effective_strength * ({weight_case})) AS s
            FROM links
            WHERE source_id IN ({placeholders}) AND target_id IN ({placeholders})
            GROUP BY source_id
            UNION ALL
            SELECT target_id AS nid, SUM(effective_strength * ({weight_case})) AS s
            FROM links
            WHERE source_id IN ({placeholders}) AND target_id IN ({placeholders})
            GROUP BY target_id""",
        tuple(note_ids) * 4,
    )
    totals: Dict[str, float] = {nid: 0.0 for nid in note_ids}
    for r in rows:
        nid = r["nid"]
        if nid in totals:
            totals[nid] += r["s"] or 0.0
    return {nid: min(s / 10.0, 1.0) for nid, s in totals.items()}


def _skill_path(note: dict):
    """Extract a skill_path: tag or Path: body line, else None."""
    raw_tags = note.get("tags")
    tags: List[str] = []
    if isinstance(raw_tags, list):
        tags = [t for t in raw_tags if isinstance(t, str)]
    elif isinstance(raw_tags, str) and raw_tags.strip():
        try:
            parsed = json.loads(raw_tags)
        except (TypeError, ValueError):
            parsed = []
        if isinstance(parsed, list):
            tags = [t for t in parsed if isinstance(t, str)]
    for tag in tags:
        if tag.startswith("skill_path:") and tag[len("skill_path:"):].strip():
            return tag[len("skill_path:"):].strip()
    body = note.get("body") or ""
    import re as _re

    match = _re.search(r"(?im)(?:^|\s)Path:\s*(\S+)", body) or _re.search(
        r"skill_path:\s*(\S+)", body
    )
    return match.group(1).strip() if match else None


def _bulk_typed_edges(note_ids: List[str]) -> Dict[str, dict]:
    """Active 1-hop typed edges touching *note_ids*, in one query.

    Returns ``{note_id: {"solution_to": [other_id, ...],
    "superseded_by": target_id | None, "contradicts": [other_id, ...],
    "applies_to": [other_id, ...]}}``.
    ``solution_to``, ``contradicts`` and ``applies_to`` candidates are
    symmetric (both directions); the caller checks categories and
    company-vault visibility before exposing them. ``superseded_by`` is
    directional: only the source (the old note) gets the target
    (the replacement) id.

    Fails soft to ``{}`` on a missing links/notes table, a legacy schema
    without ``retracted_at``, or a mocked ``read_query`` — typed enrichment
    must never break baseline search.
    """
    if not note_ids:
        return {}
    wanted = set(note_ids)
    placeholders = ",".join("?" for _ in note_ids)
    relations = "('solution_to', 'superseded_by', 'contradicts', 'applies_to')"
    queries = [
        f"""SELECT l.source_id, l.target_id, l.relation FROM links l
            JOIN notes s ON s.id = l.source_id
            JOIN notes t ON t.id = l.target_id
            WHERE l.relation IN {relations}
              AND s.retracted_at IS NULL AND t.retracted_at IS NULL
              AND (l.source_id IN ({placeholders}) OR l.target_id IN ({placeholders}))""",
        f"""SELECT l.source_id, l.target_id, l.relation FROM links l
            JOIN notes s ON s.id = l.source_id
            JOIN notes t ON t.id = l.target_id
            WHERE l.relation IN {relations}
              AND (l.source_id IN ({placeholders}) OR l.target_id IN ({placeholders}))""",
    ]
    rows = None
    for sql in queries:
        try:
            rows = read_query(sql, tuple(note_ids) * 2)
            break
        except Exception:  # noqa: BLE001 — enrichment is best-effort
            rows = None
            continue
    if not rows:
        return {}

    def _entry(nid: str) -> dict:
        return out.setdefault(
            nid,
            {
                "solution_to": [],
                "superseded_by": None,
                "contradicts": [],
                "applies_to": [],
            },
        )

    out: Dict[str, dict] = {}
    for row in rows:
        try:
            source_id = row["source_id"]
            target_id = row["target_id"]
            relation = row["relation"]
        except Exception:  # noqa: BLE001 — mocked rows may lack these keys
            continue
        if relation == "superseded_by":
            if source_id in wanted:
                entry = _entry(source_id)
                if entry["superseded_by"] is None:
                    entry["superseded_by"] = target_id
            continue
        if relation == "solution_to":
            key = "solution_to"
        elif relation == "contradicts":
            key = "contradicts"
        elif relation == "applies_to":
            key = "applies_to"
        else:
            continue
        for nid, other in ((source_id, target_id), (target_id, source_id)):
            if nid in wanted and other not in _entry(nid)[key]:
                _entry(nid)[key].append(other)
    return out


def _reinforce_links(note_id: str) -> None:
    """Reinforce all links connected to a traversed note (Hebbian learning).

    Uses ``math.log`` in Python because SQLite lacks a built-in ``ln()``
    function.  We read-modify-write inside a single transaction instead.
    """
    now = datetime.now(timezone.utc).isoformat()
    conn = get_connection()

    rows = conn.execute(
        """SELECT id, reinforcement, base_strength, decay_factor
           FROM links
           WHERE source_id = ? OR target_id = ?""",
        (note_id, note_id),
    ).fetchall()

    if not rows:
        return

    try:
        for r in rows:
            new_reinforcement = r[1] + 1.0
            new_effective = r[2] + (math.log(1.0 + new_reinforcement) * r[3])
            conn.execute(
                """UPDATE links SET
                     reinforcement = ?,
                     effective_strength = ?,
                     traversal_count = traversal_count + 1,
                     last_traversed = ?
                   WHERE id = ?""",
                (new_reinforcement, new_effective, now, r[0]),
            )

        conn.commit()
    except BaseException:
        try:
            conn.rollback()
        except Exception:
            logger.warning("rollback failed; preserving original error", exc_info=True)
        raise
