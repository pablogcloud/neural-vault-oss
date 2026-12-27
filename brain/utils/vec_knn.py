# brain/utils/vec_knn.py
"""Shared sqlite-vec KNN with a graceful k-fallback ladder.

sqlite-vec 0.1.1's vec0 KNN throws ``sqlite3.OperationalError: unknown error``
for some (query, k) combinations — reproducible and QUERY-DEPENDENT (one
query fails at k>=7, another survives to k>=11), not a fixed limit and not
corrupt rows. It works reliably at small k. Rather than silently degrading
to BM25/FTS-only, callers retry with progressively smaller k so semantic
signal is kept when possible, and degradation is recorded for vault_health.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from typing import Dict, List, Optional, Sequence, Union

logger = logging.getLogger("vec_knn")

# Descending ladder of k values tried after the caller's requested k fails.
_VEC_K_FALLBACKS = (16, 8, 6, 4, 2, 1)

# Process-wide counters; /lint/health reads these via vec_health().
_VEC_HEALTH: Dict[str, object] = {
    "ok": True,            # False only after a hard failure (all k exhausted)
    "degraded_events": 0,  # times we served a smaller-than-requested k
    "hard_failures": 0,    # times vec returned nothing despite the ladder
    "last_error": None,
}

EmbeddingInput = Union[Sequence[float], str]


def vec_health() -> Dict[str, object]:
    """Snapshot of vector-search health, surfaced via /lint/health."""
    return dict(_VEC_HEALTH)


def vec_knn(
    conn: sqlite3.Connection,
    query_embedding: EmbeddingInput,
    k: int,
    *,
    preferred_fallbacks: Optional[Sequence[int]] = None,
) -> list:
    """KNN over vec_chunks_v2 with graceful degradation (see _VEC_HEALTH).

    Returns a list of (note_id, distance) rows (or sqlite3.Row equivalents
    from the live connection). Tries the requested k, then a descending
    ladder (merging any *preferred_fallbacks* in descending order so a padded
    request never skips the caller's unpadded pool size); returns [] only if
    every attempt fails.

    *query_embedding* may be a float sequence or a pre-serialized JSON list
    string (as stored in / returned from vec_chunks_v2).
    """
    if k <= 0:
        return []
    if isinstance(query_embedding, str):
        emb = query_embedding
    else:
        emb = json.dumps(list(query_embedding))
    fallbacks = sorted(
        {
            int(v)
            for v in (*_VEC_K_FALLBACKS, *(preferred_fallbacks or ()))
            if 0 < int(v) < k
        },
        reverse=True,
    )
    ladder = [k] + fallbacks
    last_err: Optional[Exception] = None
    for attempt, kk in enumerate(ladder):
        try:
            rows = conn.execute(
                """SELECT note_id, distance
                   FROM vec_chunks_v2
                   WHERE embedding MATCH ? AND k = ?""",
                (emb, kk),
            ).fetchall()
            if attempt == 0:
                _VEC_HEALTH["ok"] = True
            else:
                _VEC_HEALTH["degraded_events"] = int(_VEC_HEALTH["degraded_events"]) + 1
                _VEC_HEALTH["ok"] = True
                logger.warning(
                    "vec KNN degraded: requested k=%s, served k=%s "
                    "(sqlite-vec 0.1.1 quirk)", k, kk,
                )
            return rows
        except sqlite3.OperationalError as e:
            last_err = e
            continue
        except Exception as e:  # vec table empty / extension not loaded
            last_err = e
            break
    _VEC_HEALTH["hard_failures"] = int(_VEC_HEALTH["hard_failures"]) + 1
    _VEC_HEALTH["ok"] = False
    _VEC_HEALTH["last_error"] = (
        f"{type(last_err).__name__}: {last_err}" if last_err else None
    )
    logger.error("vec KNN failed on all k in the ladder: %s", last_err)
    return []
