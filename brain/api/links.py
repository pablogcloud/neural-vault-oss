# brain/api/links.py
"""Synaptic link management with Hebbian learning and decay."""
from __future__ import annotations

import math
import sqlite3
from datetime import datetime, timezone
from typing import List

from fastapi import APIRouter, HTTPException

from brain.config import DECAY_FLOOR, DECAY_RATE_PER_DAY, REINFORCEMENT_INCREMENT
from brain.access import marks_note_access, row_allowed
from brain.database import read_query, write_query

router = APIRouter(prefix="/links", tags=["links"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_iso(ts: str) -> datetime:
    """Parse ISO timestamp, handling both ``+00:00`` and ``Z`` suffixes.

    Python 3.9's ``datetime.fromisoformat`` does not accept the ``Z`` suffix,
    so we normalise it first.
    """
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    return datetime.fromisoformat(ts)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/create")
async def create_link(
    source_id: str,
    target_id: str,
    relation: str = "related_to",
    base_strength: float = 0.5,
    provenance: str = "manual",
    evidence_json: str = "{}",
):
    """Create a new synaptic link.

    P3: relation must be in the enum (CHECK constraint at the DB layer).
    Caller passes provenance='manual' for explicit user creation; workers
    pass their own provenance ('hebbian', 'embedding', etc.).
    """
    now = datetime.now(timezone.utc).isoformat()
    try:
        write_query(
            """INSERT INTO links (source_id, target_id, relation, base_strength,
                 reinforcement, effective_strength, decay_factor, traversal_count,
                 created_at, provenance, evidence_json)
               VALUES (?, ?, ?, ?, 0.0, ?, 1.0, 0, ?, ?, ?)""",
            (
                source_id, target_id, relation, base_strength,
                base_strength, now, provenance, evidence_json,
            ),
        )
        return {"status": "created"}
    except sqlite3.IntegrityError as e:
        # Only a UNIQUE violation means "already there". Catching bare
        # Exception reported infrastructure failures — including
        # DatabaseSwappedError, where the write was ROLLED BACK — as a
        # successful no-op, so a lost link looked like a duplicate.
        #
        # CHECK violations (invalid `relation` / `provenance`, schema.sql) are
        # ALSO IntegrityError, but they mean the caller sent bad data and
        # nothing was inserted. Reporting those as "exists" turns a caller bug
        # into a silent 200 — the same lie in a different costume.
        msg = str(e).lower()
        if "unique" in msg or "primary key" in msg:
            return {"status": "exists", "detail": str(e)[:120]}
        raise HTTPException(
            status_code=400,
            detail=f"link rejected by a database constraint: {str(e)[:200]}",
        )


@router.post("/reinforce/{link_id}")
async def reinforce_link(link_id: int):
    """Reinforce a hot-tier link (Hebbian: fired together -> wired together).

    P6: this endpoint only sees the hot tier. Hot and archive use independent
    AUTOINCREMENT id sequences, so accepting either here would silently
    reinforce the wrong row when the ids collide. To warm a cold edge use
    POST /links/promote/{archive_id} (it can also reinforce in one call).
    """
    now = datetime.now(timezone.utc).isoformat()
    link = read_query("SELECT * FROM links WHERE id = ?", (link_id,))
    if not link:
        return {"error": "hot link not found", "hint": "use /links/promote/{archive_id} for archived edges"}

    l = link[0]
    new_reinforcement = l["reinforcement"] + REINFORCEMENT_INCREMENT
    new_effective = l["base_strength"] + math.log(1 + new_reinforcement) * l["decay_factor"]
    write_query(
        """UPDATE links SET reinforcement = ?, traversal_count = traversal_count + 1,
             last_traversed = ?, effective_strength = ?
           WHERE id = ?""",
        (new_reinforcement, now, new_effective, link_id),
    )
    return {"effective_strength": new_effective, "hot_id": link_id}


@router.post("/promote/{archive_id}")
async def promote_link(archive_id: int, reinforce_after: bool = True):
    """Move a link from `links_archive` back to `links`.

    P6: this is the cold-tier warm-up path. Set reinforce_after=false if you
    just want to promote without bumping reinforcement (e.g., bulk warm-up
    from a saved path). Default is true — typical traversal signal.
    """
    archived = read_query("SELECT * FROM links_archive WHERE id = ?", (archive_id,))
    if not archived:
        return {"error": "archive link not found"}

    from brain.workers.tier_worker import promote as promote_pair
    result = promote_pair(str(archive_id), reason="manual_promote")
    if result.get("status") not in ("promoted", "already_hot"):
        return {"error": "promotion failed", "detail": result}

    a = archived[0]
    hot = read_query(
        """SELECT * FROM links WHERE source_id = ? AND target_id = ? AND relation = ?""",
        (a["source_id"], a["target_id"], a["relation"]),
    )
    if not hot:
        return {"error": "post-promotion lookup failed", "detail": result}
    hot_id = hot[0]["id"]

    if not reinforce_after:
        return {"status": result["status"], "hot_id": hot_id}

    # Inline reinforcement on the freshly-promoted row.
    now = datetime.now(timezone.utc).isoformat()
    h = hot[0]
    new_reinforcement = h["reinforcement"] + REINFORCEMENT_INCREMENT
    new_effective = h["base_strength"] + math.log(1 + new_reinforcement) * h["decay_factor"]
    write_query(
        """UPDATE links SET reinforcement = ?, traversal_count = traversal_count + 1,
             last_traversed = ?, effective_strength = ?
           WHERE id = ?""",
        (new_reinforcement, now, new_effective, hot_id),
    )
    return {
        "status": result["status"],
        "hot_id": hot_id,
        "effective_strength": new_effective,
    }


@router.get("/training")
async def training_links(
    source_id: str | None = None,
    target_id: str | None = None,
    include_archive: bool = True,
    limit: int = 200,
) -> List[dict]:
    """Read-only union of hot + cold links. P6: this is the "secondary
    training database" surface — let the model retrieve from archived
    knowledge without bloating its hot-graph context.

    Each row is annotated with a `tier` field ('hot' or 'cold').
    """
    where_parts: List[str] = []
    params: List[object] = []
    if source_id:
        where_parts.append("source_id = ?")
        params.append(source_id)
    if target_id:
        where_parts.append("target_id = ?")
        params.append(target_id)
    where = "WHERE " + " AND ".join(where_parts) if where_parts else ""

    rows: List[dict] = []
    hot = read_query(
        f"""SELECT id, source_id, target_id, relation, effective_strength,
                   provenance, evidence_json, created_at, 'hot' AS tier
            FROM links {where}
            ORDER BY effective_strength DESC LIMIT ?""",
        (*params, limit),
    )
    rows.extend(dict(r) for r in hot)

    if include_archive:
        cold = read_query(
            f"""SELECT id, source_id, target_id, relation, effective_strength,
                       provenance, evidence_json, archived_at AS created_at,
                       'cold' AS tier
                FROM links_archive {where}
                ORDER BY effective_strength DESC LIMIT ?""",
            (*params, limit),
        )
        rows.extend(dict(r) for r in cold)

    rows.sort(key=lambda r: r["effective_strength"], reverse=True)
    return rows[:limit]


@router.post("/decay-all")
async def apply_decay():
    """Apply time-based decay to all links.

    P12 scaling: was N+1 UPDATE — one Python read, then one SQL UPDATE per
    row. At 20K hot links that's 20K SQL roundtrips per pass; at 200K it
    melts. Now: one SELECT, compute in Python, one executemany inside a
    single transaction.
    """
    from brain.database import transaction
    now = datetime.now(timezone.utc)
    rows = read_query(
        "SELECT id, last_traversed, decay_factor, base_strength, reinforcement FROM links",
    )
    updates: list[tuple[float, float, int]] = []
    for r in rows:
        if r["last_traversed"]:
            # Degrade a single bad timestamp to the never-traversed default
            # rather than failing the whole pass. link_worker calls this every
            # 15 min over every link, so one malformed or naive value would
            # otherwise silently stop decay for the entire graph.
            try:
                last = _parse_iso(r["last_traversed"])
                days_since = (now - last).total_seconds() / 86400
            except (ValueError, TypeError):
                days_since = 30
        else:
            days_since = 30  # Never traversed
        new_decay = max(DECAY_FLOOR, 1.0 - (DECAY_RATE_PER_DAY * days_since))
        new_effective = r["base_strength"] + math.log(1 + r["reinforcement"]) * new_decay
        updates.append((new_decay, new_effective, r["id"]))

    if updates:
        with transaction() as conn:
            conn.executemany(
                "UPDATE links SET decay_factor = ?, effective_strength = ? WHERE id = ?",
                updates,
            )

    return {"updated": len(updates)}


@router.get("/hubs")
@marks_note_access
async def get_hubs(limit: int = 20) -> List[dict]:
    """Hub nodes ranked by total *bidirectional* effective_strength.

    P9: pre-P9 this counted only inbound edges (GROUP BY target_id), so
    outbound-heavy hubs (e.g., codebase notes that cite many references)
    were invisible. UNION ALL on source+target gives a direction-symmetric
    count that matches `_bulk_synaptic_scores` in search.py and the
    graph viewer's degree calculation.
    """
    rows = read_query(
        """SELECT node_id,
                  COUNT(*) as link_count,
                  SUM(effective_strength) as total_strength,
                  AVG(effective_strength) as avg_strength
           FROM (
               SELECT source_id AS node_id, effective_strength FROM links
               UNION ALL
               SELECT target_id AS node_id, effective_strength FROM links
           )
           GROUP BY node_id
           ORDER BY total_strength DESC
           LIMIT ?""",
        (limit,),
    )
    hubs: List[dict] = []
    for r in rows:
        try:
            note = read_query(
                """SELECT title, category, sensitivity, publication_state, project_ids,
                          division, reader_grants, valid_until, retracted_at
                     FROM notes WHERE id = ?""",
                (r["node_id"],),
            )
        except sqlite3.OperationalError as exc:
            if "no such column" not in str(exc).lower():
                raise
            note = read_query(
                "SELECT title, category FROM notes WHERE id = ?",
                (r["node_id"],),
            )
        if not note or note[0].get("retracted_at") or not row_allowed(note[0]):
            continue
        hubs.append({
            **dict(r),
            "title": note[0]["title"] if note else "unknown",
            "category": note[0]["category"] if note else "unknown",
        })
    return hubs
