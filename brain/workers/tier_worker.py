# brain/workers/tier_worker.py
"""Hot/cold tiered storage for synaptic links.

Philosophy: the vault never deletes. Demotion
moves edges from `links` (hot) to `links_archive` (cold). Promotion moves
them back the moment they're needed. The cold tier feeds /training/links
so the model can still mine archived knowledge for retrieval-augmented
generation without bloating the hot graph.

DRY_RUN default: tier_worker counts what it WOULD demote without moving
anything. Set TIER_WORKER_DRY_RUN=0 in the environment to actually demote.
This guard exists so a misconfigured threshold can't quietly cold-store
half the graph between two cron ticks.
"""
from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timezone
from typing import Dict

from brain.config import VAULT_DIR
from brain.database import (
    _current_inode,
    DatabaseSwappedError,
    get_connection,
    read_query,
    write_query,
)

logger = logging.getLogger("tier")

# Demote rules — conservative defaults. A link must satisfy ALL three.
# Tuned to demote only edges that are demonstrably inert: very weak,
# never traversed, and at least 60 days old. Anything stronger is kept.
DEMOTE_EFFECTIVE_STRENGTH_MAX = float(
    os.environ.get("TIER_DEMOTE_STRENGTH_MAX", "0.35")
)
DEMOTE_TRAVERSAL_COUNT_MAX = int(
    os.environ.get("TIER_DEMOTE_TRAVERSAL_MAX", "0")
)
DEMOTE_AGE_DAYS_MIN = int(
    os.environ.get("TIER_DEMOTE_AGE_DAYS_MIN", "60")
)
TIER_INTERVAL_SECONDS = int(
    os.environ.get("TIER_WORKER_INTERVAL_SEC", str(24 * 3600))
)
DRY_RUN = os.environ.get("TIER_WORKER_DRY_RUN", "1") not in ("0", "false", "False")

# Hard cap per run. If the worker ever decides to demote more than this,
# something is wrong with the rules — bail and ask a human.
MAX_DEMOTES_PER_RUN = int(os.environ.get("TIER_MAX_DEMOTES_PER_RUN", "500"))


def _commit_checked(conn) -> None:
    """Commit only if DB_PATH still resolves to the file this handle opened.

    This worker commits directly. Check the inode first to prevent writes
    to the old file after a swap. Abort if the live path is missing.
    """
    from brain.database import _local, _invalidate_connection

    entry = getattr(_local, "conn_inode", None)
    live = _current_inode()
    if entry is not None and (live is None or live != entry):
        try:
            conn.rollback()
        except Exception:  # noqa: BLE001
            pass
        _invalidate_connection()
        raise DatabaseSwappedError(
            f"DB_PATH changed identity before commit ({entry} -> {live}); "
            f"rolled back rather than writing to the swapped-away file."
        )
    conn.commit()


def _notes_has_retracted_at() -> bool:
    try:
        cols = read_query("PRAGMA table_info(notes)")
        return any(c.get("name") == "retracted_at" for c in cols)
    except Exception:  # noqa: BLE001
        return False


def _links_has_provenance() -> bool:
    try:
        cols = read_query("PRAGMA table_info(links)")
        return any(c.get("name") == "provenance" for c in cols)
    except Exception:  # noqa: BLE001
        return False


def _candidates_query(
    *, include_retracted: bool = True, include_provenance: bool = True
) -> str:
    provenance_clause = (
        "\n          AND COALESCE(provenance, '') NOT IN ('manual', 'solution_to_mining', 'solution_to_audit')"
        if include_provenance
        else ""
    )
    retracted_clause = (
        """
                OR EXISTS (
                    SELECT 1 FROM notes n
                     WHERE n.id IN (links.source_id, links.target_id)
                       AND n.retracted_at IS NOT NULL
                )"""
        if include_retracted
        else ""
    )
    return f"""
        SELECT id, source_id, target_id, relation, effective_strength,
               traversal_count, created_at
        FROM links
        WHERE relation IN ('related_to', 'related'){provenance_clause}
          AND (
                (
                    effective_strength <= {DEMOTE_EFFECTIVE_STRENGTH_MAX}
                    AND traversal_count <= {DEMOTE_TRAVERSAL_COUNT_MAX}
                    AND julianday('now') - julianday(created_at) >= {DEMOTE_AGE_DAYS_MIN}
                ){retracted_clause}
              )
        ORDER BY effective_strength ASC, created_at ASC
        LIMIT {MAX_DEMOTES_PER_RUN + 1}
    """


def _demote_one(conn, row, now: str, reason: str) -> None:
    """Move row from links -> links_archive in a single transaction."""
    pair_key = f"{row['source_id']}|{row['target_id']}|{row['relation']}"
    # Copy first; if the archive insert fails (e.g., already there from a
    # prior partial run), do not delete the hot row.
    conn.execute(
        """INSERT INTO links_archive
            (source_id, target_id, relation, base_strength, reinforcement,
             effective_strength, decay_factor, traversal_count, last_traversed,
             created_at, provenance, evidence_json, created_by_run_id,
             archived_at, archive_reason)
           SELECT source_id, target_id, relation, base_strength, reinforcement,
                  effective_strength, decay_factor, traversal_count, last_traversed,
                  created_at, provenance, evidence_json, created_by_run_id,
                  ?, ?
             FROM links WHERE id = ?""",
        (now, reason, row["id"]),
    )
    conn.execute("DELETE FROM links WHERE id = ?", (row["id"],))
    conn.execute(
        """INSERT INTO demote_log
            (link_pair_key, direction, reason,
             effective_strength_at_event, traversal_count_at_event, event_at)
           VALUES (?, 'demote', ?, ?, ?, ?)""",
        (pair_key, reason, row["effective_strength"], row["traversal_count"], now),
    )


def promote(link_id_or_pair_key: str, reason: str = "reinforce") -> Dict[str, str]:
    """Move a link from `links_archive` back to `links`.

    Accepts either an integer-stringified archive id or a pair_key. Used
    by /links/reinforce/{id} when the requested id isn't in hot.

    Idempotent: if the pair already exists in `links` we just return it.
    """
    now = datetime.now(timezone.utc).isoformat()
    conn = get_connection()

    # Resolve to an archive row.
    arch_row = None
    if link_id_or_pair_key.isdigit():
        arch_row = conn.execute(
            "SELECT * FROM links_archive WHERE id = ?", (int(link_id_or_pair_key),)
        ).fetchone()
    else:
        s, t, r = link_id_or_pair_key.split("|", 2)
        arch_row = conn.execute(
            """SELECT * FROM links_archive
               WHERE source_id = ? AND target_id = ? AND relation = ?""",
            (s, t, r),
        ).fetchone()
    if not arch_row:
        return {"status": "not_in_archive"}

    pair_key = f"{arch_row['source_id']}|{arch_row['target_id']}|{arch_row['relation']}"
    # If hot already has this pair, just nudge it.
    hot = conn.execute(
        """SELECT id FROM links WHERE source_id = ? AND target_id = ? AND relation = ?""",
        (arch_row["source_id"], arch_row["target_id"], arch_row["relation"]),
    ).fetchone()
    try:
        if hot:
            conn.execute("DELETE FROM links_archive WHERE id = ?", (arch_row["id"],))
            _commit_checked(conn)
            return {"status": "already_hot", "hot_id": str(hot["id"])}

        conn.execute(
            """INSERT INTO links
                (source_id, target_id, relation, base_strength, reinforcement,
                 effective_strength, decay_factor, traversal_count, last_traversed,
                 created_at, provenance, evidence_json, created_by_run_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                arch_row["source_id"], arch_row["target_id"], arch_row["relation"],
                arch_row["base_strength"], arch_row["reinforcement"],
                arch_row["effective_strength"], arch_row["decay_factor"],
                arch_row["traversal_count"], arch_row["last_traversed"],
                arch_row["created_at"], arch_row["provenance"],
                arch_row["evidence_json"], arch_row["created_by_run_id"],
            ),
        )
        conn.execute("DELETE FROM links_archive WHERE id = ?", (arch_row["id"],))
        conn.execute(
            """INSERT INTO demote_log
                (link_pair_key, direction, reason,
                 effective_strength_at_event, traversal_count_at_event, event_at)
               VALUES (?, 'promote', ?, ?, ?, ?)""",
            (pair_key, reason, arch_row["effective_strength"],
             arch_row["traversal_count"], now),
        )
        _commit_checked(conn)
        return {"status": "promoted", "pair_key": pair_key}
    except DatabaseSwappedError:
        # _commit_checked already rolled back and closed the stale handle.
        raise
    except BaseException:
        try:
            conn.rollback()
        except Exception:
            logger.warning("rollback failed; preserving original error", exc_info=True)
        raise


async def run_tier_pass() -> Dict[str, int]:
    logger.info(
        "tier_worker pass starting (DRY_RUN=%s, str_max=%s, trav_max=%s, age_min=%s days)",
        DRY_RUN, DEMOTE_EFFECTIVE_STRENGTH_MAX,
        DEMOTE_TRAVERSAL_COUNT_MAX, DEMOTE_AGE_DAYS_MIN,
    )
    rows = read_query(
        _candidates_query(
            include_retracted=_notes_has_retracted_at(),
            include_provenance=_links_has_provenance(),
        )
    )
    candidates = list(rows)
    if len(candidates) > MAX_DEMOTES_PER_RUN:
        logger.warning(
            "tier_worker found %d candidates (cap %d). Refusing to demote — "
            "rules likely too aggressive; lower thresholds first.",
            len(candidates), MAX_DEMOTES_PER_RUN,
        )
        return {"candidates": len(candidates), "demoted": 0, "capped": 1}

    if DRY_RUN:
        logger.info(
            "tier_worker DRY_RUN: %d link(s) would be demoted (no movement). "
            "Set TIER_WORKER_DRY_RUN=0 to enable demotion.",
            len(candidates),
        )
        return {"candidates": len(candidates), "demoted": 0, "dry_run": 1}

    now = datetime.now(timezone.utc).isoformat()
    conn = get_connection()
    demoted = 0
    try:
        # Keep RELEASE of the first row's savepoint from committing the pass.
        if not conn.in_transaction:
            conn.execute("BEGIN")
        for row in candidates:
            conn.execute("SAVEPOINT demote_one")
            try:
                _demote_one(conn, row, now, reason="rule_low_strength_no_traversal")
            except Exception as e:
                conn.execute("ROLLBACK TO demote_one")
                logger.warning("demote failed for link id=%s: %s", row["id"], e)
            else:
                demoted += 1
            conn.execute("RELEASE demote_one")
        _commit_checked(conn)
    except DatabaseSwappedError:
        raise  # _commit_checked already closed the stale handle.
    except BaseException:
        try:
            conn.rollback()
        except Exception:
            logger.warning("rollback failed; preserving original error", exc_info=True)
        raise
    logger.info("tier_worker demoted %d edges to cold tier", demoted)
    return {"candidates": len(candidates), "demoted": demoted}


async def tier_worker_loop() -> None:
    """Long-running loop. Spawned by main.py at app startup.

    P8: respects worker_state watermark — restarts don't re-fire a pass
    that just succeeded. The DRY_RUN gate makes the cost benign even
    without this, but the demote action (when enabled) is destructive
    enough to deserve the durable guard.
    """
    from brain.workers._boot import wait_for_health_bind
    from brain.workers._state_helper import get_watermark, save_watermark
    await wait_for_health_bind()
    while True:
        last = get_watermark("tier_worker")
        due = (
            last is None
            or (datetime.now(timezone.utc) - last).total_seconds() >= TIER_INTERVAL_SECONDS
        )
        if due:
            try:
                result = await run_tier_pass()
                save_watermark("tier_worker", payload=result)
            except Exception:
                logger.exception("tier_worker pass failed")
        await asyncio.sleep(min(TIER_INTERVAL_SECONDS, 600))
