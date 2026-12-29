"""Hourly, local review of closed personal sessions. No LLM or outbound calls."""
from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid

from brain import database as db, learning
from brain.auth_company import company_vault_enabled
from brain.workers._boot import wait_for_health_bind

log = logging.getLogger(__name__)
INTERVAL = 3600
LEASE = 300
BATCH = 32


def enabled():
    return (not company_vault_enabled()
            and os.getenv("VAULT_LEARNING_ENABLED", "").strip().lower() in {"1", "yes", "true", "on"})


def run_once(*, manual=False):
    """A crashed pass may restart. Per-session decisions and votes are idempotent."""
    if company_vault_enabled() or not (manual or enabled()):
        return {"state": "disabled"}
    owner = uuid.uuid4().hex
    now = int(time.time())
    with db.transaction(immediate=True) as conn:
        conn.execute("INSERT OR IGNORE INTO learning_clock(singleton) VALUES (1)")
        clock = conn.execute("SELECT * FROM learning_clock WHERE singleton=1").fetchone()
        if clock["owner"] and clock["lease_until"] > now:
            return {"state": "busy"}
        if not manual and clock["hourly_at"] is not None and now < clock["hourly_at"] + INTERVAL:
            return {"state": "current"}
        conn.execute("UPDATE learning_clock SET owner=?,lease_until=? WHERE singleton=1", (owner, now + LEASE))
        # Foreign keys can be off in older installations.
        conn.execute("""DELETE FROM learning_audits WHERE NOT EXISTS
                        (SELECT 1 FROM sessions s WHERE s.id=learning_audits.session_id
                         AND s.ended_at IS NOT NULL AND s.source<>?)""", (learning.RECORDER,))
        conn.execute("DELETE FROM learning_votes WHERE session_id NOT IN (SELECT session_id FROM learning_audits)")
    count = 0
    after = ""
    try:
        while True:
            # Release the write lock between small batches. A full pass picks up
            # late ratings and changes to the source, even after a restart.
            with db.transaction(immediate=True) as conn:
                if not conn.execute("UPDATE learning_clock SET lease_until=? WHERE owner=?",
                                    (int(time.time()) + LEASE, owner)).rowcount:
                    return {"state": "superseded"}
                rows = conn.execute(
                    """SELECT id FROM sessions WHERE id>? AND ended_at IS NOT NULL AND source<>?
                       ORDER BY id LIMIT ?""", (after, learning.RECORDER, BATCH)
                ).fetchall()
                for row in rows:
                    after = row["id"]
                    learning.audit(conn, after)
                    count += 1
                if len(rows) < BATCH:
                    finished = int(time.time())
                    conn.execute("""UPDATE learning_clock SET owner=NULL,lease_until=NULL,
                                    completed_at=?, hourly_at=coalesce(?,hourly_at) WHERE owner=?""",
                                 (finished, None if manual else finished, owner))
                    return {"state": "complete", "audited": count}
    except Exception:
        with db.transaction(immediate=True) as conn:
            conn.execute("UPDATE learning_clock SET owner=NULL,lease_until=NULL WHERE owner=?", (owner,))
        raise


async def learning_loop():
    await wait_for_health_bind()
    while enabled():
        try:
            result = await asyncio.to_thread(run_once)
            delay = INTERVAL if result["state"] == "complete" else 60
        except Exception as exc:
            log.warning("Lesson audit failed (%s). Will retry.", type(exc).__name__)
            delay = 60
        await asyncio.sleep(delay)
