# brain/database.py
from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from brain.config import DB_PATH

logger = logging.getLogger("database")

_local = threading.local()

# How often to re-stat DB_PATH looking for an inode swap. get_connection() is
# on every query path, so the check is throttled rather than run per call.
_INODE_CHECK_INTERVAL_SECONDS = float(
    os.environ.get("DB_INODE_CHECK_INTERVAL_SECONDS", "5")
)


def _current_inode() -> tuple[int, int] | None:
    """Identity of the file at DB_PATH as (st_dev, st_ino).

    Both fields: inode numbers are unique only WITHIN a device, so a symlinked
    or bind-mounted DB_PATH retargeted across filesystems can present the same
    numeric inode and hide a swap.
    """
    try:
        st = os.stat(str(DB_PATH))
        return (st.st_dev, st.st_ino)
    except OSError:
        return None


def _invalidate_connection() -> None:
    """Drop the cached handle and force the next call to re-stat immediately."""
    try:
        if getattr(_local, "conn", None) is not None:
            _local.conn.close()
    except Exception:  # noqa: BLE001
        pass
    _local.conn = None
    _local.conn_inode = None
    _local.inode_checked_at = 0.0


def _reconnect_if_swapped() -> None:
    """Drop the cached connection when DB_PATH now points at a new inode.

    Maintenance (`veclean`, `reembed`, restore-from-backup) swaps the database
    with `mv brain.db brain.db.bak-*`. `mv` rebinds the PATH but not open file
    descriptors, so a long-running process keeps reading and writing the
    RENAMED file — with no error, and with systemd still reporting the service
    active. A stale connection can leave new work unprocessed.

    Detection here is cheap and self-healing: notice the inode changed, close
    the stale handle, and let the next call reopen the live file.
    """
    now = time.monotonic()
    last = getattr(_local, "inode_checked_at", 0.0)
    if now - last < _INODE_CHECK_INTERVAL_SECONDS:
        return
    _local.inode_checked_at = now

    live = _current_inode()
    if live is None:
        return  # path temporarily absent mid-swap; keep the current handle
    held = getattr(_local, "conn_inode", None)
    if held is None and getattr(_local, "conn", None) is not None:
        # We hold a connection whose identity we never managed to record (the
        # stat failed at connect time). Every guard skips when entry identity
        # is None, so this connection is permanently unprotected — a later real
        # swap would leave it writing to the orphaned inode indefinitely.
        # Now that the path resolves again, drop it and reopen with a known
        # identity. Unknown must not persist as a silent exemption.
        logger.warning("connection has no recorded identity; reopening to establish one")
        _invalidate_connection()
        return
    if held is not None and live != held:
        logger.warning(
            "DB_PATH inode changed (%s -> %s) — the database file was swapped "
            "underneath this process. Reconnecting to the live file.",
            held, live,
        )
        try:
            _local.conn.close()
        except Exception:  # noqa: BLE001
            pass
        _local.conn = None


def get_connection() -> sqlite3.Connection:
    """Get thread-local WAL-mode connection, reopening it if the file was swapped."""
    _reconnect_if_swapped()
    if not hasattr(_local, "conn") or _local.conn is None:
        # Stamp the identity BEFORE connecting. If a swap lands between this
        # stat and the connect, the handle opens the NEW file while we recorded
        # the OLD identity — the next check then sees a mismatch and reconnects.
        # One redundant reconnect is the safe direction. Stamping AFTER the
        # connect inverts the race into the dangerous direction: the handle
        # would hold the OLD inode while we recorded the NEW one, so every
        # later comparison matches and the process stays orphaned forever —
        # exactly the failure this guard exists to prevent.
        _local.conn_inode = _current_inode()
        _local.inode_checked_at = time.monotonic()
        _local.conn = sqlite3.connect(str(DB_PATH), timeout=30)
        _local.conn.execute("PRAGMA journal_mode=WAL")
        _local.conn.execute("PRAGMA synchronous=NORMAL")
        _local.conn.execute("PRAGMA busy_timeout=5000")
        _local.conn.row_factory = sqlite3.Row
        from brain.note_visibility import resolved_valid_until

        _local.conn.create_function(
            "resolved_valid_until", 2, resolved_valid_until, deterministic=True
        )
        # Load sqlite-vec extension for vector search
        _local.conn.enable_load_extension(True)
        try:
            import sqlite_vec
            sqlite_vec.load(_local.conn)
        except Exception:
            pass  # sqlite-vec not available, vec_chunks queries will fail gracefully
    return _local.conn


class DatabaseSwappedError(RuntimeError):
    """Raised when DB_PATH was replaced while a transaction was open.

    The writes in that transaction target the file the handle still points at
    — now the renamed .bak — so committing would silently persist them
    somewhere nothing reads. Better to fail loudly and let the caller retry
    against the live file.
    """


@contextmanager
def transaction(*, immediate: bool = False):
    """Context manager for atomic writes.

    Immediate mode discards a leaked transaction before acquiring the writer
    lock; callers must not nest it inside an intentional transaction.

    Re-checks file identity before committing: `mv` mid-transaction leaves the
    handle bound to the renamed inode, and a plain commit would succeed
    against the wrong file, so the writes would be invisible in the live DB
    with no error anywhere.
    """
    depth = getattr(_local, "transaction_depth", 0)
    if immediate and depth > 0:
        raise RuntimeError("immediate transaction cannot be nested inside transaction()")
    conn = get_connection()
    entry_inode = getattr(_local, "conn_inode", None)

    def _safe_rollback() -> None:
        # Rollback can itself raise (closed handle, I/O on a swapped file).
        # It must never mask the error the caller actually needs to see.
        try:
            conn.rollback()
        except Exception:  # noqa: BLE001
            logger.warning("rollback failed; preserving original error", exc_info=True)

    # Body errors and the commit-time swap check are handled SEPARATELY. A
    # single try/except around both let the swap branch's own exception fall
    # into the body handler, which rolled back a connection this code had
    # already closed — and that secondary failure masked DatabaseSwappedError.
    _local.transaction_depth = depth + 1
    try:
        if immediate:
            if conn.in_transaction:
                logger.warning(
                    "leftover transaction on thread-local connection before BEGIN IMMEDIATE; rolling back"
                )
                conn.rollback()
            conn.execute("BEGIN IMMEDIATE")
        yield conn
    except BaseException:
        # BaseException, not Exception: asyncio.CancelledError, KeyboardInterrupt
        # and GeneratorExit all derive from BaseException. Catching only
        # Exception left the transaction OPEN when one of those unwound the
        # body — and the next unrelated transaction on this thread-local
        # connection would then commit both sets of writes together. The
        # workers are async and get cancelled on shutdown, so this is routine,
        # not exotic.
        _safe_rollback()
        raise
    finally:
        # Decrement rather than restore the entry value: if two transactions on
        # this thread exit out of order, restoring would strand a non-zero
        # depth and make every later immediate transaction raise.
        _local.transaction_depth = max(getattr(_local, "transaction_depth", 1) - 1, 0)

    live = _current_inode()
    # FAIL CLOSED on "don't know". `live is None` means DB_PATH does not
    # currently resolve — which is precisely the window BETWEEN the two `mv`
    # commands of a swap. Treating unknown as fine let the commit through to
    # the swapped-away inode, i.e. the exact failure this guard exists to
    # prevent. If we cannot identify the live file, roll back.
    if entry_inode is not None and (live is None or live != entry_inode):
        _safe_rollback()
        # Invalidate NOW rather than waiting for the throttled re-stat. The
        # caller's very next write (e.g. the ingest worker requeueing the job)
        # would otherwise reuse this same dead handle and raise again,
        # stranding the row in 'processing' — which the nightly drain then
        # reclaims and marks completed with no note written.
        _invalidate_connection()
        raise DatabaseSwappedError(
            f"DB_PATH changed identity mid-transaction "
            f"({entry_inode} -> {live}); rolled back rather than committing "
            f"to the swapped-away file. Retry."
        )

    try:
        conn.commit()
    except Exception:
        _safe_rollback()
        raise


def read_query(sql: str, params: tuple = ()) -> list:
    """Execute read query, return list of dicts."""
    conn = get_connection()
    rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def write_query(sql: str, params: tuple = ()) -> int:
    """Execute write query inside transaction, return lastrowid."""
    with transaction() as conn:
        cursor = conn.execute(sql, params)
        return cursor.lastrowid


def execute_script(sql: str):
    """Execute multi-statement SQL script."""
    conn = get_connection()
    conn.executescript(sql)
