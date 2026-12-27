#!/usr/bin/env python3
"""Remove orphan search index rows in a transaction. Preserve all notes and links."""
from __future__ import annotations

import json
import logging
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain import database as DB
from scripts._vault_maintenance import configure_db, parser

# chunks is itself FTS5. SQLite maintains its shadow tables on DELETE.
# Do not edit vector/FTS shadow tables or unrelated per-note history tables.
INDEX_TABLES = ('chunks', 'vec_chunks', 'vec_chunks_v2')


def cleanup(conn, *, apply):
    counts = {}
    for table in INDEX_TABLES:
        if not conn.execute('SELECT 1 FROM sqlite_master WHERE name=?', (table,)).fetchone():
            continue
        predicate = f'NOT EXISTS (SELECT 1 FROM notes WHERE notes.id = "{table}".note_id)'
        # Fail closed if an installed legacy vec table cannot be opened: the
        # transaction rolls back, including earlier FTS deletions.
        counts[table] = conn.execute(f'SELECT count(*) FROM "{table}" WHERE {predicate}').fetchone()[0]
        if apply and counts[table]:
            conn.execute('SAVEPOINT orphan_delete')
            try:
                conn.execute(f'DELETE FROM "{table}" WHERE {predicate}')
            except sqlite3.OperationalError as exc:
                conn.execute('ROLLBACK TO orphan_delete')
                ddl = conn.execute('SELECT sql FROM sqlite_master WHERE name=?', (table,)).fetchone()[0]
                if table == 'chunks' or 'using vec0' not in ddl.lower() or str(exc) != 'unknown error':
                    raise
                # sqlite-vec 0.1.1 cannot DELETE text primary keys. Rebuild
                # only this healthy index, preserving its exact DDL and all
                # survivor columns. DDL and inserts stay in the outer atomic
                # transaction; no writable_schema, shadow edits or DB swap.
                cursor = conn.execute(f'SELECT * FROM "{table}" WHERE NOT ({predicate})')
                columns = ','.join('"' + col[0].replace('"', '""') + '"' for col in cursor.description)
                survivors = cursor.fetchall()
                placeholders = ','.join('?' for _ in cursor.description)
                conn.execute(f'DROP TABLE "{table}"')
                conn.execute(ddl)
                conn.executemany(f'INSERT INTO "{table}" ({columns}) VALUES ({placeholders})', survivors)
                logging.info('%s: rebuilt index for sqlite-vec text-key DELETE compatibility', table)
            finally:
                conn.execute('RELEASE orphan_delete')
    return dict(orphans=counts, dry_run=not apply)


def run(*, apply=False):
    # get_connection loads sqlite-vec through the same path as the brain.
    if apply:
        with DB.transaction(immediate=True) as conn:
            return cleanup(conn, apply=True)
    return cleanup(DB.get_connection(), apply=False)


def main():
    p = parser(__doc__)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    configure_db(args.db)
    print(json.dumps(run(apply=args.apply), indent=2))


if __name__ == '__main__':
    main()
