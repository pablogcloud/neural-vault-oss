#!/usr/bin/env python3
"""Queue unsorted content notes that have no prior categorization job."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain import database as DB
from brain.workers.categorization_worker import ensure_pending_job, note_content_hash
from scripts._vault_maintenance import CONTENT_NOTE_SQL, configure_db, parser, positive_int

LOG = logging.getLogger(__name__)
ELIGIBLE = f"""{CONTENT_NOTE_SQL} AND notes.category = 'unsorted'
    AND NOT EXISTS (SELECT 1 FROM categorization_jobs j WHERE j.note_id = notes.id)"""


def run(*, apply=False, limit=None, batch_size=100):
    if batch_size < 1 or (limit is not None and limit < 1):
        raise ValueError('batch_size and limit must be positive')
    conn = DB.get_connection()
    count = conn.execute(f'SELECT count(*) FROM notes WHERE {ELIGIBLE}').fetchone()[0]
    sample = conn.execute(f'SELECT id FROM notes WHERE {ELIGIBLE} ORDER BY id LIMIT ?', (min(limit or 10, 10),)).fetchall()
    result = dict(eligible=count, selected=min(count, limit) if limit else count,
                  sample_ids=[r['id'] for r in sample], enqueued=0, dry_run=not apply)
    if not apply:
        return result
    last_id = ''
    processed = 0
    while limit is None or processed < limit:
        size = min(batch_size, limit - processed) if limit else batch_size
        with DB.transaction(immediate=True) as conn:
            rows = conn.execute(f'SELECT id,title,body FROM notes WHERE {ELIGIBLE} AND id > ? ORDER BY id LIMIT ?', (last_id, size)).fetchall()
            for note in rows:
                job = ensure_pending_job(
                    conn, note['id'], note_content_hash(note['title'], note['body']),
                    baseline_category='unsorted', reason='admin backfill of never-queued unsorted notes',
                )
                result['enqueued'] += job['action'] in {'inserted', 'revived'}
        if not rows:
            break
        last_id = rows[-1]['id']
        processed += len(rows)
        LOG.info('processed=%d enqueued=%d', processed, result['enqueued'])
    return result


def main():
    p = parser(__doc__)
    p.add_argument('--limit', type=positive_int)
    p.add_argument('--batch-size', type=positive_int, default=100)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    configure_db(args.db)
    print(json.dumps(run(apply=args.apply, limit=args.limit, batch_size=args.batch_size), indent=2))


if __name__ == '__main__':
    main()
