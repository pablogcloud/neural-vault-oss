#!/usr/bin/env python3
"""Rescore exact-default salience, with resumable success checkpoints and no fallback by default."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain import database as DB
from brain.utils import classification
from scripts._vault_maintenance import CONTENT_NOTE_SQL, configure_db, parser, positive_int

LOG = logging.getLogger(__name__)
# /ingest/classified has no dedicated note marker. Its optional manual hub
# link has this evidence, which remains identifiable after link archival.
CLASSIFIED_SQL = " AND ".join(
    f"""NOT EXISTS (SELECT 1 FROM {table} l WHERE l.source_id = notes.id
        AND json_extract(CASE WHEN json_valid(l.evidence_json)
            THEN l.evidence_json ELSE '{{}}' END, '$.kind') = 'off_host_classified')"""
    for table in ('links', 'links_archive')
)
ELIGIBLE = f'{CONTENT_NOTE_SQL} AND notes.strength = 4.0 AND {CLASSIFIED_SQL}'


def fingerprint(note):
    content = [note[key] for key in ('title', 'body', 'tags', 'category', 'provenance', 'source_url')]
    return hashlib.sha256(json.dumps(content, ensure_ascii=False).encode()).hexdigest()


def save_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=path.name + '.', delete=False) as out:
            temporary = Path(out.name)
            json.dump(state, out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run(*, apply=False, state=None, limit=None, sleep=1.0, backend='local-agents-only'):
    if limit is not None and limit < 1:
        raise ValueError('limit must be positive')
    if not math.isfinite(sleep) or sleep < 0:
        raise ValueError('sleep must be finite and nonnegative')
    if backend not in {'local-agents-only', 'environment'}:
        raise ValueError('backend must be local-agents-only or environment')
    state = Path(state) if state else DB.DB_PATH.parent / '.state' / 'rescore_default_salience.json'
    progress = dict(version=1, db=str(DB.DB_PATH.resolve()), completed={})
    if state.exists():
        progress = json.loads(state.read_text())
        if (progress.get('version') != 1 or progress.get('db') != str(DB.DB_PATH.resolve())
                or not isinstance(progress.get('completed'), dict)):
            raise ValueError('State file is not a checkpoint for this database')
    result = dict(eligible=0, processed=0, updated=0, failed=0, stale=0, resumed=0, sample_ids=[], dry_run=not apply)
    last_id = ''
    while True:
        rows = DB.read_query(f'SELECT * FROM notes WHERE {ELIGIBLE} AND id > ? ORDER BY id LIMIT 100', (last_id,))
        if not rows:
            break
        for note in rows:
            key = fingerprint(note)
            if progress['completed'].get(note['id']) == key:
                result['resumed'] += 1
                continue
            result['eligible'] += 1
            if len(result['sample_ids']) < 10:
                result['sample_ids'].append(note['id'])
            if not apply or (limit is not None and result['processed'] >= limit):
                continue
            if result['processed']:
                time.sleep(sleep)
            result['processed'] += 1
            try:
                tags = json.loads(note['tags'] or '[]')
                tags = tags if isinstance(tags, list) else []
            except (ValueError, TypeError):
                tags = []
            primary = next((t for t in tags if isinstance(t, str) and t.startswith('kind:')), f"kind:{note['category']}")
            metadata = dict(note_id=note['id'], source_type='admin_salience_rescore',
                            raw_title=note['title'], source_url=note['source_url'], secondary_tags=tags)
            try:
                score = classification.score_salience(
                    note['body'], metadata, primary,
                    backend=None if backend == 'environment' else backend,
                )
            except Exception:
                LOG.warning('Scoring failed for %s; left untouched', note['id'])
                result['failed'] += 1
                continue
            if not score.scored or score.infra_failed or not math.isfinite(score.strength):
                result['failed'] += 1
                continue
            with DB.transaction(immediate=True) as conn:
                # Model calls happen outside the write lock. Reject concurrent
                # edits, curation, tier updates, or deletion before applying.
                changed = conn.execute(
                    f'''UPDATE notes SET strength=?, updated_at=? WHERE id=? AND {ELIGIBLE}
                        AND title IS ? AND body IS ? AND tags IS ? AND category IS ?
                        AND updated_at IS ? AND provenance IS ? AND source_url IS ?''',
                    (score.strength, datetime.now(timezone.utc).isoformat(), note['id'],
                     note['title'], note['body'], note['tags'], note['category'], note['updated_at'],
                     note['provenance'], note['source_url']),
                ).rowcount
            if changed:
                result['updated'] += 1
                progress['completed'][note['id']] = key
                save_state(state, progress)
            else:
                result['stale'] += 1
            LOG.info('processed=%d updated=%d failed=%d', result['processed'], result['updated'], result['failed'])
        last_id = rows[-1]['id']
    return result


def main():
    p = parser(__doc__)
    p.add_argument('--state', type=Path, help='checkpoint (default: DB directory/.state/rescore_default_salience.json)')
    p.add_argument('--limit', type=positive_int)
    p.add_argument('--sleep', type=float, default=1.0, help='seconds between scoring calls')
    p.add_argument('--backend', choices=['local-agents-only', 'environment'], default='local-agents-only',
                   help='environment honours INGEST_CLASSIFY_BACKEND, including its quota-spending fallbacks')
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    configure_db(args.db)
    print(json.dumps(run(apply=args.apply, state=args.state, limit=args.limit, sleep=args.sleep, backend=args.backend), indent=2))


if __name__ == '__main__':
    main()
