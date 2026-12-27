"""Offline maintenance gates using the real schema, FTS, and sqlite-vec."""
import importlib
import json
from pathlib import Path

import pytest

from brain import database as DB
from brain.utils import classification as CL
from brain.workers import categorization_worker as CW


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(DB, 'DB_PATH', tmp_path / 'brain.db')
    DB._invalidate_connection()
    conn = DB.get_connection()
    conn.executescript((Path(DB.__file__).parent / 'schema.sql').read_text())
    yield conn
    DB._invalidate_connection()


def seed(conn, note_id, **kwargs):
    values = dict(id=note_id, title='Title', body='Useful content', category='unsorted',
                  strength=4.0, tags='["kind:unsorted"]', created_at='old', updated_at='old')
    values.update(kwargs)
    conn.execute(f"INSERT INTO notes ({','.join(values)}) VALUES ({','.join('?' for _ in values)})", tuple(values.values()))
    conn.commit()


def test_unsorted_guard_idempotence_and_dry_run(db):
    mod = importlib.import_module('scripts.backfill_unsorted_categorization')
    for note_id, attrs in [('eligible', {}), ('hub_test', {}), ('cluster', {'is_cluster': 1}),
                           ('system', {'category': 'system'}), ('curated', {}),
                           ('pending', {'review_status': 'pending'}), ('rejected', {'review_status': 'rejected'}),
                           ('withdrawn', {'retracted_at': 'now'}), ('labelled', {'category': 'lesson'})]:
        seed(db, note_id, **attrs)
    with DB.transaction(immediate=True):
        CW.ensure_pending_job(db, 'curated', CW.note_content_hash('Title', 'Useful content'), reason='seed')
        CW.supersede_categorizations_for_note(db, note_id='curated', reason='human curation', now='now')
    before = db.total_changes
    result = mod.run()
    assert result['eligible'] == 1
    assert result['sample_ids'] == ['eligible']
    assert db.total_changes == before
    result = mod.run(apply=True, batch_size=1)
    assert result['enqueued'] == 1
    assert mod.run(apply=True)['enqueued'] == 0
    rows = db.execute("SELECT note_id, baseline_category FROM categorization_jobs WHERE status='pending'").fetchall()
    assert [tuple(r) for r in rows] == [('eligible', 'unsorted')]


@pytest.mark.parametrize('vectors', [False, True])
def test_cleanup_orphans_dry_apply_and_preserve_notes_links(db, vectors):
    mod = importlib.import_module('scripts.cleanup_orphan_index_rows')
    seed(db, 'live')
    db.execute("INSERT INTO links(source_id,target_id,created_at) VALUES ('live','gone','old')")
    for note_id in ['live', 'gone', 'gone']:
        db.execute('INSERT INTO chunks(note_id,title,body,tags) VALUES (?, ?, ?, ?)', (note_id, 'Title', 'searchable', '[]'))
    if vectors:
        pytest.importorskip('sqlite_vec', reason='sqlite-vec unavailable; non-vector cleanup tested separately')
        db.execute('CREATE VIRTUAL TABLE vec_chunks_v2 USING vec0(note_id TEXT PRIMARY KEY, embedding FLOAT[2])')
        for note_id in ['live', 'vector-only', 'gone']:
            db.execute('INSERT INTO vec_chunks_v2 VALUES (?, ?)', (note_id, '[0.1,0.2]'))
    db.commit()
    before = db.total_changes
    expected = {'chunks': 2, **({'vec_chunks_v2': 2} if vectors else {})}
    assert mod.run()['orphans'] == expected
    assert db.total_changes == before
    assert mod.run(apply=True)['orphans'] == expected
    assert mod.run()['orphans'] == {k: 0 for k in expected}
    assert db.execute('SELECT COUNT(*) FROM notes').fetchone()[0] == 1
    assert db.execute('SELECT COUNT(*) FROM links').fetchone()[0] == 1
    assert db.execute("SELECT note_id FROM chunks WHERE chunks MATCH 'searchable'").fetchall()[0][0] == 'live'


def test_rescore_eligibility_failures_resume_and_dry_run(db, tmp_path, monkeypatch):
    mod = importlib.import_module('scripts.rescore_default_salience')
    for note_id, attrs in [('a', {}), ('b_failure', {}), ('c_same_score', {}),
                           ('different', {'strength': 4.0001}), ('hub_test', {}),
                           ('cluster', {'is_cluster': 1}), ('old_cluster', {'category': 'clusters'}),
                           ('system', {'category': 'system'}), ('classified', {}),
                           ('pending', {'review_status': 'pending'}), ('withdrawn', {'retracted_at': 'now'})]:
        seed(db, note_id, **attrs)
    db.execute("INSERT INTO links(source_id,target_id,created_at,evidence_json) VALUES ('classified','hub_test','old',?)", (json.dumps({'kind': 'off_host_classified'}),))
    db.commit()
    calls = []

    def score(content, metadata, tag, **kwargs):
        calls.append((metadata['note_id'], kwargs))
        if metadata['note_id'] == 'b_failure':
            return CL.SalienceResult(infra_failed=True)
        return CL.SalienceResult(strength=4.0 if metadata['note_id'] == 'c_same_score' else 8.0, scored=True)

    monkeypatch.setattr(CL, 'score_salience', score)
    state = tmp_path / 'progress.json'
    assert mod.run(state=state)['eligible'] == 3
    assert not calls and not state.exists()
    assert mod.run(apply=True, state=state, limit=1, sleep=0)['updated'] == 1
    assert mod.run(apply=True, state=state, sleep=0)['updated'] == 1
    calls.clear()
    mod.run(apply=True, state=state, sleep=0)
    assert [c[0] for c in calls] == ['b_failure']  # failed calls remain retryable
    assert calls[0][1] == {'backend': 'local-agents-only'}
    assert tuple(db.execute("SELECT strength,updated_at FROM notes WHERE id='b_failure'").fetchone()) == (4.0, 'old')
    assert db.execute("SELECT strength FROM notes WHERE id='a'").fetchone()[0] == 8.0


@pytest.mark.parametrize('payload', [None, {}, {'strength': 'bad'}, {'strength': float('nan')}, {'strength': True}, {'strength': 8}])
def test_local_only_salience_never_calls_claude(monkeypatch, payload):
    monkeypatch.setenv('INGEST_CLASSIFY_BACKEND', 'claude')
    monkeypatch.setattr(CL, 'load_taxonomy', lambda: object())
    def local(*args):
        if payload is None:
            raise RuntimeError('unavailable')
        return payload
    monkeypatch.setattr(CL, '_local_agents_classify_raw', local)
    monkeypatch.setattr(CL, '_run_cli', lambda *a: pytest.fail('Claude quota path called'))
    result = CL.score_salience('body', {}, 'kind:lesson', backend='local-agents-only')
    assert result.scored is (payload == {'strength': 8})


def test_rescore_rechecks_note_after_provider_call(db, tmp_path, monkeypatch):
    mod = importlib.import_module('scripts.rescore_default_salience')
    seed(db, 'changed')
    def score(*args, **kwargs):
        with DB.transaction(immediate=True):
            db.execute("UPDATE notes SET body='curated meanwhile', updated_at='new' WHERE id='changed'")
        return CL.SalienceResult(strength=9, scored=True)
    monkeypatch.setattr(CL, 'score_salience', score)
    assert mod.run(apply=True, state=tmp_path / 'progress.json', sleep=0)['updated'] == 0
    assert db.execute("SELECT strength FROM notes WHERE id='changed'").fetchone()[0] == 4.0


def test_cleanup_rolls_back_fts_and_vector_rebuild_on_error(db):
    mod = importlib.import_module('scripts.cleanup_orphan_index_rows')
    pytest.importorskip('sqlite_vec')
    seed(db, 'live')
    db.execute("INSERT INTO chunks(note_id,body) VALUES ('gone','orphan')")
    db.execute('CREATE VIRTUAL TABLE vec_chunks USING vec0(note_id TEXT PRIMARY KEY, embedding FLOAT[2])')
    db.execute("INSERT INTO vec_chunks VALUES ('live', '[0.1,0.2]')")
    db.execute("INSERT INTO vec_chunks VALUES ('gone', '[0.2,0.3]')")
    # Later table fails after both FTS deletion and the legacy vec rebuild.
    db.execute('CREATE TABLE vec_chunks_v2 (wrong_column TEXT)')
    db.commit()
    before = [tuple(r) for r in db.execute('SELECT * FROM vec_chunks')]
    with pytest.raises(Exception, match='note_id'):
        mod.run(apply=True)
    assert db.execute('SELECT count(*) FROM chunks').fetchone()[0] == 1
    assert [tuple(r) for r in db.execute('SELECT * FROM vec_chunks')] == before


def test_unsorted_limit_and_all_prior_jobs_are_skipped(db):
    mod = importlib.import_module('scripts.backfill_unsorted_categorization')
    for name in ['a', 'b', 'cluster_old', 'previous']:
        seed(db, name)
    with DB.transaction(immediate=True):
        CW.ensure_pending_job(db, 'previous', 'old-content-hash', reason='seed')
        db.execute("UPDATE categorization_jobs SET status='superseded', error='human curation'")
    assert mod.run(limit=1)['selected'] == 1
    assert mod.run(apply=True, limit=1)['enqueued'] == 1
    assert mod.run(apply=True)['enqueued'] == 1
    assert mod.run()['eligible'] == 0


def test_environment_backend_uses_existing_routing(monkeypatch):
    monkeypatch.setenv('INGEST_CLASSIFY_BACKEND', 'local-agents')
    monkeypatch.setattr(CL, 'load_taxonomy', lambda: object())
    monkeypatch.setattr(CL, '_local_agents_classify_raw', lambda *a: {'strength': 7})
    monkeypatch.setattr(CL, '_run_cli', lambda *a: pytest.fail('environment backend ignored'))
    assert CL.score_salience('body', {}, 'kind:lesson').strength == 7


@pytest.mark.parametrize('raw', ['{}', '{"strength":"oops"}', '{"strength":null}', '{"strength":true}', '{"strength":7,"error":"failed"}', '{"strength":3}'])
def test_claude_default_results_are_not_real_scores(monkeypatch, raw):
    monkeypatch.setenv('INGEST_CLASSIFY_BACKEND', 'claude')
    monkeypatch.setattr(CL, '_run_cli', lambda *a: raw)
    result = CL.score_salience('body', {}, 'kind:lesson')
    assert result.scored is (raw == '{"strength":3}')


def test_rescore_excludes_archived_classified_evidence_and_handles_bad_json(db):
    mod = importlib.import_module('scripts.rescore_default_salience')
    seed(db, 'classified')
    seed(db, 'ordinary')
    db.execute("INSERT INTO links_archive(source_id,target_id,created_at,archived_at,archive_reason,evidence_json) VALUES ('classified','hub','old','old','test',?)", (json.dumps({'kind': 'off_host_classified'}),))
    db.execute("INSERT INTO links(source_id,target_id,created_at,evidence_json) VALUES ('ordinary','hub','old','not-json')")
    db.commit()
    assert mod.run()['sample_ids'] == ['ordinary']
