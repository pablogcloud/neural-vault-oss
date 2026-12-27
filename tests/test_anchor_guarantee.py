# tests/test_anchor_guarantee.py
"""Orphan-guard: insert-time edge guarantee + backfill helper.

Fixture mirrors the real links.provenance CHECK from brain/schema.sql
(including orphan_guard) so illegal provenances cannot hide behind a
loosened test schema.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from brain import database as DB
from brain.api import ingest as I
from brain.utils import anchor as anchor_mod
from brain.utils.anchor import resolve_fallback_anchor
from brain.workers import ingest_worker as IW

import backfill_orphan_links as BF  # noqa: E402

# Real provenance CHECK (must match brain/schema.sql links table).
_PROVENANCE_CHECK = """CHECK (provenance IN (
            'manual', 'embedding', 'hebbian', 'lint',
            'co_occurrence', 'personality', 'domain_cohesion',
            'wikilink', 'legacy_pre_p3', 'unknown', 'orphan_guard'
        ))"""

_RELATION_CHECK = """CHECK (relation IN (
            'related_to', 'cites', 'derives_from', 'contradicts',
            'supports', 'refines', 'precedes', 'similar_to',
            'co_occurs', 'personality_link'
        ))"""


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    db_path = tmp_path / "brain.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        f"""
        CREATE TABLE notes (
            id TEXT PRIMARY KEY, title TEXT, category TEXT, body TEXT,
            tags TEXT, strength REAL, is_cluster INTEGER NOT NULL DEFAULT 0,
            created_at TEXT, updated_at TEXT,
            provenance TEXT, source_url TEXT, valid_until TEXT
        );
        CREATE TABLE chunks (note_id TEXT, title TEXT, body TEXT, tags TEXT);
        CREATE TABLE links (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id TEXT NOT NULL,
            target_id TEXT NOT NULL,
            relation TEXT NOT NULL DEFAULT 'related_to'
                {_RELATION_CHECK},
            base_strength REAL NOT NULL DEFAULT 0.5,
            reinforcement REAL NOT NULL DEFAULT 0.0,
            effective_strength REAL NOT NULL DEFAULT 0.5,
            decay_factor REAL NOT NULL DEFAULT 1.0,
            traversal_count INTEGER NOT NULL DEFAULT 0,
            last_traversed TEXT,
            created_at TEXT NOT NULL,
            provenance TEXT NOT NULL DEFAULT 'unknown'
                {_PROVENANCE_CHECK},
            evidence_json TEXT NOT NULL DEFAULT '{{}}',
            created_by_run_id TEXT,
            UNIQUE(source_id, target_id, relation)
        );
        -- Plain table stand-in for vec_chunks_v2 (no sqlite-vec in unit tests).
        CREATE TABLE vec_chunks_v2 (
            note_id TEXT PRIMARY KEY,
            embedding TEXT
        );
        """
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(DB, "DB_PATH", db_path)
    DB._local.conn = None
    monkeypatch.setattr(I, "INGEST_CLASSIFIED_TOKEN", "test-token")

    # macOS system Python ships sqlite without loadable extensions; the
    # production get_connection() always calls enable_load_extension(True).
    # Rebind to a plain connection for unit tests.
    def _plain_conn():
        if not hasattr(DB._local, "conn") or DB._local.conn is None:
            c = sqlite3.connect(str(db_path), timeout=30)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA busy_timeout=5000")
            DB._local.conn = c
        return DB._local.conn

    monkeypatch.setattr(DB, "get_connection", _plain_conn)
    yield db_path
    if getattr(DB._local, "conn", None) is not None:
        try:
            DB._local.conn.close()
        except Exception:
            pass
    DB._local.conn = None


def _seed_note(
    note_id,
    *,
    title=None,
    category="general",
    tags=None,
    is_cluster=0,
    body="body",
):
    tags = tags if tags is not None else []
    with DB.transaction() as conn:
        conn.execute(
            """INSERT INTO notes
                 (id, title, category, body, tags, strength, is_cluster,
                  created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, 4.0, ?, 't0', 't0')""",
            (
                note_id,
                title or note_id,
                category,
                body,
                json.dumps(tags),
                is_cluster,
            ),
        )


def _seed_hub(hub_id, title=None):
    _seed_note(hub_id, title=title or hub_id, category="entity", tags=[])


def _count_links(db_path, source_id=None):
    conn = sqlite3.connect(str(db_path))
    try:
        if source_id is None:
            return conn.execute("SELECT COUNT(*) FROM links").fetchone()[0]
        return conn.execute(
            "SELECT COUNT(*) FROM links WHERE source_id = ?", (source_id,)
        ).fetchone()[0]
    finally:
        conn.close()


def _links_for(db_path, source_id):
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT * FROM links WHERE source_id = ?", (source_id,)
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _note_exists(db_path, note_id):
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT 1 FROM notes WHERE id = ?", (note_id,)
        ).fetchone()
        return row is not None
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Helper unit tests
# ---------------------------------------------------------------------------


def test_helper_empty_db_returns_none(temp_db):
    with DB.transaction() as conn:
        # Brand-new note id, zero other notes, no embedding.
        result = resolve_fallback_anchor(
            conn, "lonely", [0.0] * 8, tags=[], category="general"
        )
    assert result is None


def test_helper_never_raises_on_empty(temp_db):
    with DB.transaction() as conn:
        # Even with None embedding / weird tags — must not raise.
        result = resolve_fallback_anchor(conn, "x", None, None, None)
    assert result is None


def test_tier2_fires_when_tags_match_hub(temp_db):
    """No close semantic neighbour → hub keyword match wins as tier 2."""
    _seed_hub("hub_engineering", title="Engineering")
    # An unrelated note so the DB is not empty, but no KNN path will fire
    # (we mock KNN to return nothing / far candidates).
    _seed_note("other", title="Other", tags=["subject:misc"])

    with DB.transaction() as conn:
        with patch.object(anchor_mod, "_knn_candidates", return_value=[]):
            result = resolve_fallback_anchor(
                conn,
                "orphan_trade",
                embedding=[0.1] * 8,
                tags=["subject:engineering", "testing"],
                category="finding",
            )

    assert result is not None
    assert result["target_id"] == "hub_engineering"
    assert result["relation"] == "derives_from"
    assert result["strength"] == pytest.approx(0.7)
    assert result["evidence"]["kind"] == "orphan_guard"
    assert result["evidence"]["tier"] == 2
    assert result["evidence"]["distance"] is None


def test_tier2_no_catch_all_hub(temp_db):
    """Unmatched tags must NOT invent a hub — even if hubs exist."""
    _seed_hub("hub_engineering")
    with DB.transaction() as conn:
        with patch.object(anchor_mod, "_knn_candidates", return_value=[]):
            result = resolve_fallback_anchor(
                conn,
                "orphan_personal",
                embedding=None,
                tags=["subject:personal", "hobby:cooking"],
                category="general",
            )
    assert result is None


def test_tier2_rejects_substring_false_positives(temp_db):
    """subject:notebook must NOT resolve to hub_neural_vault via bare 'note'."""
    _seed_hub("hub_neural_vault")
    _seed_hub("hub_engineering")
    _seed_hub("hub_projects")

    false_positive_cases = [
        (["subject:notebook"], "hub_neural_vault"),
        (["session:note-taking"], "hub_neural_vault"),
        (["subject:brainstem-research"], "hub_neural_vault"),
        (["hobby:trading-cards"], "hub_engineering"),
        (["subject:opus-dei"], "hub_projects"),
        (["subject:unit-a-license"], "hub_engineering"),
        (["subject:reengineering"], "hub_engineering"),
        (["subject:projector"], "hub_projects"),
    ]
    for tags, wrong_hub in false_positive_cases:
        with DB.transaction() as conn:
            with patch.object(anchor_mod, "_knn_candidates", return_value=[]):
                result = resolve_fallback_anchor(
                    conn,
                    "orphan_fp",
                    embedding=None,
                    tags=tags,
                    category="general",
                )
        assert result is None or result["target_id"] != wrong_hub, (
            f"tags={tags!r} wrongly resolved to {wrong_hub}: {result}"
        )


def test_tier2_hub_over_cap_falls_to_tier3(temp_db):
    """Saturated hubs must not absorb more guard edges."""
    _seed_hub("hub_engineering")
    _seed_note("far_neighbour", title="Far", tags=[])

    def degree_hub_saturated(conn, note_id):
        if note_id == "hub_engineering":
            return anchor_mod.MAX_HUB_LINKS
        return 0

    with DB.transaction() as conn:
        with patch.object(anchor_mod, "_degree", side_effect=degree_hub_saturated):
            with patch.object(
                anchor_mod,
                "_knn_candidates",
                return_value=[("far_neighbour", 1.1)],
            ):
                result = resolve_fallback_anchor(
                    conn,
                    "new_note",
                    embedding=[0.1] * 8,
                    tags=["subject:engineering"],
                    category="finding",
                )
    assert result is not None
    assert result["evidence"]["tier"] == 3
    assert result["target_id"] == "far_neighbour"


def test_knn_exception_degrades_to_tier2(temp_db):
    """Production _knn_candidates must swallow DB errors and let tier 2 run.

    Exercises the real _knn_candidates body: the fixture's plain
    vec_chunks_v2 table has no MATCH operator, so the production execute
    path raises and the helper's try/except returns [] → tier 2.
    """
    _seed_hub("hub_projects")

    with DB.transaction() as conn:
        # Do NOT patch _knn_candidates — the production function is under test.
        result = resolve_fallback_anchor(
            conn,
            "orphan_apu",
            embedding=[0.2] * 8,
            tags=["subject:billing-app"],
            category="project",
        )
    assert result is not None
    assert result["evidence"]["tier"] == 2
    assert result["target_id"] == "hub_projects"


def test_knn_exception_does_not_propagate(temp_db):
    """Helper must never raise even when internals explode."""

    def boom(*_a, **_k):
        raise RuntimeError("catastrophic knn failure")

    with DB.transaction() as conn:
        # Patch the private _resolve so the outer try/except is the net.
        with patch.object(anchor_mod, "_resolve", side_effect=boom):
            result = resolve_fallback_anchor(
                conn, "x", [0.0] * 4, tags=[], category="general"
            )
    assert result is None


def test_tier1_semantic_when_close_neighbour(temp_db):
    _seed_note("neighbour", title="Neighbour", tags=["x"])
    _seed_hub("hub_engineering")

    with DB.transaction() as conn:
        with patch.object(
            anchor_mod,
            "_knn_candidates",
            return_value=[("neighbour", 0.4)],
        ):
            result = resolve_fallback_anchor(
                conn,
                "new_note",
                embedding=[0.1] * 8,
                tags=["subject:engineering"],  # would also match tier 2
                category="finding",
            )
    assert result is not None
    assert result["evidence"]["tier"] == 1
    assert result["target_id"] == "neighbour"
    assert result["relation"] == "related_to"
    assert 0.3 <= result["strength"] <= 0.7


def test_tier3_weak_semantic_when_far(temp_db):
    """Distance past tier-1 threshold but within TIER3_MAX_DISTANCE → tier 3."""
    _seed_note("far_neighbour", title="Far", tags=[])
    # No hub keyword match. Distance 1.1: >0.95, <=1.2.
    with DB.transaction() as conn:
        with patch.object(
            anchor_mod,
            "_knn_candidates",
            return_value=[("far_neighbour", 1.1)],
        ):
            result = resolve_fallback_anchor(
                conn,
                "new_note",
                embedding=[0.1] * 8,
                tags=["subject:unrelated"],
                category="general",
            )
    assert result is not None
    assert result["evidence"]["tier"] == 3
    assert result["target_id"] == "far_neighbour"
    assert result["strength"] == pytest.approx(0.3)


def test_tier3_returns_none_beyond_max_distance(temp_db):
    """Near-orthogonal nearest neighbour → honest orphan, not fabricated edge."""
    _seed_note("orthogonal", title="Ortho", tags=[])
    with DB.transaction() as conn:
        with patch.object(
            anchor_mod,
            "_knn_candidates",
            return_value=[("orthogonal", 1.5)],
        ):
            result = resolve_fallback_anchor(
                conn,
                "new_note",
                embedding=[0.1] * 8,
                tags=["subject:unrelated"],
                category="general",
            )
    assert result is None


def test_excludes_cluster_and_degree_capped(temp_db):
    _seed_note("cluster_a", title="Cluster", category="clusters", is_cluster=1)
    _seed_note("capped", title="Capped", tags=[])
    _seed_note("ok", title="OK", tags=[])
    # Saturate capped to MAX_LINKS_PER_NODE.
    with DB.transaction() as conn:
        for i in range(anchor_mod.MAX_LINKS_PER_NODE):
            conn.execute(
                """INSERT INTO links
                     (source_id, target_id, relation, base_strength,
                      effective_strength, provenance, evidence_json, created_at)
                   VALUES (?, ?, 'related_to', 0.5, 0.5, 'manual', '{}', 't0')""",
                (f"filler_{i}", "capped"),
            )
        # filler notes need not exist for degree count on target

        with patch.object(
            anchor_mod,
            "_knn_candidates",
            return_value=[
                ("cluster_a", 0.1),
                ("capped", 0.2),
                ("ok", 0.3),
            ],
        ):
            result = resolve_fallback_anchor(
                conn, "new", [0.1] * 4, tags=[], category="general"
            )
    assert result is not None
    assert result["target_id"] == "ok"
    assert result["evidence"]["tier"] == 1


# ---------------------------------------------------------------------------
# Insert-path wiring
# ---------------------------------------------------------------------------


def test_create_note_without_hub_gets_exactly_one_edge(temp_db, monkeypatch):
    _seed_hub("hub_engineering", title="Engineering")
    monkeypatch.setattr(
        "brain.utils.embeddings.embed", lambda _t: [0.01] * 8
    )
    # No KNN signal: the public engineering tag selects the tier 2 hub.
    monkeypatch.setattr(anchor_mod, "_knn_candidates", lambda *a, **k: [])

    IW._create_note(
        title="Acme dashboard tweak",
        body="A note about acme-dashboard work.",
        category="finding",
        tags=["subject:engineering", "acme-dashboard"],
        target_hub_id=None,
        provenance="test",
    )

    # slugify of title
    note_id = IW._slugify("Acme dashboard tweak")
    links = _links_for(temp_db, note_id)
    assert len(links) == 1
    assert links[0]["target_id"] == "hub_engineering"
    assert links[0]["provenance"] == "orphan_guard"
    assert links[0]["relation"] == "derives_from"
    # Real CHECK: edge must actually exist under schema constraint.
    assert _count_links(temp_db, note_id) == 1


def test_create_note_with_hub_skips_orphan_guard(temp_db, monkeypatch):
    _seed_hub("hub_engineering")
    monkeypatch.setattr(
        "brain.utils.embeddings.embed", lambda _t: [0.01] * 8
    )
    called = {"n": 0}

    def spy(*_a, **_k):
        called["n"] += 1
        return None

    monkeypatch.setattr(anchor_mod, "resolve_fallback_anchor", spy)

    IW._create_note(
        title="Has hub already",
        body="body",
        tags=["subject:acme"],
        target_hub_id="hub_engineering",
    )
    note_id = IW._slugify("Has hub already")
    links = _links_for(temp_db, note_id)
    assert len(links) == 1
    assert links[0]["provenance"] == "manual"
    assert called["n"] == 0  # helper not invoked when hub is set


def test_guard_insert_failure_does_not_rollback_note(temp_db, monkeypatch):
    """Defect 4: guard-edge INSERT errors must not cost us the note."""
    from contextlib import contextmanager

    _seed_hub("hub_engineering")
    monkeypatch.setattr(
        "brain.utils.embeddings.embed", lambda _t: [0.01] * 8
    )
    monkeypatch.setattr(
        anchor_mod,
        "resolve_fallback_anchor",
        lambda *_a, **_k: {
            "target_id": "hub_engineering",
            "relation": "derives_from",
            "strength": 0.7,
            "evidence": {"kind": "orphan_guard", "tier": 2, "distance": None},
        },
    )

    # sqlite3.Connection.execute is read-only on this Python — wrap via a
    # proxy yielded from transaction so only the orphan_guard INSERT fails.
    class _ConnProxy:
        def __init__(self, real):
            self._real = real

        def execute(self, sql, parameters=()):
            # Production SQL embeds 'orphan_guard' as a literal, not a bind param.
            if (
                isinstance(sql, str)
                and "INSERT" in sql.upper()
                and "links" in sql
                and "orphan_guard" in sql
            ):
                raise sqlite3.OperationalError(
                    "simulated orphan_guard insert failure"
                )
            return self._real.execute(sql, parameters)

        def __getattr__(self, name):
            return getattr(self._real, name)

    original_transaction = DB.transaction

    @contextmanager
    def failing_guard_transaction(**kwargs):
        with original_transaction(**kwargs) as conn:
            yield _ConnProxy(conn)

    monkeypatch.setattr(DB, "transaction", failing_guard_transaction)

    IW._create_note(
        title="Survives guard failure",
        body="note body must persist",
        category="finding",
        tags=["subject:acme"],
        target_hub_id=None,
        provenance="test",
    )

    note_id = IW._slugify("Survives guard failure")
    assert _note_exists(temp_db, note_id)
    # Guard edge absent (INSERT failed) but note is intact.
    assert _count_links(temp_db, note_id) == 0


def test_ingest_classified_without_hub_gets_edge(temp_db, monkeypatch):
    _seed_hub("hub_neural_vault", title="Vault hub")
    monkeypatch.setattr(
        "brain.utils.embeddings.embed", lambda _t: [0.01] * 8
    )
    monkeypatch.setattr(anchor_mod, "_knn_candidates", lambda *a, **k: [])

    req = I.ClassifiedIngestRequest(
        title="Vault schema tweak",
        body="Changing synaptic link schema for the vault brain.",
        content_hash="abcdef0123456789deadbeef",
        primary_tag="subject:neural-vault",
        secondary_tags=["synaptic"],
        hub_id=None,
        run_id="test-run-1",
        strength=4.0,
    )
    result = asyncio.run(
        I.ingest_classified(req, authorization="Bearer test-token")
    )
    assert result["written"] is True
    note_id = result["note_id"]
    links = _links_for(temp_db, note_id)
    assert len(links) == 1
    assert links[0]["provenance"] == "orphan_guard"
    assert links[0]["created_by_run_id"] == "test-run-1"
    assert links[0]["target_id"] == "hub_neural_vault"


# ---------------------------------------------------------------------------
# Backfill
# ---------------------------------------------------------------------------


def test_backfill_idempotent(temp_db):
    _seed_hub("hub_engineering", title="Engineering")
    # Hub itself must not be an orphan, or it inflates the scan count.
    with DB.transaction() as conn:
        conn.execute(
            """INSERT INTO links
                 (source_id, target_id, relation, base_strength,
                  effective_strength, provenance, evidence_json, created_at)
               VALUES ('hub_engineering', 'hub_engineering', 'related_to', 1.0, 1.0,
                       'manual', '{}', 't0')"""
        )
    # Three orphans with a configured subject tag (tier 2).
    for i in range(3):
        _seed_note(
            f"orphan_{i}",
            title=f"Orphan {i}",
            tags=["subject:engineering"],
            category="finding",
        )

    conn = BF.open_db(temp_db)
    try:
        # First apply
        r1 = BF.run(conn, apply=True, limit=None, batch_size=2)
        assert r1["written"] == 3
        assert r1["tier_counts"][2] == 3
        assert r1["tier_counts"]["unresolved"] == 0
        assert _count_links(temp_db) == 4  # hub self-link + 3 new

        # Second apply: no remaining orphans → 0 writes
        r2 = BF.run(conn, apply=True, limit=None)
        assert r2["orphan_count"] == 0
        assert r2["written"] == 0
        assert _count_links(temp_db) == 4
    finally:
        conn.close()


def test_backfill_dry_run_writes_nothing(temp_db):
    _seed_hub("hub_engineering")
    _seed_note("o1", title="Deployment note", tags=["devops", "testing"])

    conn = BF.open_db(temp_db)
    try:
        r = BF.run(conn, apply=False, limit=None)
        assert r["apply"] is False
        assert r["written"] == 0
        assert r["tier_counts"][2] == 1
        assert _count_links(temp_db) == 0
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Migration re-entrancy. The rebuild's CREATE TABLE auto-commits, so a crash
# before the final commit strands an empty `*_og_new`. Without a defensive
# drop, every later attempt dies on "table already exists" -- which
# init_schema swallows as a warning, bricking the migration permanently and
# leaving orphan_guard edges undemotable. Regression test for that.
# ---------------------------------------------------------------------------

_ARCHIVE_DDL_NO_GUARD = """
CREATE TABLE links_archive (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    relation TEXT NOT NULL DEFAULT 'related_to',
    base_strength REAL NOT NULL DEFAULT 0.5,
    reinforcement REAL NOT NULL DEFAULT 0.0,
    effective_strength REAL NOT NULL DEFAULT 0.5,
    decay_factor REAL NOT NULL DEFAULT 1.0,
    traversal_count INTEGER NOT NULL DEFAULT 0,
    last_traversed TEXT,
    created_at TEXT NOT NULL,
    provenance TEXT NOT NULL DEFAULT 'unknown'
        CHECK (provenance IN (
            'manual', 'embedding', 'hebbian', 'lint',
            'co_occurrence', 'personality', 'domain_cohesion',
            'wikilink', 'legacy_pre_p3', 'unknown'
        )),
    evidence_json TEXT NOT NULL DEFAULT '{}',
    created_by_run_id TEXT,
    archived_at TEXT NOT NULL,
    archive_reason TEXT NOT NULL DEFAULT 'demoted',
    UNIQUE(source_id, target_id, relation)
)
"""


def _archive_db(tmp_path, with_stale_staging: bool):
    """links_archive carrying the pre-orphan_guard CHECK, plus one real row."""
    from brain import migrate as M

    p = tmp_path / "arch.db"
    c = sqlite3.connect(str(p))
    c.executescript(_ARCHIVE_DDL_NO_GUARD)
    c.execute(
        """INSERT INTO links_archive
             (source_id, target_id, relation, created_at, provenance,
              archived_at, archive_reason)
           VALUES ('a', 'b', 'related_to', 'now', 'unknown', 'now', 'demoted')"""
    )
    c.execute("CREATE INDEX idx_archive_source ON links_archive(source_id)")
    if with_stale_staging:
        # Simulate the interrupted-rebuild remnant.
        c.execute("CREATE TABLE links_archive_og_new (id INTEGER PRIMARY KEY)")
    c.commit()
    return p, c, M


def _archive_allows_guard(conn) -> bool:
    ddl = conn.execute(
        "SELECT sql FROM sqlite_master WHERE name='links_archive'"
    ).fetchone()[0]
    return "orphan_guard" in ddl


def test_archive_migration_adds_orphan_guard(tmp_path):
    _, conn, M = _archive_db(tmp_path, with_stale_staging=False)
    assert not _archive_allows_guard(conn)
    M._migrate_orphan_guard_provenance(conn)
    conn.commit()
    assert _archive_allows_guard(conn)
    assert conn.execute("SELECT COUNT(*) FROM links_archive").fetchone()[0] == 1
    assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"


def test_archive_migration_recovers_from_stale_staging_table(tmp_path):
    """A leftover *_og_new from an interrupted run must not brick the migration."""
    _, conn, M = _archive_db(tmp_path, with_stale_staging=True)
    M._migrate_orphan_guard_provenance(conn)
    conn.commit()
    assert _archive_allows_guard(conn), "migration bricked by stale staging table"
    assert conn.execute("SELECT COUNT(*) FROM links_archive").fetchone()[0] == 1
    leftover = conn.execute(
        "SELECT name FROM sqlite_master WHERE name LIKE '%_og_new'"
    ).fetchall()
    assert leftover == [], f"staging table left behind: {leftover}"


def test_archive_migration_is_idempotent(tmp_path):
    _, conn, M = _archive_db(tmp_path, with_stale_staging=False)
    M._migrate_orphan_guard_provenance(conn)
    conn.commit()
    before = conn.execute("SELECT COUNT(*) FROM links_archive").fetchone()[0]
    M._migrate_orphan_guard_provenance(conn)  # second run must no-op
    conn.commit()
    assert conn.execute("SELECT COUNT(*) FROM links_archive").fetchone()[0] == before
    assert _archive_allows_guard(conn)


def test_free_text_provenance_is_left_alone(tmp_path):
    """Production shape: no provenance CHECK -> no rebuild, rows untouched."""
    from brain import migrate as M

    p = tmp_path / "free.db"
    c = sqlite3.connect(str(p))
    c.execute(
        """CREATE TABLE links (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               source_id TEXT NOT NULL, target_id TEXT NOT NULL,
               relation TEXT NOT NULL DEFAULT 'related_to',
               created_at TEXT NOT NULL,
               provenance TEXT NOT NULL DEFAULT 'unknown')"""
    )
    # 'anchors' is not in schema.sql's relation CHECK; a rebuild would reject it.
    c.execute(
        """INSERT INTO links (source_id, target_id, relation, created_at, provenance)
           VALUES ('a','b','anchors','now','unknown')"""
    )
    c.commit()
    ddl_before = c.execute(
        "SELECT sql FROM sqlite_master WHERE name='links'"
    ).fetchone()[0]
    M._migrate_orphan_guard_provenance(c)
    c.commit()
    ddl_after = c.execute(
        "SELECT sql FROM sqlite_master WHERE name='links'"
    ).fetchone()[0]
    assert ddl_before == ddl_after, "free-text links table must not be rebuilt"
    assert c.execute(
        "SELECT relation FROM links"
    ).fetchone()[0] == "anchors"
