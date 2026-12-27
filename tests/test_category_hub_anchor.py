"""Structural hub membership for lesson notes.

`hub_behaviour` was populated by a one-time backfill. Without an insert-time
mechanism it decays: every lesson created afterwards arrives unanchored and
nothing re-runs promotion. These tests pin the mechanism that stops that.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from brain.utils.anchor import (  # noqa: E402
    BEHAVIOUR_HUB_ID,
    anchor_category_hub,
    category_hub_for,
)

_RELATIONS = (
    "'related_to', 'cites', 'derives_from', 'contradicts', 'supports', "
    "'refines', 'precedes', 'similar_to', 'co_occurs', 'personality_link'"
)


@pytest.fixture
def conn(tmp_path):
    c = sqlite3.connect(str(tmp_path / "brain.db"))
    c.executescript(
        f"""
        CREATE TABLE notes (
            id TEXT PRIMARY KEY, title TEXT, category TEXT, body TEXT,
            tags TEXT, strength REAL, is_cluster INTEGER NOT NULL DEFAULT 0,
            created_at TEXT, updated_at TEXT, provenance TEXT
        );
        CREATE TABLE links (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id TEXT NOT NULL, target_id TEXT NOT NULL,
            relation TEXT NOT NULL DEFAULT 'related_to'
                CHECK (relation IN ({_RELATIONS})),
            base_strength REAL NOT NULL DEFAULT 0.5,
            reinforcement REAL NOT NULL DEFAULT 0.0,
            effective_strength REAL NOT NULL DEFAULT 0.5,
            decay_factor REAL NOT NULL DEFAULT 1.0,
            traversal_count INTEGER NOT NULL DEFAULT 0,
            last_traversed TEXT, created_at TEXT NOT NULL,
            provenance TEXT NOT NULL DEFAULT 'unknown'
                CHECK (provenance IN (
                    'manual', 'embedding', 'hebbian', 'lint', 'co_occurrence',
                    'personality', 'domain_cohesion', 'wikilink',
                    'legacy_pre_p3', 'unknown', 'orphan_guard'
                )),
            evidence_json TEXT NOT NULL DEFAULT '{{}}',
            created_by_run_id TEXT,
            UNIQUE(source_id, target_id, relation)
        );
        """
    )
    return c


def _note(c, note_id, category):
    c.execute(
        """INSERT INTO notes (id, title, category, body, tags, strength,
                              created_at, updated_at)
           VALUES (?, ?, ?, 'b', '[]', 5.0, 'now', 'now')""",
        (note_id, note_id, category),
    )


def _edges(c, source_id):
    return list(
        c.execute(
            "SELECT target_id, relation, provenance, evidence_json "
            "FROM links WHERE source_id = ?",
            (source_id,),
        )
    )


def test_category_hub_for_maps_only_lesson():
    assert category_hub_for("lesson") == BEHAVIOUR_HUB_ID
    assert category_hub_for("finding") is None
    assert category_hub_for("personality") is None
    assert category_hub_for(None) is None
    assert category_hub_for("") is None


def test_lesson_is_anchored_to_the_behaviour_hub(conn):
    _note(conn, BEHAVIOUR_HUB_ID, "reference")
    _note(conn, "lesson_a", "lesson")

    assert anchor_category_hub(conn, "lesson_a", "lesson", "now") is True

    edges = _edges(conn, "lesson_a")
    assert len(edges) == 1
    target, relation, provenance, evidence = edges[0]
    assert target == BEHAVIOUR_HUB_ID
    assert relation == "derives_from"
    # 'category_hub' is not in the schema's provenance CHECK list; reusing
    # 'manual' keeps the edge legal without a schema migration.
    assert provenance == "manual"
    assert json.loads(evidence)["kind"] == "category_hub"


def test_non_lesson_categories_are_not_anchored(conn):
    _note(conn, BEHAVIOUR_HUB_ID, "reference")
    _note(conn, "finding_a", "finding")

    assert anchor_category_hub(conn, "finding_a", "finding", "now") is False
    assert _edges(conn, "finding_a") == []


def test_missing_hub_writes_nothing_and_does_not_raise(conn):
    """Never emit an edge to a note that does not exist.

    `link_worker`, `graph_neighbors` and `_bulk_synaptic_scores` all assume
    every link endpoint is a real note; a dangling edge breaks them silently.
    """
    _note(conn, "lesson_a", "lesson")  # hub deliberately absent

    assert anchor_category_hub(conn, "lesson_a", "lesson", "now") is False
    assert _edges(conn, "lesson_a") == []
    dangling = conn.execute(
        """SELECT COUNT(*) FROM links l
           WHERE NOT EXISTS (SELECT 1 FROM notes n WHERE n.id = l.source_id)
              OR NOT EXISTS (SELECT 1 FROM notes n WHERE n.id = l.target_id)"""
    ).fetchone()[0]
    assert dangling == 0


def test_second_call_is_idempotent(conn):
    _note(conn, BEHAVIOUR_HUB_ID, "reference")
    _note(conn, "lesson_a", "lesson")

    assert anchor_category_hub(conn, "lesson_a", "lesson", "now") is True
    assert anchor_category_hub(conn, "lesson_a", "lesson", "later") is False
    assert len(_edges(conn, "lesson_a")) == 1


def test_anchor_is_additive_alongside_an_existing_semantic_edge(conn):
    """A lesson keeps its orphan-guard edge AND gains its structural one.

    Hub membership is not a similarity guess, so it must not be suppressed by
    the note already having been anchored semantically.
    """
    _note(conn, BEHAVIOUR_HUB_ID, "reference")
    _note(conn, "lesson_a", "lesson")
    _note(conn, "neighbour", "finding")
    conn.execute(
        """INSERT INTO links (source_id, target_id, relation, created_at,
                              provenance, evidence_json)
           VALUES ('lesson_a', 'neighbour', 'related_to', 'now',
                   'orphan_guard', '{}')"""
    )

    assert anchor_category_hub(conn, "lesson_a", "lesson", "now") is True

    targets = sorted(t for t, _r, _p, _e in _edges(conn, "lesson_a"))
    assert targets == ["hub_behaviour", "neighbour"]


def test_does_not_commit_so_caller_owns_the_transaction(conn):
    """The helper runs inside the note's transaction and must not commit it."""
    _note(conn, BEHAVIOUR_HUB_ID, "reference")
    conn.commit()

    conn.execute("BEGIN")
    _note(conn, "lesson_a", "lesson")
    assert anchor_category_hub(conn, "lesson_a", "lesson", "now") is True
    conn.execute("ROLLBACK")

    assert _edges(conn, "lesson_a") == []
    assert conn.execute(
        "SELECT COUNT(*) FROM notes WHERE id = 'lesson_a'"
    ).fetchone()[0] == 0


# ---------------------------------------------------------------------------
# Both endpoints must be real notes. The helper originally checked only the
# hub, so a caller passing a note_id that did not exist got a dangling edge —
# safe only by luck, because both call sites insert the note first.
# ---------------------------------------------------------------------------


def test_missing_source_note_writes_nothing(conn):
    _note(conn, BEHAVIOUR_HUB_ID, "reference")  # hub exists, source does not

    assert anchor_category_hub(conn, "ghost_lesson", "lesson", "now") is False
    assert _edges(conn, "ghost_lesson") == []
    dangling = conn.execute(
        """SELECT COUNT(*) FROM links l
           WHERE NOT EXISTS (SELECT 1 FROM notes n WHERE n.id = l.source_id)
              OR NOT EXISTS (SELECT 1 FROM notes n WHERE n.id = l.target_id)"""
    ).fetchone()[0]
    assert dangling == 0


# ---------------------------------------------------------------------------
# Reclassification must re-point the structural edge.
# ---------------------------------------------------------------------------


def test_reclassify_into_lesson_adds_the_anchor(conn):
    from brain.utils.anchor import sync_category_hub

    _note(conn, BEHAVIOUR_HUB_ID, "reference")
    _note(conn, "n1", "finding")

    res = sync_category_hub(conn, "n1", "finding", "lesson", "now")

    assert res["added"] is True
    assert [t for t, _r, _p, _e in _edges(conn, "n1")] == [BEHAVIOUR_HUB_ID]


def test_reclassify_out_of_lesson_removes_the_stale_anchor(conn):
    from brain.utils.anchor import sync_category_hub

    _note(conn, BEHAVIOUR_HUB_ID, "reference")
    _note(conn, "n1", "lesson")
    assert anchor_category_hub(conn, "n1", "lesson", "now") is True

    res = sync_category_hub(conn, "n1", "lesson", "finding", "now")

    assert res["removed"] is True
    assert _edges(conn, "n1") == [], "a non-lesson must not claim hub membership"


def test_reclassify_within_the_same_category_is_stable(conn):
    from brain.utils.anchor import sync_category_hub

    _note(conn, BEHAVIOUR_HUB_ID, "reference")
    _note(conn, "n1", "lesson")
    anchor_category_hub(conn, "n1", "lesson", "now")

    res = sync_category_hub(conn, "n1", "lesson", "lesson", "now")

    assert res["removed"] is False
    assert len(_edges(conn, "n1")) == 1


def test_reclassify_backfills_a_lesson_that_predates_the_mechanism(conn):
    """lesson -> lesson on an unanchored note should heal it, not no-op."""
    from brain.utils.anchor import sync_category_hub

    _note(conn, BEHAVIOUR_HUB_ID, "reference")
    _note(conn, "old_lesson", "lesson")  # never anchored

    res = sync_category_hub(conn, "old_lesson", "lesson", "lesson", "now")

    assert res["added"] is True
    assert [t for t, _r, _p, _e in _edges(conn, "old_lesson")] == [BEHAVIOUR_HUB_ID]


def test_category_matching_tolerates_case_and_whitespace():
    """`category_for_primary_tag` passes the tag value through verbatim, so
    `kind:Lesson` yielded category 'Lesson' and silently failed to anchor."""
    assert category_hub_for("Lesson") == BEHAVIOUR_HUB_ID
    assert category_hub_for("lesson ") == BEHAVIOUR_HUB_ID
    assert category_hub_for(" LESSON ") == BEHAVIOUR_HUB_ID
    assert category_hub_for("lessons") is None  # still not a match


def test_reclassify_does_not_destroy_a_curated_edge_to_the_same_hub(conn):
    """The DELETE must only remove edges this mechanism created.

    Matching on (source, target, relation) alone would also delete a
    hand-curated semantic `derives_from` edge pointing at the same hub.
    """
    from brain.utils.anchor import sync_category_hub

    _note(conn, BEHAVIOUR_HUB_ID, "reference")
    _note(conn, "n1", "lesson")
    anchor_category_hub(conn, "n1", "lesson", "now")  # structural edge
    conn.execute(
        """INSERT INTO links (source_id, target_id, relation, created_at,
                              provenance, evidence_json)
           VALUES ('n1', 'hub_behaviour', 'refines', 'now', 'manual',
                   '{"kind": "hand_curated"}')"""
    )

    sync_category_hub(conn, "n1", "lesson", "finding", "now")

    remaining = [(t, r) for t, r, _p, _e in _edges(conn, "n1")]
    assert remaining == [("hub_behaviour", "refines")], (
        "the curated edge must survive; only the structural one is removed"
    )


def test_reclassify_removes_a_backfilled_structural_edge_too(conn):
    """The 356 production edges were stamped by the original backfill with a
    different evidence kind; the DELETE must match those as well."""
    from brain.utils.anchor import sync_category_hub

    _note(conn, BEHAVIOUR_HUB_ID, "reference")
    _note(conn, "n1", "lesson")
    conn.execute(
        """INSERT INTO links (source_id, target_id, relation, created_at,
                              provenance, evidence_json)
           VALUES ('n1', 'hub_behaviour', 'derives_from', 'now', 'manual',
                   '{"kind": "lesson_to_behaviour_hub"}')"""
    )

    res = sync_category_hub(conn, "n1", "lesson", "finding", "now")

    assert res["removed"] is True
    assert _edges(conn, "n1") == []
