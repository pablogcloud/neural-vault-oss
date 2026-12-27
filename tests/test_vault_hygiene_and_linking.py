# tests/test_vault_hygiene_and_linking.py
"""Taxonomy kinds/overlay, ingest hygiene, dedup, retirement, linking, tiering."""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from brain.utils import classification as C
from brain.utils import ingest_hygiene as H
from brain.utils.ingest_hygiene import (
    DURABLE_CATEGORIES,
    consolidate_into_canonical,
    find_write_time_duplicate,
    match_junk_rule,
    retire_cold_notes,
)
from brain.workers import ingest_worker as IW
from brain.workers import link_worker as LW
from brain.workers import tier_worker as TW

REPO_ROOT = Path(__file__).resolve().parent.parent
HYGIENE_PATH = REPO_ROOT / "brain" / "utils" / "ingest_hygiene.py"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat()


# ---------------------------------------------------------------------------
# Taxonomy: new kinds + overlay
# ---------------------------------------------------------------------------

def test_new_kinds_present_and_existing_intact():
    tax = C.load_taxonomy(force=True)
    kinds = tax.axes["kind"]["values"]
    for name in ("preference", "procedure", "handoff"):
        assert name in kinds, name
        assert kinds[name].get("description")
    for name in ("solution", "problem", "finding", "lesson", "decision",
                 "entity", "tool", "insight", "cluster", "artifact", "unsorted"):
        assert name in kinds, name
    # Existing subjects/hubs untouched.
    assert "engineering" in tax.axes["subject"]["values"]
    assert "hub_engineering" in tax.hubs
    for tag in ("kind:preference", "kind:procedure", "kind:handoff"):
        assert tag in tax.all_tags
        assert C.category_for_primary_tag(tag) == tag.split(":")[1]


def test_taxonomy_overlay_merges_axes_hubs_and_cache_key(tmp_path, monkeypatch):
    overlay = tmp_path / "taxonomy.overlay.yaml"
    overlay.write_text(
        "axes:\n"
        "  subject:\n"
        "    values:\n"
        "      acme-corp:\n"
        "        description: 'Acme overlay subject'\n"
        "        hub_id: hub_acme\n"
        "  kind:\n"
        "    values:\n"
        "      checklist:\n"
        "        description: 'Overlay-only kind value'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("VAULT_TAXONOMY_OVERLAY", str(overlay))
    tax = C.load_taxonomy(force=True)
    assert "acme-corp" in tax.axes["subject"]["values"]
    assert "checklist" in tax.axes["kind"]["values"]
    # Core values survive the merge.
    assert "engineering" in tax.axes["subject"]["values"]
    assert "solution" in tax.axes["kind"]["values"]

    # Hub overlay + mtime cache invalidation without force.
    overlay.write_text(
        "axes:\n"
        "  subject:\n"
        "    values:\n"
        "      acme-corp:\n"
        "        description: 'Acme overlay subject v2'\n"
        "hubs:\n"
        "  hub_acme:\n"
        "    kind: entity\n"
        "    primary_tag: 'subject:acme-corp'\n"
        "    description: 'Overlay hub'\n",
        encoding="utf-8",
    )
    future = overlay.stat().st_mtime + 5
    os.utime(overlay, (future, future))
    tax2 = C.load_taxonomy()
    assert "hub_acme" in tax2.hubs
    assert tax2.axes["subject"]["values"]["acme-corp"]["description"] == "Acme overlay subject v2"


def test_taxonomy_overlay_missing_file_falls_back(monkeypatch):
    monkeypatch.setenv("VAULT_TAXONOMY_OVERLAY", "/nonexistent/taxonomy.yaml")
    tax = C.load_taxonomy(force=True)
    assert "solution" in tax.axes["kind"]["values"]


# ---------------------------------------------------------------------------
# Junk rules
# ---------------------------------------------------------------------------

LONG = "This is a sufficiently long body of real vault knowledge worth keeping."

JUNK_CASES = [
    ("any_work_session_passed_stub",
     "[work] Session used 42 tool calls. Errors: none. Grade: passed. " + LONG),
    ("reminder_decision_error",
     "[error] submit_reminder_decision failed with a timeout. " + LONG),
    ("leaked_t3_instructions",
     "<t3_code_instructions>secret harness text</t3_code_instructions> " + LONG),
    ("leaked_t3_instructions",
     "<runtime_info>In case you're asked: you are running in T3 Code</runtime_info> " + LONG),
    ("leaked_t3_system_notice",
     "[work] [T3 Code: the agent in T3 thread abc sent this message] " + LONG),
    ("leaked_t3_system_notice",
     "[error] [T3 Code: scheduled task 'nightly' fired] " + LONG),
    ("leaked_delegated_task_header",
     "[gap] Delegated task node:delegated-task:123 " + LONG),
    ("leaked_next_msg_predictor",
     "Predict the next message the user will send in this conversation. " + LONG),
    ("leaked_reviewer_prompt",
     "Act as the review sub-agent for this task and check the diff. " + LONG),
    ("leaked_reviewer_prompt",
     "You are an adversarial reviewer. Your job is to REFUTE the claim. " + LONG),
    ("raw_html_doctype_scrape",
     "<!DOCTYPE html>\n<html><head><title>Scrape</title></head></html>"),
]


@pytest.mark.parametrize("rule,body", JUNK_CASES)
def test_junk_rules_positive(rule, body):
    assert H.JUNK_RULES  # compiled tuple exists
    assert match_junk_rule("Some title", body) == rule


def test_all_eight_named_rules_exist():
    names = {name for name, _ in H.JUNK_RULES}
    assert names == {
        "any_work_session_passed_stub", "reminder_decision_error",
        "leaked_t3_instructions", "leaked_t3_system_notice",
        "leaked_delegated_task_header", "leaked_next_msg_predictor",
        "leaked_reviewer_prompt", "raw_html_doctype_scrape",
    }


def test_junk_negative_controls_real_content():
    real_notes = [
        "Fixed the polygon RPC empty-hex bug by normalizing 0x to 0x0; "
        "the test suite now passes with no errors in the ingest path.",
        "We call submit_reminder_decision from the scheduler; the function "
        "records the user choice and never raises on a missing row.",
        "The scraper discussion explains why a leading <!DOCTYPE html> "
        "marker means raw HTML was stored instead of extracted text.",
        "Grade the response on accuracy; passed tests are evidence, "
        "but a session summary alone is not knowledge.",
        "Act as the deploy lead for this task: run backups first, then migrate.",
    ]
    for body in real_notes:
        assert match_junk_rule("Real note", body) is None, body


def test_tiny_stub_and_exemptions():
    assert match_junk_rule("t", "short") == "empty_or_tiny_stub"
    assert match_junk_rule("t", "   ") == "empty_or_tiny_stub"
    for cat in ("entity", "axis", "subject", "cluster"):
        assert match_junk_rule("t", "short", cat) is None
    assert match_junk_rule("t", LONG, "") is None


def test_hub_notes_never_match_junk():
    body = "<!DOCTYPE html>\n" + LONG
    assert match_junk_rule("hub_engineering", body) is None
    assert match_junk_rule("Title", body, note_id="hub_engineering") is None


# ---------------------------------------------------------------------------
# In-memory DB helpers
# ---------------------------------------------------------------------------

def _mem_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE notes (
            id TEXT PRIMARY KEY, title TEXT NOT NULL DEFAULT '',
            category TEXT NOT NULL DEFAULT 'general', body TEXT NOT NULL DEFAULT '',
            tags TEXT DEFAULT '[]', strength REAL DEFAULT 4.0,
            is_cluster INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            provenance TEXT, source_url TEXT, valid_until TEXT,
            retracted_at TEXT, sensitivity TEXT NOT NULL DEFAULT 'unknown',
            publication_state TEXT NOT NULL DEFAULT 'quarantine',
            division TEXT, owner TEXT, rights TEXT
        );
        CREATE TABLE links (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id TEXT NOT NULL, target_id TEXT NOT NULL,
            relation TEXT NOT NULL DEFAULT 'related_to',
            effective_strength REAL NOT NULL DEFAULT 0.5,
            traversal_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL, provenance TEXT NOT NULL DEFAULT 'unknown'
        );
        CREATE TABLE recall_ledger (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            matched_ids TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL DEFAULT ''
        );
        """
    )
    return conn


def _add_note(conn, nid, category="lesson", *, days_old=1, strength=4.0,
              tags=None, retracted=False, is_cluster=0, provenance="codex",
              valid_until=None, sensitivity="unknown", division=None,
              owner=None, publication_state="quarantine", rights=None):
    ts = _iso(_now() - timedelta(days=days_old))
    conn.execute(
        """INSERT INTO notes (id, title, category, body, tags, strength, is_cluster,
               created_at, updated_at, provenance, valid_until, retracted_at,
               sensitivity, division, owner, publication_state, rights)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (nid, f"Title {nid}", category, LONG, json.dumps(tags or []), strength,
         is_cluster, ts, ts, provenance, valid_until,
         ts if retracted else None, sensitivity, division, owner,
         publication_state, rights),
    )


def _add_link(conn, source, target, relation="related_to", *, days_old=90,
              strength=0.1, traversal=0, provenance="hebbian"):
    conn.execute(
        """INSERT INTO links (source_id, target_id, relation, effective_strength,
               traversal_count, created_at, provenance)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (source, target, relation, strength, traversal,
         _iso(_now() - timedelta(days=days_old)), provenance),
    )


# ---------------------------------------------------------------------------
# Write-time dedup + consolidation
# ---------------------------------------------------------------------------

def _stub_vec(monkeypatch, rows):
    import brain.utils.vec_knn as vec_mod
    monkeypatch.setattr(vec_mod, "vec_knn", lambda conn, emb, k=5: rows)


def test_find_duplicate_same_category_and_rights(monkeypatch):
    conn = _mem_conn()
    _add_note(conn, "dup1", "lesson", strength=6.0, tags=["kind:lesson"])
    # cosine 0.97 -> distance sqrt(2*(1-0.97))
    _stub_vec(monkeypatch, [("dup1", 0.2449)])
    found = find_write_time_duplicate(
        conn, [0.1, 0.2], "lesson",
        rights_key=("unknown", None, None, "quarantine"),
    )
    assert found is not None
    assert found["id"] == "dup1"
    assert found["cosine"] == pytest.approx(0.97, abs=0.01)
    assert found["strength"] == 6.0
    assert found["tags"] == ["kind:lesson"]


def test_find_duplicate_rights_isolation(monkeypatch):
    conn = _mem_conn()
    _add_note(conn, "secret1", "lesson", sensitivity="confidential")
    _stub_vec(monkeypatch, [("secret1", 0.1)])
    assert find_write_time_duplicate(
        conn, [0.1], "lesson",
        rights_key=("unknown", None, None, "quarantine"),
    ) is None
    assert find_write_time_duplicate(conn, [0.1], "lesson") is not None


def test_find_duplicate_category_retracted_cluster_threshold(monkeypatch):
    conn = _mem_conn()
    _add_note(conn, "othercat", "finding")
    _add_note(conn, "gone", "lesson", retracted=True)
    _add_note(conn, "clust", "lesson", is_cluster=1)
    _add_note(conn, "weak", "lesson")
    _stub_vec(monkeypatch, [("othercat", 0.1)])
    assert find_write_time_duplicate(conn, [0.1], "lesson") is None
    _stub_vec(monkeypatch, [("gone", 0.1)])
    assert find_write_time_duplicate(conn, [0.1], "lesson") is None
    _stub_vec(monkeypatch, [("clust", 0.1)])
    assert find_write_time_duplicate(conn, [0.1], "lesson") is None
    # cosine 0.5 < 0.94
    _stub_vec(monkeypatch, [("weak", 1.0)])
    assert find_write_time_duplicate(conn, [0.1], "lesson") is None


def test_find_duplicate_fails_open_without_vec(monkeypatch):
    conn = _mem_conn()
    _add_note(conn, "n1", "lesson")

    def boom(*a, **k):
        raise RuntimeError("no sqlite-vec")

    import brain.utils.vec_knn as vec_mod
    monkeypatch.setattr(vec_mod, "vec_knn", boom)
    assert find_write_time_duplicate(conn, [0.1], "lesson") is None


def test_consolidate_bumps_strength_merges_tags_and_cap():
    conn = _mem_conn()
    _add_note(conn, "canon", "lesson", strength=4.0, tags=["kind:lesson"],
              provenance="claude")
    _add_note(conn, "capped", "lesson", strength=9.8, tags=[], provenance="claude")
    now = _iso(_now())
    consolidate_into_canonical(conn, "canon", now=now,
                               new_tags=["kind:lesson", "subject:acme"],
                               provenance="codex")
    row = conn.execute("SELECT * FROM notes WHERE id='canon'").fetchone()
    assert row["strength"] == pytest.approx(4.5)
    assert row["updated_at"] == now
    assert json.loads(row["tags"]) == ["kind:lesson", "subject:acme", "confirmed_by:codex"]
    # Same provenance does not re-stamp; strength cap holds.
    consolidate_into_canonical(conn, "canon", now=now, provenance="claude")
    row = conn.execute("SELECT * FROM notes WHERE id='canon'").fetchone()
    assert "confirmed_by:claude" not in json.loads(row["tags"])
    consolidate_into_canonical(conn, "capped", now=now)
    assert conn.execute("SELECT strength FROM notes WHERE id='capped'").fetchone()[0] == 10.0
    assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 2


# ---------------------------------------------------------------------------
# Cold retirement
# ---------------------------------------------------------------------------

def _retire_fixture(conn):
    _add_note(conn, "art_cold", "artifact", days_old=90)
    _add_note(conn, "art_typed", "artifact", days_old=90)
    _add_note(conn, "art_related_only", "artifact", days_old=90)
    _add_note(conn, "art_recalled", "artifact", days_old=90)
    _add_note(conn, "art_recent", "artifact", days_old=5)
    _add_note(conn, "other", "lesson", days_old=90)
    _add_link(conn, "art_typed", "other", "solution_to")
    _add_link(conn, "art_related_only", "other", "related_to")
    conn.execute(
        "INSERT INTO recall_ledger (matched_ids) VALUES (?)",
        (json.dumps(["art_recalled"]),),
    )
    past = (_now() - timedelta(days=1)).date().isoformat()
    future = (_now() + timedelta(days=30)).date().isoformat()
    _add_note(conn, "hand_expired", "handoff", days_old=2, valid_until=past)
    _add_note(conn, "hand_old", "handoff", days_old=20, valid_until=future)
    _add_note(conn, "hand_fresh", "handoff", days_old=2, valid_until=future)
    _add_note(conn, "pref_old", "preference", days_old=365)
    _add_note(conn, "lesson_old", "lesson", days_old=365)
    for cat in DURABLE_CATEGORIES:
        _add_note(conn, f"durable_{cat}", cat, days_old=365)


def test_retire_dry_run_then_apply_tombstones_only():
    conn = _mem_conn()
    _retire_fixture(conn)
    before = conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]

    dry = retire_cold_notes(conn, dry_run=True)
    assert set(dry["artifact_ids"]) == {"art_cold", "art_related_only"}
    assert set(dry["handoff_ids"]) == {"hand_expired", "hand_old"}
    assert dry["retired"] == 0
    assert conn.execute(
        "SELECT retracted_at FROM notes WHERE id='art_cold'"
    ).fetchone()[0] is None

    applied = retire_cold_notes(conn, dry_run=False)
    assert applied["retired"] == 4
    assert applied["dry_run"] is False
    # Tombstone only: row count unchanged, retracted_at set, tags appended.
    assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == before
    for nid, tag in [("art_cold", "retire:cold-artifact"),
                     ("hand_expired", "retire:expired-handoff")]:
        row = conn.execute(
            "SELECT retracted_at, tags FROM notes WHERE id=?", (nid,)
        ).fetchone()
        assert row[0] is not None
        assert tag in json.loads(row[1])
    # Typed-linked, recalled, recent, and durable notes untouched.
    for nid in ("art_typed", "art_recalled", "art_recent", "hand_fresh",
                "pref_old", "lesson_old"):
        assert conn.execute(
            "SELECT retracted_at FROM notes WHERE id=?", (nid,)
        ).fetchone()[0] is None
    for cat in DURABLE_CATEGORIES:
        assert conn.execute(
            "SELECT retracted_at FROM notes WHERE id=?", (f"durable_{cat}",)
        ).fetchone()[0] is None


def test_hygiene_module_has_no_hard_delete_of_notes():
    source = HYGIENE_PATH.read_text(encoding="utf-8")
    banned = "DELETE FROM " + "notes"
    assert banned not in source
    assert "retracted_at" in source


def test_durable_categories_exact():
    assert DURABLE_CATEGORIES == frozenset(
        {"preference", "lesson", "solution", "procedure", "decision", "entity", "skill"}
    )


# ---------------------------------------------------------------------------
# ingest_worker wiring
# ---------------------------------------------------------------------------

def _stub_ingest_classify(monkeypatch, primary_tag="kind:handoff"):
    captured = []
    monkeypatch.setattr(IW, "_async_categorization_enabled", lambda: False)
    monkeypatch.setattr(IW, "_create_note", lambda **kw: captured.append(kw))

    from types import SimpleNamespace

    cls = SimpleNamespace(
        primary_tag=primary_tag, secondary_tags=[], hub_id=None, confidence=0.95
    )
    monkeypatch.setattr(IW, "classify", lambda *a, **k: cls)
    monkeypatch.setattr(IW, "score_salience", lambda *a, **k: SimpleNamespace(strength=5.0))
    return captured


def test_process_artifact_junk_dropped_before_classify(monkeypatch):
    captured = _stub_ingest_classify(monkeypatch)
    monkeypatch.delenv("INGEST_JUNK_FILTER_ENABLED", raising=False)
    asyncio.run(IW.process_artifact({
        "type": "insight",
        "content": "<!DOCTYPE html>\n<html>scraped page</html>",
        "source_url": None,
        "metadata": "{}",
    }))
    assert captured == []


def test_process_artifact_junk_filter_disabled_by_env(monkeypatch):
    captured = _stub_ingest_classify(monkeypatch, primary_tag="kind:lesson")
    monkeypatch.setenv("INGEST_JUNK_FILTER_ENABLED", "0")
    asyncio.run(IW.process_artifact({
        "type": "insight",
        "content": "<!DOCTYPE html>\n<html>scraped page with enough text</html>",
        "source_url": None,
        "metadata": "{}",
    }))
    assert len(captured) == 1


def test_process_artifact_handoff_default_valid_until(monkeypatch):
    from contextlib import contextmanager

    conn = _mem_conn()
    conn.execute("CREATE TABLE IF NOT EXISTS chunks (note_id TEXT, title TEXT, body TEXT, tags TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding TEXT)")

    @contextmanager
    def _tx(*_a, **_kw):
        yield conn
        conn.commit()

    monkeypatch.setattr(IW.DB, "transaction", _tx)
    monkeypatch.setattr(IW.DB, "read_query", lambda *a, **k: [])
    monkeypatch.setattr(IW, "_near_dedup_enabled", lambda: False)
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _t: [0.0] * 4)
    monkeypatch.setattr("brain.utils.anchor.resolve_fallback_anchor", lambda *_a, **_k: None)
    before = (_now() + timedelta(days=14)).date().isoformat()
    nid = IW._create_note(
        title="Handoff status",
        body="Handoff: branch feat/x finished tests, blocker is CI review pending.",
        category="handoff",
        tags=["kind:handoff"],
        provenance="codex",
    )
    after = (_now() + timedelta(days=14)).date().isoformat()
    row = conn.execute("SELECT valid_until FROM notes WHERE id = ?", (nid,)).fetchone()
    assert row["valid_until"] in {before, after}

    # Explicit expired valid_until tag must NOT be overwritten by the 14-day default.
    nid_exp = IW._create_note(
        title="Expired handoff",
        body="Handoff: explicitly expired date should stay 2000-01-01.",
        category="handoff",
        tags=["kind:handoff", "valid_until:2000-01-01"],
        provenance="codex",
    )
    row_exp = conn.execute("SELECT valid_until FROM notes WHERE id = ?", (nid_exp,)).fetchone()
    assert row_exp["valid_until"] == "2000-01-01"


# ---------------------------------------------------------------------------
# link_worker
# ---------------------------------------------------------------------------

def test_link_constants():
    assert LW.EXCLUDED_AUTO_LINK_CATEGORIES == frozenset(
        {"cluster", "clusters", "artifact", "unsorted"}
    )
    assert LW.TYPED_RELATIONS == frozenset(
        {"solution_to", "superseded_by", "contradicts", "applies_to", "anchors"}
    )
    assert LW.RELATION_SYNAPTIC_WEIGHTS["solution_to"] == 2.5
    assert LW.RELATION_SYNAPTIC_WEIGHTS["applies_to"] == 2.0
    assert LW.RELATION_SYNAPTIC_WEIGHTS["related_to"] == 1.0
    assert LW.MAX_RELATED_LINKS_PER_NODE == 20
    assert LW.MAX_LINKS_PER_NODE >= LW.MAX_RELATED_LINKS_PER_NODE


def test_related_link_cap_counts_only_related_rows():
    rows = [("a", "b"), ("a", "c"), ("b", "c")]
    counts = LW._related_degree_map_from_rows(rows)
    assert counts == {"a": 2, "b": 2, "c": 2}
    assert LW._can_create_related_link(counts, "a", "d") is True
    saturated = {"a": 20, "b": 3}
    assert LW._can_create_related_link(saturated, "a", "b") is False
    assert LW._can_create_related_link(saturated, "b", "a") is False
    assert LW._can_create_related_link({"b": 19}, "b", "a") is True


# ---------------------------------------------------------------------------
# tier_worker
# ---------------------------------------------------------------------------

def test_tier_candidates_query_protects_typed_and_manual():
    q = TW._candidates_query()
    assert "relation IN ('related_to', 'related')" in q
    assert "COALESCE(provenance, '') NOT IN ('manual', 'solution_to_mining', 'solution_to_audit')" in q
    assert "EXISTS" in q
    assert "retracted_at IS NOT NULL" in q
    assert f"LIMIT {TW.MAX_DEMOTES_PER_RUN + 1}" in q


def test_tier_candidates_execution():
    conn = _mem_conn()
    for nid in ("live_a", "live_b", "dead_note"):
        _add_note(conn, nid, "lesson", days_old=1)
    conn.execute("UPDATE notes SET retracted_at=? WHERE id='dead_note'",
                 (_iso(_now()),))
    # Old weak untyped: candidate.
    _add_link(conn, "old_related", "live_a", "related_to", days_old=90)
    # Old weak typed: protected.
    _add_link(conn, "old_typed", "live_a", "solution_to", days_old=90)
    _add_link(conn, "old_typed2", "live_a", "applies_to", days_old=90)
    # Old weak related but manual / mining provenance: protected.
    _add_link(conn, "old_manual", "live_a", "related_to", days_old=90,
              provenance="manual")
    _add_link(conn, "old_mining", "live_a", "related_to", days_old=90,
              provenance="solution_to_mining")
    _add_link(conn, "old_audit", "live_a", "related_to", days_old=90,
              provenance="solution_to_audit")
    # Recent weak related, live endpoints: protected by age.
    _add_link(conn, "recent_live", "live_b", "related_to", days_old=1)
    # Recent related touching a retracted note: candidate despite age.
    _add_link(conn, "recent_dead", "dead_note", "related_to", days_old=1)
    # Recent typed touching retracted note: still protected.
    _add_link(conn, "recent_dead_typed", "dead_note", "contradicts", days_old=1)
    # Recent manual touching retracted note: still protected.
    _add_link(conn, "recent_dead_manual", "dead_note", "related_to",
              days_old=1, provenance="manual")

    rows = conn.execute(TW._candidates_query()).fetchall()
    sources = {r["source_id"] for r in rows}
    assert "old_related" in sources
    assert "recent_dead" in sources
    for protected in ("old_typed", "old_typed2", "old_manual", "old_mining",
                      "old_audit", "recent_live", "recent_dead_typed",
                      "recent_dead_manual"):
        assert protected not in sources, protected


def test_junk_filter_negative_controls_for_reminder_and_midbody_doctype():
    assert H.match_junk_rule(
        "Fix retry bug",
        "Fixed a bug where submit_reminder_decision failed on retries after timeout.",
        "solution",
    ) is None
    assert H.match_junk_rule(
        "HTML parser troubleshooting",
        "When parsing user templates, a line like\n<!DOCTYPE html>\ntriggered quirks mode.",
        "lesson",
    ) is None
    # Actual junk still matches:
    assert H.match_junk_rule(
        "[error] submit_reminder_decision failed. tool failed: invalid payload",
        "reminder decision error body with enough chars to avoid tiny stub",
    ) == "reminder_decision_error"
    assert H.match_junk_rule(
        "<!DOCTYPE html>",
        "<!DOCTYPE html><html><body>raw scrape page content</body></html>",
    ) == "raw_html_doctype_scrape"


def test_strict_rights_dedup_fails_closed_when_isolation_column_missing(monkeypatch):
    conn = _mem_conn()
    _add_note(conn, "staff_1", "lesson", days_old=1)
    monkeypatch.setattr("brain.utils.vec_knn.vec_knn", lambda _c, _e, k=5: [("staff_1", 0.05)])
    # strict_rights=True refuses consolidation when `rights`/`project_ids`/`reader_grants` columns are absent.
    res = H.find_write_time_duplicate(
        conn, [1.0], "lesson",
        rights_key={"sensitivity": "unknown", "rights": "internal", "project_ids": "[]"},
        strict_rights=True,
    )
    assert res is None


def test_malformed_nested_taxonomy_overlay_does_not_clobber_values(monkeypatch, tmp_path):
    overlay = tmp_path / "bad_overlay.yaml"
    overlay.write_text("axes:\n  kind:\n    values:\n      - bad-list\n", encoding="utf-8")
    monkeypatch.setenv("VAULT_TAXONOMY_OVERLAY", str(overlay))
    tax = C.load_taxonomy(force=True)
    assert isinstance(tax.axes["kind"]["values"], dict)
    assert "preference" in tax.axes["kind"]["values"]


def test_retire_cold_notes_exact_recall_id_no_substring_collision():
    conn = _mem_conn()
    _add_note(conn, "note-12", "artifact", days_old=90)
    _add_note(conn, "note-123", "artifact", days_old=90)
    conn.execute("INSERT INTO recall_ledger (matched_ids) VALUES (?)", (json.dumps(["note-123"]),))
    conn.commit()
    out = H.retire_cold_notes(conn, dry_run=True)
    retired_ids = set(out["artifact_ids"])
    assert "note-12" in retired_ids
    assert "note-123" not in retired_ids


def test_dedup_shared_opening_distinct_ending_not_collapsed(monkeypatch):
    conn = _mem_conn()
    prefix = "Shared troubleshooting header for neural vault deployment checklist. " * 6
    _add_note(conn, "existing_1", "lesson", days_old=1)
    conn.execute(
        "UPDATE notes SET body = ? WHERE id = ?",
        (prefix + "Ending A: configure Caddy TLS certificate renewal on port 443.", "existing_1"),
    )
    monkeypatch.setattr("brain.utils.vec_knn.vec_knn", lambda _c, _e, k=5: [("existing_1", 0.05)])
    # Distinct ending with much more detail must NOT be collapsed.
    distinct = H.find_write_time_duplicate(
        conn, [1.0], "lesson",
        body=prefix + "Ending B: completely different PostgreSQL index rebuild and WAL recovery steps " * 6,
    )
    assert distinct is None
    # Truly identical body still consolidates.
    same = H.find_write_time_duplicate(
        conn, [1.0], "lesson",
        body=prefix + "Ending A: configure Caddy TLS certificate renewal on port 443.",
    )
    assert same is not None and same["id"] == "existing_1"


def test_purge_retracted_index_rows_cleans_derived_indexes_only():
    conn = _mem_conn()
    conn.execute("CREATE VIRTUAL TABLE chunks USING fts5(note_id UNINDEXED, title, body, tags)")
    conn.execute("CREATE TABLE vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding TEXT)")
    _add_note(conn, "active_1", "lesson", days_old=10)
    _add_note(conn, "dead_1", "artifact", days_old=90)
    _add_note(conn, "dead_2", "artifact", days_old=90)
    conn.execute("UPDATE notes SET retracted_at = ? WHERE id = 'dead_1'", (_iso(_now()),))
    for nid in ("active_1", "dead_1", "dead_2"):
        conn.execute("INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)", (nid, nid, "body text", "[]"))
        conn.execute("INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)", (nid, "[0.1]"))
    conn.commit()

    # 1. Bulk purge removes dead_1 from chunks & vec_chunks_v2 while keeping notes row intact.
    res = H.purge_retracted_index_rows(conn)
    assert res == {"retracted_notes": 1, "chunks_deleted": 1, "vectors_deleted": 1}
    assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 3
    assert [r[0] for r in conn.execute("SELECT note_id FROM chunks ORDER BY note_id").fetchall()] == ["active_1", "dead_2"]
    assert [r[0] for r in conn.execute("SELECT note_id FROM vec_chunks_v2 ORDER BY note_id").fetchall()] == ["active_1", "dead_2"]

    # 2. retire_cold_notes(dry_run=False) automatically purges derived indexes for newly retired dead_2.
    out = H.retire_cold_notes(conn, dry_run=False)
    assert out["retired"] == 1
    assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 3
    assert [r[0] for r in conn.execute("SELECT note_id FROM chunks").fetchall()] == ["active_1"]
    assert [r[0] for r in conn.execute("SELECT note_id FROM vec_chunks_v2").fetchall()] == ["active_1"]


def test_migrate_creates_active_cat_and_links_relation_indexes(tmp_path, monkeypatch):
    from brain import migrate

    db_path = tmp_path / "mig.db"
    monkeypatch.setattr(migrate, "DB_PATH", db_path)
    migrate.init_schema()
    conn = sqlite3.connect(str(db_path))
    idx_names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
    conn.close()
    assert "idx_notes_active_cat_updated" in idx_names
    assert "idx_links_relation" in idx_names


def test_vec0_rebuild_fallback_on_sqlite_vec_delete_bug():
    """On real sqlite-vec 0.1.1 (Linux CI), vec0 DELETE raises OperationalError
    and _delete_vec_rows must rebuild vec_chunks_v2 atomically without dead rows.
    """
    import struct
    try:
        import sqlite_vec
        conn = _mem_conn()
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
    except Exception:
        pytest.skip("sqlite_vec native binary unavailable on this host")

    conn.execute("CREATE VIRTUAL TABLE vec_chunks_v2 USING vec0(note_id TEXT primary key, embedding FLOAT[4])")
    _add_note(conn, "alive_v", "lesson", days_old=1)
    _add_note(conn, "dead_v", "artifact", days_old=90)
    conn.execute("UPDATE notes SET retracted_at = ? WHERE id = 'dead_v'", (_iso(_now()),))
    vec = struct.pack("4f", 1.0, 0.0, 0.0, 0.0)
    conn.execute("INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)", ("alive_v", vec))
    conn.execute("INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)", ("dead_v", vec))
    conn.commit()

    res = H.purge_retracted_index_rows(conn)
    assert res["vectors_deleted"] == 1
    assert [r[0] for r in conn.execute("SELECT note_id FROM vec_chunks_v2").fetchall()] == ["alive_v"]
    knn = conn.execute("SELECT note_id FROM vec_chunks_v2 WHERE embedding MATCH ? AND k = 5", (vec,)).fetchall()
    assert [r[0] for r in knn] == ["alive_v"]
