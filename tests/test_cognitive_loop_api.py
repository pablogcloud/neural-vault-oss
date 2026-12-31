"""Tests for the cognitive loop APIs: taxonomy principle, scoped session start,
brief plan/review modes, lint snapshot, note graduation, and agent-config audit."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain import database
from brain.access import Identity
from brain.api import (
    admin_notes,
    agent_config,
    brief,
    lint,
    memory as memory_mod,
    personality as personality_mod,
    sessions as sessions_mod,
)
from brain.auth_company import AuthContext
from brain.utils.classification import category_for_primary_tag, load_taxonomy

NOW = datetime.now(timezone.utc)
TODAY = NOW.date().isoformat()
FUTURE = (NOW + timedelta(days=30)).date().isoformat()
PAST = (NOW - timedelta(days=30)).date().isoformat()


def _schema_sql() -> str:
    return (Path(__file__).resolve().parents[1] / "brain" / "schema.sql").read_text(
        encoding="utf-8"
    )


def _add_note(conn: sqlite3.Connection, note_id: str, **fields) -> None:
    stamp = NOW.isoformat()
    row = {
        "id": note_id,
        "title": note_id,
        "category": "general",
        "body": f"body for {note_id}",
        "tags": "[]",
        "strength": 4.0,
        "created_at": stamp,
        "updated_at": stamp,
        "provenance": "codex",
        "review_status": "approved",
    }
    row.update(fields)
    cols = ", ".join(row.keys())
    placeholders = ", ".join("?" for _ in row)
    conn.execute(
        f"INSERT INTO notes ({cols}) VALUES ({placeholders})",
        tuple(row.values()),
    )
    conn.commit()


def _add_link(
    conn: sqlite3.Connection,
    source_id: str,
    target_id: str,
    relation: str,
) -> None:
    conn.execute(
        "INSERT INTO links (source_id, target_id, relation, created_at, provenance) "
        "VALUES (?, ?, ?, ?, 'manual')",
        (source_id, target_id, relation, NOW.isoformat()),
    )
    conn.commit()


def _add_playbook(
    conn: sqlite3.Connection,
    slug: str,
    title: str,
    *,
    domain: str = "general",
    status: str = "approved",
    checks: list[str] | None = None,
    steps: list[str] | None = None,
    reasoning: str = "",
    updated_at: str | None = None,
) -> None:
    stamp = updated_at or NOW.isoformat()
    conn.execute(
        """INSERT INTO playbooks
           (slug, title, domain, trigger_keywords, trigger_globs, steps_json,
            checks_json, reasoning, watched_paths, status, author, created_at, updated_at)
           VALUES (?, ?, ?, '[]', '[]', ?, ?, ?, '[]', ?, 'codex', ?, ?)""",
        (
            slug,
            title,
            domain,
            json.dumps(steps or []),
            json.dumps(checks or []),
            reasoning,
            status,
            stamp,
            stamp,
        ),
    )
    conn.commit()


def _reader(**over) -> Identity:
    data = {
        "sub": "reader-1",
        "uid": "u1",
        "email": "reader@example.com",
        "owner": False,
        "confidential": False,
        "internal": True,
        "projects": ("proj-a",),
        "divisions": (),
        "review_projects": (),
        "review_divisions": (),
    }
    data.update(over)
    return Identity(**data)


def _company_fields(project: str) -> dict:
    return {
        "publication_state": "published",
        "sensitivity": "internal",
        "project_ids": json.dumps([project]),
    }


@pytest.fixture
def vault(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "brain.db"
    database._invalidate_connection()
    monkeypatch.setattr(database, "DB_PATH", db_path)
    for var in ("COMPANY_VAULT", "VAULT_API_TOKEN", "NEURAL_VAULT_API_TOKEN"):
        monkeypatch.delenv(var, raising=False)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(_schema_sql())

    # Stub session_start side helpers so tests stay deterministic and isolated.
    async def _fake_personality():
        return {"identity": [], "priorities": []}

    async def _fake_wm(personality=None):
        return {
            "active_paths": [],
            "hub_nodes": [],
            "recent_topics": [],
            "toolbox": {"recent_tools": [], "anti_patterns": []},
            "flagged_issues": [],
        }

    monkeypatch.setattr(personality_mod, "personality_summary", _fake_personality)
    monkeypatch.setattr(memory_mod, "build_working_memory", _fake_wm)
    monkeypatch.setattr(
        memory_mod,
        "take_context_index",
        lambda _m: {"paths": [], "flagged_issues": [], "tools": [], "hubs": []},
    )

    app = FastAPI()
    app.include_router(sessions_mod.router)
    app.include_router(brief.router)
    app.include_router(lint.router)
    app.include_router(admin_notes.router)
    app.include_router(admin_notes.graduate_router)
    app.include_router(agent_config.router)

    with TestClient(app) as client:
        yield client, conn

    conn.close()
    database._invalidate_connection()


# ---------------------------------------------------------------------------
# 1. Taxonomy
# ---------------------------------------------------------------------------

def test_taxonomy_includes_principle_kind():
    tax = load_taxonomy(force=True)
    assert "principle" in tax.axes["kind"]["values"]
    assert "kind:principle" in tax.all_tags
    assert category_for_primary_tag("kind:principle") == "principle"


# ---------------------------------------------------------------------------
# 2. POST /sessions/start scoped_index
# ---------------------------------------------------------------------------

def test_session_start_omits_scoped_index_without_scope(vault):
    client, _ = vault
    resp = client.post("/sessions/start", json={"source": "codex-host"})
    assert resp.status_code == 200
    assert "scoped_index" not in resp.json()

    resp_blank = client.post("/sessions/start", json={"source": "codex-host", "scope": "   "})
    assert resp_blank.status_code == 200
    assert "scoped_index" not in resp_blank.json()


def test_session_start_scoped_index_buckets_and_caps(vault):
    client, conn = vault
    _add_note(conn, "hub-alpha", title="Alpha Hub", category="entity", tags='["subject:alpha_app"]')

    for i in range(10):
        _add_note(
            conn,
            f"prin-{i}",
            title=f"alpha-app principle {i}",
            category="principle",
            body="keep changes minimal",
        )
        _add_note(
            conn,
            f"proc-{i}",
            title=f"alpha_app runbook {i}",
            category="procedure",
            body="step by step",
        )
        _add_note(
            conn,
            f"gotcha-{i}",
            title=f"alpha-app gotcha {i}",
            category="failed-path" if i % 2 == 0 else "problem",
            body="watch out",
        )
        _add_note(
            conn,
            f"skill-{i}",
            title=f"generic skill {i}",
            category="skill",
            body="skill instructions",
        )
        _add_link(conn, f"skill-{i}", "hub-alpha", "applies_to")

    _add_note(
        conn,
        "prin-global",
        title="global principle",
        category="principle",
        tags='["scope:global"]',
    )
    _add_note(
        conn,
        "prin-other",
        title="other-repo principle",
        category="principle",
        tags='["scope:other-repo"]',
    )
    _add_playbook(conn, "alpha-pb", "Alpha Deploy", domain="alpha-app", status="approved")
    _add_playbook(conn, "alpha-draft", "Alpha Draft", domain="alpha-app", status="draft")

    resp = client.post("/sessions/start", json={"source": "codex-host", "scope": "alpha-app"})
    assert resp.status_code == 200
    si = resp.json()["scoped_index"]
    assert si["scope"] == "alpha-app"
    for key in ("principles", "playbooks", "gotchas", "skills"):
        assert len(si[key]) == 8
    assert any(item.get("slug") == "alpha-pb" for item in si["playbooks"])
    assert all(item.get("slug") != "alpha-draft" for item in si["playbooks"])
    assert all(item["id"] != "prin-other" for item in si["principles"])


def test_session_start_scoped_index_negative_controls_and_global_principle(vault, monkeypatch):
    client, conn = vault
    _add_note(
        conn,
        "prin-ok",
        title="Scoped principle",
        category="principle",
        tags='["scope:service-x"]',
        **_company_fields("proj-a"),
    )
    _add_note(
        conn,
        "prin-global",
        title="Global principle",
        category="principle",
        tags='["scope:global"]',
        **_company_fields("proj-a"),
    )
    _add_note(
        conn,
        "prin-other",
        title="Other scope principle",
        category="principle",
        tags='["scope:service-y"]',
        **_company_fields("proj-a"),
    )
    _add_note(
        conn,
        "prin-retracted",
        title="service-x retracted",
        category="principle",
        retracted_at=NOW.isoformat(),
        **_company_fields("proj-a"),
    )
    _add_note(
        conn,
        "prin-pending",
        title="service-x pending",
        category="principle",
        review_status="pending",
        **_company_fields("proj-a"),
    )
    _add_note(
        conn,
        "prin-rejected",
        title="service-x rejected",
        category="principle",
        review_status="rejected",
        **_company_fields("proj-a"),
    )
    _add_note(
        conn,
        "prin-expired",
        title="service-x expired",
        category="principle",
        valid_until=PAST,
        **_company_fields("proj-a"),
    )
    _add_note(
        conn,
        "prin-hidden",
        title="service-x hidden",
        category="principle",
        **_company_fields("proj-b"),
    )
    _add_note(
        conn,
        "gotcha-tag",
        title="service-x tagged gotcha",
        category="lesson",
        tags='["polarity:failed-path"]',
        **_company_fields("proj-a"),
    )
    _add_note(
        conn,
        "skill-ok",
        title="service-x skill",
        category="skill",
        watched_paths='["services/service_x/app.py"]',
        **_company_fields("proj-a"),
    )
    _add_playbook(conn, "sx-pb", "service-x playbook", domain="service-x", status="approved")

    import brain.access as access_mod

    # Non-admin company reader sees only proj-a active notes and no playbooks table rows.
    monkeypatch.setattr(access_mod, "current_employee_identity", lambda: _reader())
    resp = client.post("/sessions/start", json={"source": "codex-host", "scope": "service-x"})
    assert resp.status_code == 200
    si = resp.json()["scoped_index"]
    assert [p["id"] for p in si["principles"]] == ["prin-ok", "prin-global"]
    assert si["playbooks"] == []
    assert [g["id"] for g in si["gotchas"]] == ["gotcha-tag"]
    assert [s["id"] for s in si["skills"]] == ["skill-ok"]

    # Denied reader gets all empty buckets.
    monkeypatch.setattr(access_mod, "current_employee_identity", Identity.deny)
    resp_denied = client.post("/sessions/start", json={"source": "codex-host", "scope": "service-x"})
    assert resp_denied.status_code == 200
    si_denied = resp_denied.json()["scoped_index"]
    assert si_denied == {
        "scope": "service-x",
        "principles": [],
        "playbooks": [],
        "gotchas": [],
        "skills": [],
    }


def test_session_start_scoped_index_respects_char_cap(vault):
    client, conn = vault
    for i in range(8):
        _add_note(
            conn,
            f"big-prin-{i}",
            title=f"capscope " + ("A" * 3000) + f"-{i}",
            category="principle",
        )
    resp = client.post("/sessions/start", json={"source": "codex-host", "scope": "capscope"})
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("_truncated") is True
    assert sessions_mod._serialized_len(data) <= sessions_mod._SESSION_START_CHAR_CAP


def test_session_start_rejects_lone_surrogate_scope(vault):
    resp = vault[0].post(
        "/sessions/start",
        content=json.dumps({"source": "codex-host", "scope": "bad\ud800scope"}),
        headers={"content-type": "application/json"},
    )
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# 3. GET / POST /brief with mode & principles
# ---------------------------------------------------------------------------

def test_brief_default_backward_compat_when_no_principles(vault):
    client, conn = vault
    _add_note(conn, "pref-1", category="preference", body="demo-scope rule")
    data = client.post("/brief", json={"scope": "demo-scope", "limit": 5}).json()
    assert set(data) == {
        "scope",
        "preferences_and_rules",
        "procedures_and_playbooks",
        "active_handoffs",
        "solved_problems",
        "applicable_skills",
    }


def test_brief_plan_and_review_modes(vault, monkeypatch):
    client, conn = vault
    for i in range(18):
        _add_note(
            conn,
            f"bp-{i:02d}",
            title=f"Plan principle {i}",
            category="principle",
            body=f"planner-app principle {i}" if i < 2 else f"global principle {i}",
        )
    _add_note(
        conn,
        "bp-retracted",
        title="planner-app retracted principle",
        category="principle",
        retracted_at=NOW.isoformat(),
    )
    _add_note(
        conn,
        "bp-pending",
        title="planner-app pending principle",
        category="principle",
        review_status="pending",
    )
    _add_note(
        conn,
        "bp-expired",
        title="planner-app expired principle",
        category="principle",
        valid_until=PAST,
    )
    _add_note(
        conn,
        "pref-global",
        title="Global standing preference",
        category="preference",
        body="general default",
    )
    _add_note(
        conn,
        "fp-1",
        title="planner-app deadlock gotcha",
        category="failed-path",
        body="avoid nested write transactions",
        updated_at=NOW.isoformat(),
    )
    _add_note(
        conn,
        "prob-open",
        title="planner-app open timeout",
        category="problem",
        body="unresolved timeout on slow disk",
    )
    _add_note(
        conn,
        "prob-solved",
        title="planner-app solved bug",
        category="problem",
        body="fixed bug",
    )
    _add_note(conn, "sol-1", title="Fix", category="solution", body="clear stale lock")
    _add_link(conn, "sol-1", "prob-solved", "solution_to")

    _add_playbook(
        conn,
        "pb-no-checks",
        "planner-app older no checks",
        domain="planner-app",
        status="approved",
        checks=[],
        updated_at=(NOW + timedelta(seconds=10)).isoformat(),
    )
    _add_playbook(
        conn,
        "pb-with-checks",
        "planner-app verified playbook",
        domain="planner-app",
        status="approved",
        checks=["run unit tests", "check health endpoint"],
        updated_at=NOW.isoformat(),
    )
    _add_playbook(
        conn,
        "pb-draft",
        "planner-app draft playbook",
        domain="planner-app",
        status="draft",
        checks=["never leak"],
    )

    for method in ("get", "post"):
        for mode in ("plan", "review"):
            if method == "get":
                resp = client.get(
                    "/brief",
                    params={"scope": "planner-app", "limit": 5, "mode": mode},
                )
            else:
                resp = client.post(
                    "/brief",
                    json={"scope": "planner-app", "limit": 5, "mode": mode},
                )
            assert resp.status_code == 200
            data = resp.json()
            assert data["mode"] == mode
            assert len(data["principles"]) == 16
            prin_ids = [p["note_id"] for p in data["principles"]]
            assert prin_ids[:2] == ["bp-00", "bp-01"] or set(prin_ids[:2]) == {"bp-00", "bp-01"}
            for bad in ("bp-retracted", "bp-pending", "bp-expired"):
                assert bad not in prin_ids

            pbs = data["procedures_and_playbooks"]
            assert pbs[0]["slug"] == "pb-with-checks"
            assert pbs[0]["checks"] == ["run unit tests", "check health endpoint"]
            assert all(pb.get("slug") != "pb-draft" for pb in pbs)

            pref_ids = [p["note_id"] for p in data["preferences_and_rules"]]
            assert pref_ids[0] == "fp-1"

            solved_ids = [s["note_id"] for s in data["solved_problems"]]
            assert solved_ids[0] == "prob-solved"
            open_items = [s for s in data["solved_problems"] if s.get("gotcha") is True]
            assert {s["note_id"] for s in open_items} == {"fp-1", "prob-open"}
            assert all(s["solutions"] == [] for s in open_items)

    # Default mode caps principles at limit (5).
    default_data = client.post(
        "/brief", json={"scope": "planner-app", "limit": 5}
    ).json()
    assert len(default_data["principles"]) == 5
    assert "mode" not in default_data

    # Denied reader gets empty sections even in plan mode.
    monkeypatch.setattr(brief, "current_employee_identity", Identity.deny)
    denied = client.post(
        "/brief", json={"scope": "planner-app", "limit": 5, "mode": "plan"}
    ).json()
    assert denied["mode"] == "plan"
    assert denied["principles"] == []
    assert denied["preferences_and_rules"] == []
    assert denied["procedures_and_playbooks"] == []
    assert denied["solved_problems"] == []


def test_brief_filters_invisible_principles(vault, monkeypatch):
    client, conn = vault
    monkeypatch.setattr(brief, "current_employee_identity", lambda: _reader())
    _add_note(
        conn,
        "p-vis",
        category="principle",
        body="vis-scope visible principle",
        **_company_fields("proj-a"),
    )
    _add_note(
        conn,
        "p-hid",
        category="principle",
        body="vis-scope hidden principle",
        **_company_fields("proj-b"),
    )
    data = client.post("/brief", json={"scope": "vis-scope", "mode": "plan"}).json()
    assert [p["note_id"] for p in data["principles"]] == ["p-vis"]


# ---------------------------------------------------------------------------
# 4. GET /lint/snapshot
# ---------------------------------------------------------------------------

def test_lint_snapshot_format_filters_and_truncation(vault, monkeypatch):
    client, conn = vault
    t1 = "2026-12-01T10:00:00+00:00"
    t2 = "2026-12-02T10:00:00+00:00"
    _add_note(
        conn,
        "n-older",
        title="Older Note",
        category="lesson",
        body="B" * 250,
        updated_at=t1,
        watched_paths='["src/alpha_mod.py","tests/test_alpha.py"]',
    )
    _add_note(
        conn,
        "n-newer",
        title="Newer Note",
        category="principle",
        body="alpha-mod concise body",
        updated_at=t2,
        watched_paths='["docs/alpha.md"]',
    )
    _add_note(conn, "n-other-cat", title="alpha-mod artifact", category="artifact", updated_at=t2)
    _add_note(conn, "n-retracted", title="alpha-mod retracted", category="lesson", retracted_at=t2)
    _add_note(conn, "n-pending", title="alpha-mod pending", category="lesson", review_status="pending")
    _add_note(conn, "n-rejected", title="alpha-mod rejected", category="lesson", review_status="rejected")
    _add_note(conn, "n-expired", title="alpha-mod expired", category="lesson", valid_until=PAST)

    resp = client.get(
        "/lint/snapshot",
        params={
            "scope": "alpha-mod",
            "categories": "principle, lesson , ",
            "max_notes": 10,
            "max_body_chars": 150,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["scope"] == "alpha-mod"
    assert data["count"] == 2
    assert data["truncated"] is False
    expected = (
        f"=== n-newer | principle | {t2} | docs/alpha.md ===\n"
        f"# Newer Note\nalpha-mod concise body\n\n"
        f"=== n-older | lesson | {t1} | src/alpha_mod.py,tests/test_alpha.py ===\n"
        f"# Older Note\n{'B' * 150}\n\n"
    )
    assert data["snapshot"] == expected

    # Truncation flag when matched > max_notes.
    resp_trunc = client.get(
        "/lint/snapshot",
        params={"scope": "alpha-mod", "categories": "principle,lesson", "max_notes": 1},
    )
    assert resp_trunc.status_code == 200
    assert resp_trunc.json()["count"] == 1
    assert resp_trunc.json()["truncated"] is True

    # Out-of-range query bounds -> 422.
    assert client.get("/lint/snapshot", params={"max_notes": 0}).status_code == 422
    assert client.get("/lint/snapshot", params={"max_notes": 501}).status_code == 422
    assert client.get("/lint/snapshot", params={"max_body_chars": 99}).status_code == 422
    assert client.get("/lint/snapshot", params={"max_body_chars": 8001}).status_code == 422

    # Denied reader -> empty snapshot.
    monkeypatch.setattr(lint, "current_employee_identity", Identity.deny)
    denied = client.get("/lint/snapshot", params={"scope": "alpha-mod"}).json()
    assert denied == {"scope": "alpha-mod", "count": 0, "truncated": False, "snapshot": ""}


def test_lint_snapshot_filters_invisible_notes(vault, monkeypatch):
    client, conn = vault
    monkeypatch.setattr(lint, "current_employee_identity", lambda: _reader())
    _add_note(conn, "snap-vis", title="scoped visible", category="lesson", **_company_fields("proj-a"))
    _add_note(conn, "snap-hid", title="scoped hidden", category="lesson", **_company_fields("proj-b"))
    data = client.get("/lint/snapshot", params={"scope": "scoped"}).json()
    assert data["count"] == 1
    assert "=== snap-vis |" in data["snapshot"]
    assert "snap-hid" not in data["snapshot"]


# ---------------------------------------------------------------------------
# 5. POST /admin/notes/{note_id}/graduate
# ---------------------------------------------------------------------------

def test_graduate_note_schema_sql_idempotent_and_hides_from_reads(vault):
    client, conn = vault
    _add_note(
        conn,
        "rule-1",
        title="gradscope always verify",
        category="principle",
        body="gradscope verify behavior",
        tags='["scope:gradscope"]',
    )
    resp1 = client.post(
        "/admin/notes/rule-1/graduate",
        json={"enforced_by": "tests/test_guard.py", "reviewed_by": "maintainer"},
    )
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert body1["id"] == "rule-1"
    assert body1["status"] == "graduated"
    assert body1["enforced_by"] == "tests/test_guard.py"
    assert body1["retracted_at"]

    # Hidden from /brief and /lint/snapshot after graduation.
    assert client.post("/brief", json={"scope": "gradscope", "mode": "plan"}).json()["principles"] == []
    assert client.get("/lint/snapshot", params={"scope": "gradscope"}).json()["count"] == 0

    # Idempotent repeat preserves retracted_at and does not duplicate tags.
    resp2 = client.post(
        "/admin/notes/rule-1/graduate",
        json={"enforced_by": "tests/test_guard.py"},
    )
    assert resp2.status_code == 200
    assert resp2.json()["retracted_at"] == body1["retracted_at"]

    row = conn.execute("SELECT tags, retract_reason, reviewed_by FROM notes WHERE id = 'rule-1'").fetchone()
    tags = json.loads(row["tags"])
    assert tags.count("lifecycle:graduated") == 1
    assert tags.count("enforced_by:tests/test_guard.py") == 1
    assert row["retract_reason"] == "graduated:tests/test_guard.py"
    assert row["reviewed_by"] == "maintainer"


def test_graduate_note_replay_and_pre_retracted_preserve_history(vault):
    client, conn = vault
    original_retracted = "2026-01-15T08:30:00+00:00"
    original_updated = "2026-01-15T08:00:00+00:00"
    _add_note(
        conn,
        "pre-retracted-1",
        title="Previously retracted rule",
        category="principle",
        body="old body",
        tags='["scope:guard"]',
        retracted_at=original_retracted,
        retract_reason="manual-security-retraction",
        updated_at=original_updated,
    )

    resp = client.post(
        "/admin/notes/pre-retracted-1/graduate",
        json={
            "enforced_by": "tests/test_security.py",
            "reason": "attempt-to-overwrite-reason",
            "reviewed_by": "reviewer-a",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["retracted_at"] == original_retracted

    row_after_first = conn.execute(
        "SELECT retracted_at, retract_reason, tags, updated_at, reviewed_at, reviewed_by "
        "FROM notes WHERE id = 'pre-retracted-1'"
    ).fetchone()
    assert row_after_first["retracted_at"] == original_retracted
    assert row_after_first["retract_reason"] == "manual-security-retraction"
    assert "lifecycle:graduated" in json.loads(row_after_first["tags"])
    assert "enforced_by:tests/test_security.py" in json.loads(row_after_first["tags"])
    assert row_after_first["reviewed_by"] == "reviewer-a"

    # Identical replay must not mutate updated_at, reviewed_at, retracted_at, or retract_reason.
    replay = client.post(
        "/admin/notes/pre-retracted-1/graduate",
        json={
            "enforced_by": "tests/test_security.py",
            "reason": "another-reason",
            "reviewed_by": "reviewer-b",
        },
    )
    assert replay.status_code == 200
    assert replay.json()["retracted_at"] == original_retracted

    row_after_replay = conn.execute(
        "SELECT retracted_at, retract_reason, tags, updated_at, reviewed_at, reviewed_by "
        "FROM notes WHERE id = 'pre-retracted-1'"
    ).fetchone()
    assert row_after_replay["retracted_at"] == original_retracted
    assert row_after_replay["retract_reason"] == "manual-security-retraction"
    assert row_after_replay["updated_at"] == row_after_first["updated_at"]
    assert row_after_replay["reviewed_at"] == row_after_first["reviewed_at"]
    assert row_after_replay["reviewed_by"] == "reviewer-a"


def test_graduate_note_replay_preserves_timestamps_on_fresh_note(vault):
    client, conn = vault
    _add_note(conn, "fresh-grad-1", title="Fresh rule", category="principle")
    first = client.post(
        "/admin/notes/fresh-grad-1/graduate",
        json={"enforced_by": "hooks/check.js", "reason": "initial-reason", "reviewed_by": "alice"},
    )
    assert first.status_code == 200
    snap1 = conn.execute(
        "SELECT retracted_at, retract_reason, updated_at, reviewed_at, reviewed_by "
        "FROM notes WHERE id = 'fresh-grad-1'"
    ).fetchone()

    second = client.post(
        "/admin/notes/fresh-grad-1/graduate",
        json={"enforced_by": "hooks/check.js", "reason": "overwrite-attempt", "reviewed_by": "bob"},
    )
    assert second.status_code == 200
    assert second.json()["retracted_at"] == snap1["retracted_at"]
    snap2 = conn.execute(
        "SELECT retracted_at, retract_reason, updated_at, reviewed_at, reviewed_by "
        "FROM notes WHERE id = 'fresh-grad-1'"
    ).fetchone()
    assert dict(snap2) == dict(snap1)


def test_graduate_note_sets_review_status_when_schema_allows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "grad_open.db"
    database._invalidate_connection()
    monkeypatch.setattr(database, "DB_PATH", db_path)
    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    monkeypatch.delenv("VAULT_API_TOKEN", raising=False)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE notes (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            category TEXT NOT NULL,
            body TEXT NOT NULL,
            tags TEXT DEFAULT '[]',
            retracted_at TEXT,
            retract_reason TEXT,
            review_status TEXT DEFAULT 'approved',
            reviewed_at TEXT,
            reviewed_by TEXT,
            updated_at TEXT
        )"""
    )
    conn.execute(
        "INSERT INTO notes (id, title, category, body, tags, updated_at) "
        "VALUES ('n1', 'Rule', 'principle', 'body', '[]', ?)",
        (NOW.isoformat(),),
    )
    conn.commit()
    app = FastAPI()
    app.include_router(admin_notes.router)
    app.include_router(admin_notes.graduate_router)
    with TestClient(app) as client:
        resp = client.post(
            "/admin/notes/n1/graduate",
            json={"enforced_by": "ci/check.yml", "reason": "automated"},
        )
    assert resp.status_code == 200
    row = conn.execute("SELECT review_status, retract_reason, tags FROM notes WHERE id = 'n1'").fetchone()
    assert row["review_status"] == "graduated"
    assert row["retract_reason"] == "automated"
    assert "lifecycle:graduated" in json.loads(row["tags"])
    conn.close()
    database._invalidate_connection()


def test_graduate_note_mounted_on_main_app_personal_and_no_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import importlib
    import brain.main as main_mod
    import brain.migrate as migrate_mod

    db_path = tmp_path / "main_grad.db"
    database._invalidate_connection()
    monkeypatch.setattr(database, "DB_PATH", db_path)
    monkeypatch.setattr(migrate_mod, "DB_PATH", db_path)
    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    monkeypatch.delenv("VAULT_API_TOKEN", raising=False)
    monkeypatch.delenv("NEURAL_VAULT_API_TOKEN", raising=False)
    monkeypatch.setenv("BRAIN_INPROCESS_WORKERS", "0")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(_schema_sql())
    _add_note(conn, "main-rule-1", title="Main app rule", category="principle")

    # Personal mode: graduate works, company-only admin routes stay unmounted (404).
    with TestClient(main_mod.app) as client:
        resp = client.post(
            "/admin/notes/main-rule-1/graduate",
            json={"enforced_by": "ci/check.yml"},
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "graduated"
        assert (
            client.post(
                "/admin/notes/retract",
                json={"note_ids": ["main-rule-1"], "reason": "test"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/admin/notes/archive",
                json={"note_ids": ["main-rule-1"], "reason": "test", "decision_sha256": "0" * 64},
            ).status_code
            == 404
        )

    # Company mode: no duplicate (method, path) routes for /admin/notes/*.
    monkeypatch.setenv("COMPANY_VAULT", "1")
    monkeypatch.setenv("VAULT_API_TOKEN", "admin-tok")
    try:
        reloaded = importlib.reload(main_mod)
        grad_routes = [
            (method, route.path)
            for route in reloaded.app.routes
            if getattr(route, "path", "").startswith("/admin/notes")
            for method in getattr(route, "methods", set())
        ]
        assert ("POST", "/admin/notes/{note_id}/graduate") in grad_routes
        assert ("POST", "/admin/notes/retract") in grad_routes
        assert len(grad_routes) == len(set(grad_routes))
    finally:
        monkeypatch.delenv("COMPANY_VAULT", raising=False)
        importlib.reload(main_mod)
        conn.close()
        database._invalidate_connection()


def test_graduate_note_auth_and_error_controls(vault, monkeypatch: pytest.MonkeyPatch):
    client, conn = vault
    _add_note(conn, "auth-note", title="Rule", category="principle")

    # 400 on empty enforced_by.
    assert (
        client.post("/admin/notes/auth-note/graduate", json={"enforced_by": "   "}).status_code
        == 400
    )
    # 404 on unknown note.
    assert (
        client.post("/admin/notes/missing/graduate", json={"enforced_by": "lint"}).status_code
        == 404
    )

    # Personal mode bearer token check.
    monkeypatch.setenv("VAULT_API_TOKEN", "secret-token")
    assert (
        client.post("/admin/notes/auth-note/graduate", json={"enforced_by": "lint"}).status_code
        == 401
    )
    assert (
        client.post(
            "/admin/notes/auth-note/graduate",
            json={"enforced_by": "lint"},
            headers={"Authorization": "Bearer wrong"},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/admin/notes/auth-note/graduate",
            json={"enforced_by": "lint"},
            headers={"Authorization": "Bearer secret-token"},
        ).status_code
        == 200
    )

    # Company mode non-admin gets 403.
    monkeypatch.setenv("COMPANY_VAULT", "1")
    company_app = FastAPI()

    @company_app.middleware("http")
    async def _attach_profile(request, call_next):
        request.state.auth = AuthContext(role="profile", profile=SimpleNamespace(slug="staff-a"))
        return await call_next(request)

    company_app.include_router(admin_notes.router)
    company_app.include_router(admin_notes.graduate_router)
    with TestClient(company_app) as c_client:
        assert (
            c_client.post("/admin/notes/auth-note/graduate", json={"enforced_by": "lint"}).status_code
            == 403
        )


# ---------------------------------------------------------------------------
# 6. GET /agent-config/audit
# ---------------------------------------------------------------------------

def test_agent_config_audit_detects_bloat_and_tensions(vault):
    client, conn = vault
    long_desc = "D" * 380
    _add_note(
        conn,
        "skill_bloat",
        title="Bloated Skill",
        category="skill",
        tags='["skill:bloated"]',
        body=f"# Bloated\nTrigger/Description: {long_desc}\n",
        watched_paths='["skills/bloated/SKILL.md"]',
    )
    _add_note(
        conn,
        "skill_ok",
        title="Concise Skill",
        category="skill",
        tags='["skill:concise"]',
        body="# Concise\nDescription: Short trigger line.\n",
    )
    _add_note(
        conn,
        "rule_pos",
        title="Deployment Cache Rule",
        category="principle",
        body="Always enable deployment cache invalidation hooks during release pipelines.",
    )
    _add_note(
        conn,
        "rule_neg",
        title="Deployment Cache Warning",
        category="lesson",
        body="Never enable deployment cache invalidation hooks during release pipelines.",
    )
    _add_note(
        conn,
        "exp_a",
        title="Alpha A",
        category="preference",
        body="First explicit preference.",
    )
    _add_note(
        conn,
        "exp_b",
        title="Alpha B",
        category="preference",
        body="Second explicit preference.",
    )
    _add_link(conn, "exp_a", "exp_b", "contradicts")

    # Negative controls: retracted/pending/expired notes must not be audited.
    _add_note(
        conn,
        "skill_retracted",
        category="skill",
        body=f"Description: {'R' * 400}",
        retracted_at=NOW.isoformat(),
    )
    _add_note(
        conn,
        "skill_pending",
        category="skill",
        body=f"Description: {'P' * 400}",
        review_status="pending",
    )
    _add_note(
        conn,
        "skill_expired",
        category="skill",
        body=f"Description: {'E' * 400}",
        valid_until=PAST,
    )

    resp = client.get("/agent-config/audit", params={"max_description_chars": 220, "limit": 50})
    assert resp.status_code == 200
    data = resp.json()
    assert data["summary"]["skills_audited"] == 2
    assert data["summary"]["bloated_count"] == 1
    assert data["summary"]["tension_count"] == 2

    bloated = data["bloated_descriptions"]
    assert len(bloated) == 1
    assert bloated[0]["note_id"] == "skill_bloat"
    assert bloated[0]["slug"] == "bloated"
    assert bloated[0]["description_chars"] == 380  # NOT clipped to 300!
    assert len(bloated[0]["excerpt"]) == 200

    tensions = data["potential_tensions"]
    reasons = {(t["note_a"], t["note_b"]): t["reason"] for t in tensions}
    assert reasons[("exp_a", "exp_b")] == "explicit_contradicts_link"
    assert reasons[("rule_neg", "rule_pos")] == "opposing_directives"


def test_agent_config_audit_clean_and_visibility_controls(vault, monkeypatch):
    client, conn = vault
    _add_note(
        conn,
        "skill_clean_1",
        category="skill",
        body="Description: Brief formatting helper.",
        **_company_fields("proj-a"),
    )
    _add_note(
        conn,
        "skill_clean_2",
        category="skill",
        body="Description: Brief migration checker.",
        **_company_fields("proj-a"),
    )
    _add_note(
        conn,
        "skill_hidden_bloat",
        category="skill",
        body=f"Description: {'H' * 400}",
        **_company_fields("proj-b"),
    )
    monkeypatch.setattr(agent_config, "current_employee_identity", lambda: _reader())
    data = client.get("/agent-config/audit").json()
    assert data["summary"] == {"skills_audited": 2, "bloated_count": 0, "tension_count": 0}
    assert data["bloated_descriptions"] == []
    assert data["potential_tensions"] == []

    monkeypatch.setattr(agent_config, "current_employee_identity", Identity.deny)
    denied = client.get("/agent-config/audit").json()
    assert denied["summary"] == {"skills_audited": 0, "bloated_count": 0, "tension_count": 0}
    assert denied["bloated_descriptions"] == []
    assert denied["potential_tensions"] == []
