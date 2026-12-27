"""Agent-config sync: snapshot build, idempotent apply, REST, MCP, CLI."""
from __future__ import annotations

import asyncio
import importlib.machinery
import importlib.util
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from brain import database
from brain.access import Identity
from brain.api import agent_config
from brain.utils.agent_config_sync import apply_snapshot, build_snapshot

NOW = datetime.now(timezone.utc).isoformat()
REPO = Path(__file__).resolve().parents[1]


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_config(root: Path) -> Path:
    _write(root / "MAIN.md", "# Boot Main\nalways run tests first\n")
    _write(
        root / "templates" / "RULES.template.md",
        "# Hard Rules\nnever deploy on friday evening without checks\n"
        "api_key = sk-supersecretvalue123\n",
    )
    _write(root / "manual" / "deploy.md", "# Deploy Manual\ndocker deploy rollback procedure\n")
    _write(root / "references" / "ops.md", "# Ops Reference\nhealthcheck curl endpoint\n")
    _write(root / "layers.json", '{"layers": [{"token": "Bearer abcdefghijklmnop"}]}\n')
    _write(
        root / "skills" / "docker-deploy" / "SKILL.md",
        "---\n"
        "name: docker-deploy\n"
        "description: Docker deploy and rollback for failed rollouts\n"
        "pack: ops\n"
        "triggers: [docker, deploy, rollback]\n"
        "---\n"
        "# Docker Deploy\n\n"
        "## docker deploy rollback\n"
        "steps verify container health after failed rollout\n"
        "Authorization: Bearer abcdefghijklmnop\n",
    )
    _write(
        root / "skills" / "broken-skill" / "SKILL.md",
        "---\nname: [unclosed yaml\n---\n# Broken\nfallback body text here\n",
    )
    return root


@pytest.fixture
def config_dir(tmp_path):
    return make_config(tmp_path / "agent-config")


@pytest.fixture
def vault(tmp_path, monkeypatch):
    path = tmp_path / "brain.db"
    database._invalidate_connection()
    monkeypatch.setattr(database, "DB_PATH", path)
    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript((REPO / "brain" / "schema.sql").read_text("utf-8"))
    conn.commit()
    app = FastAPI()
    app.include_router(agent_config.router)
    with TestClient(app) as client:
        yield client, conn
    conn.close()
    database._invalidate_connection()


def add_note(conn, nid, *, category, title, body):
    conn.execute(
        """INSERT INTO notes (id, title, category, body, tags, strength,
           created_at, updated_at) VALUES (?, ?, ?, ?, '[]', 4.0, ?, ?)""",
        (nid, title, category, body, NOW, NOW),
    )
    conn.execute(
        "INSERT INTO chunks(note_id,title,body) VALUES (?,?,?)", (nid, title, body)
    )
    conn.commit()


def seed_problem(conn):
    add_note(
        conn, "prob_docker", category="problem",
        title="docker deploy rollback",
        body="docker deploy rollback steps verify container health after failed rollout",
    )


# ---------------------------------------------------------------------------
# build_snapshot
# ---------------------------------------------------------------------------

def test_build_snapshot_collects_documents_and_skills(config_dir):
    snap = build_snapshot(config_dir, machine="test-machine")
    assert snap["schema_version"] == "agent-config-sync.v1"
    assert snap["machine"] == "test-machine"
    assert snap["commit_sha"] is None  # not a git repo: fails soft

    docs = {d["id"]: d for d in snap["documents"]}
    assert docs["agent_config_main"]["category"] == "procedure"
    assert docs["agent_config_main"]["role"] == "boot"
    assert docs["agent_config_main"]["strength"] == 9.0
    assert docs["agent_config_rules"]["category"] == "preference"
    assert docs["agent_config_rules"]["strength"] == 9.5
    assert docs["agent_config_manual_deploy"]["role"] == "manual"
    assert docs["agent_config_ref_ops"]["role"] == "reference"
    assert docs["agent_config_routing_state"]["role"] == "routing"
    assert len(docs["agent_config_routing_state"]["body"]) <= 6000

    skills = {s["id"]: s for s in snap["skills"]}
    assert "skill_docker_deploy" in skills
    docker = skills["skill_docker_deploy"]
    assert docker["slug"] == "docker_deploy"
    assert docker["name"] == "docker-deploy"
    assert docker["pack"] == "ops"
    assert docker["rel_path"] == "skills/docker-deploy/SKILL.md"
    assert "Trigger/Description:" in docker["body"]
    assert "Skill Path: skills/docker-deploy/SKILL.md" in docker["body"]
    assert len(docker["body"]) <= 4000
    assert len(docker["sha256"]) == 64
    # Malformed frontmatter must not fail the build.
    assert "skill_broken_skill" in skills


def test_build_snapshot_redacts_secrets(config_dir):
    snap = build_snapshot(config_dir)
    blob = json.dumps(snap, ensure_ascii=False)
    assert "sk-supersecretvalue123" not in blob
    assert "abcdefghijklmnop" not in blob
    assert "[REDACTED]" in blob


# ---------------------------------------------------------------------------
# apply_snapshot
# ---------------------------------------------------------------------------

def test_apply_creates_notes_and_links_skills(vault, config_dir):
    _client, conn = vault
    seed_problem(conn)
    snap = build_snapshot(config_dir)
    summary = apply_snapshot(snap)
    assert summary["documents_created"] == len(snap["documents"])
    assert summary["skills_created"] == len(snap["skills"])
    assert summary["skill_links_created"] >= 1

    row = conn.execute(
        "SELECT category, provenance, source_url, watched_paths, tags FROM notes WHERE id = 'skill_docker_deploy'"
    ).fetchone()
    assert row["category"] == "skill"
    assert row["provenance"] == "agent-config-sync"
    assert row["source_url"] == "agent-config:skills/docker-deploy/SKILL.md"
    assert json.loads(row["watched_paths"]) == ["skills/docker-deploy/SKILL.md"]
    tags = json.loads(row["tags"])
    assert "kind:skill" in tags and "agent-config" in tags
    assert "skill:docker_deploy" in tags
    assert any(t.startswith("sha256:") for t in tags)

    link = conn.execute(
        """SELECT relation, provenance FROM links
           WHERE source_id = 'skill_docker_deploy' AND target_id = 'prob_docker'"""
    ).fetchone()
    assert link is not None
    assert link["relation"] == "applies_to"
    assert link["provenance"] == "embedding"

    manifest = conn.execute(
        "SELECT category, tags FROM notes WHERE id = 'agent_config_state'"
    ).fetchone()
    assert manifest["category"] == "reference"
    assert "agent-config:manifest" in json.loads(manifest["tags"])


def test_apply_is_idempotent_and_detects_updates(vault, config_dir):
    _client, conn = vault
    seed_problem(conn)
    snap = build_snapshot(config_dir)
    apply_snapshot(snap)
    again = apply_snapshot(snap)
    assert again["documents_created"] == 0
    assert again["documents_updated"] == 0
    assert again["documents_unchanged"] == len(snap["documents"])
    assert again["skills_created"] == 0
    assert again["skills_updated"] == 0
    assert again["skills_unchanged"] == len(snap["skills"])
    assert again["skill_links_created"] == 0

    changed = json.loads(json.dumps(snap))
    for doc in changed["documents"]:
        if doc["id"] == "agent_config_main":
            doc["body"] = "# Boot Main\nchanged behaviour body\n"
    updated = apply_snapshot(changed)
    assert updated["documents_updated"] == 1
    assert updated["documents_unchanged"] == len(snap["documents"]) - 1


def test_apply_tombstones_removed_skills_and_purges_indexes(vault, config_dir):
    _client, conn = vault
    seed_problem(conn)
    snap = build_snapshot(config_dir)
    apply_snapshot(snap)
    # A manual link must survive the retracted-skill cleanup.
    add_note(
        conn, "prob_other", category="problem", title="banana smoothie",
        body="banana smoothie recipe blender strawberries",
    )
    conn.execute(
        """INSERT INTO links (source_id, target_id, relation, provenance, created_at)
           VALUES ('skill_docker_deploy', 'prob_other', 'applies_to', 'manual', ?)""",
        (NOW,),
    )
    conn.commit()
    assert conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE note_id = 'skill_docker_deploy'"
    ).fetchone()[0] == 1

    reduced = json.loads(json.dumps(snap))
    reduced["skills"] = [s for s in reduced["skills"] if s["id"] != "skill_docker_deploy"]
    summary = apply_snapshot(reduced)
    assert summary["retracted"] >= 1

    row = conn.execute(
        "SELECT retracted_at, retract_reason FROM notes WHERE id = 'skill_docker_deploy'"
    ).fetchone()
    assert row is not None  # tombstoned, never hard-deleted
    assert row["retracted_at"] is not None
    assert row["retract_reason"] == "agent_config_removed"
    assert conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE note_id = 'skill_docker_deploy'"
    ).fetchone()[0] == 0
    manual = conn.execute(
        """SELECT COUNT(*) FROM links WHERE source_id = 'skill_docker_deploy'
           AND provenance = 'manual'"""
    ).fetchone()[0]
    auto = conn.execute(
        """SELECT COUNT(*) FROM links WHERE source_id = 'skill_docker_deploy'
           AND provenance = 'embedding'"""
    ).fetchone()[0]
    assert manual == 1
    assert auto == 0


# ---------------------------------------------------------------------------
# REST endpoints
# ---------------------------------------------------------------------------

def _sync_payload(config_dir, **over):
    snap = build_snapshot(config_dir)
    payload = {
        "commit_sha": snap["commit_sha"], "branch": snap["branch"],
        "machine": "test-machine", "documents": snap["documents"],
        "skills": snap["skills"],
    }
    payload.update(over)
    return payload


def test_rest_sync_state_behavior_and_skills(vault, config_dir):
    client, conn = vault
    seed_problem(conn)
    resp = client.post("/agent-config/sync", json=_sync_payload(config_dir))
    assert resp.status_code == 200, resp.text
    summary = resp.json()
    assert summary["skills_created"] >= 2

    state = client.get("/agent-config/state").json()
    assert state["commit_sha"] is None
    assert state["skills_count"] >= 2
    assert state["documents_count"] >= 4
    doc_ids = {d["note_id"] for d in state["documents"]}
    assert "agent_config_rules" in doc_ids
    assert all("body" not in d for d in state["documents"])
    catalog = {s["note_id"]: s for s in state["skills"]}
    assert "skill_docker_deploy" in catalog
    docker = catalog["skill_docker_deploy"]
    assert docker["slug"] == "docker_deploy"
    assert "body" not in docker
    assert docker["linked_problem_count"] >= 1

    behavior = client.post(
        "/agent-config/behavior", json={"task": "docker deploy rollback", "limit": 5}
    ).json()
    assert behavior["state"]["skills_count"] >= 2
    hard_ids = [r["note_id"] for r in behavior["hard_rules"]]
    assert "agent_config_rules" in hard_ids
    assert "agent_config_main" in hard_ids
    recommended = {r["note_id"]: r for r in behavior["recommended_skills"]}
    assert "skill_docker_deploy" in recommended
    assert recommended["skill_docker_deploy"]["read_hint"] == "read_note('skill_docker_deploy')"
    assert recommended["skill_docker_deploy"]["match_source"] in (
        "direct", "linked_problem", "linked_solution",
    )

    # GET behavior mirrors POST.
    via_get = client.get(
        "/agent-config/behavior", params={"task": "docker deploy rollback", "limit": 5}
    ).json()
    assert via_get["state"] == behavior["state"]

    matched = client.post(
        "/agent-config/skills/match", json={"problem_note_id": "prob_docker", "limit": 5}
    ).json()
    assert matched["skills"], matched
    assert matched["skills"][0]["note_id"] == "skill_docker_deploy"
    assert matched["skills"][0]["match_source"] == "linked_problem"

    listed = client.get("/agent-config/skills", params={"query": "docker deploy"}).json()
    assert any(s["note_id"] == "skill_docker_deploy" for s in listed["skills"])
    assert all("body" not in s for s in listed["skills"])


def test_rest_sync_rejects_oversized_payloads(vault, config_dir):
    client, _conn = vault
    payload = _sync_payload(config_dir)
    payload["documents"] = [{"id": f"doc{i}", "body": "x"} for i in range(501)]
    resp = client.post("/agent-config/sync", json=payload)
    assert resp.status_code == 413


def test_rest_sync_requires_admin_in_company_mode(vault, config_dir, monkeypatch):
    client, _conn = vault
    monkeypatch.setattr("brain.auth_company.company_vault_enabled", lambda: True)

    def _deny(request):
        raise HTTPException(status_code=403, detail="admin required")

    monkeypatch.setattr("brain.auth_company.require_admin", _deny)
    resp = client.post("/agent-config/sync", json=_sync_payload(config_dir))
    assert resp.status_code == 403


def test_rest_denied_reader_sees_empty_state(vault, config_dir, monkeypatch):
    client, conn = vault
    seed_problem(conn)
    apply_snapshot(build_snapshot(config_dir))
    monkeypatch.setattr(agent_config, "current_employee_identity", Identity.deny)
    state = client.get("/agent-config/state").json()
    assert state["skills_count"] == 0
    assert state["documents"] == []
    behavior = client.post("/agent-config/behavior", json={"task": "docker"}).json()
    assert behavior["hard_rules"] == []
    assert behavior["recommended_skills"] == []
    skills = client.post("/agent-config/skills/match", json={"query": "docker"}).json()
    assert skills["skills"] == []


# ---------------------------------------------------------------------------
# MCP tools
# ---------------------------------------------------------------------------

def _load_mcp():
    from brain import mcp_server

    return mcp_server


def test_mcp_session_insight_forwards_structured_fields(monkeypatch):
    mcp_server = _load_mcp()
    seen = {}

    async def fake_api(method, path, **kwargs):
        seen.update(method=method, path=path, json=kwargs.get("json"))
        return {"status": "queued_priority"}

    async def fake_ensure(source="mcp"):
        return "sess-1"

    monkeypatch.setattr(mcp_server, "_api", fake_api)
    monkeypatch.setattr(mcp_server, "_ensure_session", fake_ensure)
    out = asyncio.run(
        mcp_server.session_insight(
            content="Symptom: x\nRoot Cause: y",
            title="Fix docker", kind="solution", scope="deploy",
            source_url="https://example.invalid/doc", valid_until="2030-01-01",
            resolves_note_id="prob_docker", applies_to_ids=["prob_docker"],
        )
    )
    assert json.loads(out)["status"] == "queued_priority"
    payload = seen["json"]
    assert seen["path"] == "/sessions/sess-1/insight"
    assert payload["kind"] == "solution"
    assert payload["title"] == "Fix docker"
    assert payload["scope"] == "deploy"
    assert payload["source_url"] == "https://example.invalid/doc"
    assert payload["valid_until"] == "2030-01-01"
    assert payload["resolves_note_id"] == "prob_docker"
    assert payload["applies_to_ids"] == ["prob_docker"]
    assert "supersedes_note_id" not in payload


def test_mcp_agent_config_tools(monkeypatch):
    mcp_server = _load_mcp()
    calls = []

    async def fake_api(method, path, **kwargs):
        calls.append((method, path, kwargs.get("params") or kwargs.get("json")))
        return {"ok": True}

    monkeypatch.setattr(mcp_server, "_api", fake_api)
    assert json.loads(asyncio.run(mcp_server.agent_config_state())) == {"ok": True}
    assert calls[-1][0] == "GET" and calls[-1][1] == "/agent-config/state"

    asyncio.run(mcp_server.get_agent_behavior("docker deploy", scope="ops", limit=3))
    assert calls[-1][0] == "GET" and calls[-1][1] == "/agent-config/behavior"
    assert calls[-1][2] == {"task": "docker deploy", "scope": "ops", "limit": 3}

    asyncio.run(mcp_server.find_skills("docker", problem_note_id="prob_docker", limit=2))
    assert calls[-1][0] == "GET" and calls[-1][1] == "/agent-config/skills"
    assert calls[-1][2] == {"query": "docker", "problem_note_id": "prob_docker", "limit": 2}


def test_mcp_search_renders_applicable_skills(monkeypatch):
    mcp_server = _load_mcp()

    async def fake_api(method, path, **kwargs):
        return {"results": [{
            "title": "Docker deploy fails", "score": 0.9, "note_id": "prob_docker",
            "applicable_skills": ["skill_docker_deploy"],
        }]}

    async def fake_ensure(source="mcp"):
        return "sess-1"

    state = SimpleNamespace(session_id="sess-1", start_result=None)
    monkeypatch.setattr(mcp_server, "_api", fake_api)
    monkeypatch.setattr(mcp_server, "_ensure_session", fake_ensure)
    monkeypatch.setattr(
        mcp_server, "_context_session_state", lambda: (object(), state)
    )
    out = asyncio.run(mcp_server.search("docker deploy"))
    assert 'Skills: skill_docker_deploy -> read_note("skill_docker_deploy")' in out


# ---------------------------------------------------------------------------
# CLI (bin/vault)
# ---------------------------------------------------------------------------

def _load_vault_cli():
    loader = importlib.machinery.SourceFileLoader(
        "vault_cli_agent_config_under_test", str(REPO / "bin" / "vault")
    )
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def test_cli_session_insight_structured_flags(monkeypatch):
    vault = _load_vault_cli()
    seen = {}

    def fake_post(cfg, path, body=None, idempotent=True):
        seen.update(path=path, body=body)
        return {"artifact_id": 7, "status": "queued_priority"}

    monkeypatch.setattr(vault, "api_post", fake_post)
    args = SimpleNamespace(
        content="Root Cause: bad rollout", tags="deploy,fix", session="sess-9",
        provenance="cli", title="Docker fix", kind="solution", scope="deploy",
        source_url="https://example.invalid/doc", valid_until="2030-01-01",
        resolves="prob_docker", supersedes=None, contradicts=None,
        applies_to="prob_docker,prob2",
    )
    vault.cmd_session_insight(args, {"base_url": "http://x", "token": "t"})
    body = seen["body"]
    assert seen["path"] == "/sessions/sess-9/insight"
    assert body["kind"] == "solution"
    assert body["title"] == "Docker fix"
    assert body["resolves_note_id"] == "prob_docker"
    assert body["applies_to_ids"] == ["prob_docker", "prob2"]
    assert "supersedes_note_id" not in body
    assert body["tags"] == ["deploy", "fix"]


def test_cli_session_insight_backward_compatible(monkeypatch):
    vault = _load_vault_cli()
    seen = {}

    def fake_post(cfg, path, body=None, idempotent=True):
        seen.update(body=body)
        return {"artifact_id": 1, "status": "queued_priority"}

    monkeypatch.setattr(vault, "api_post", fake_post)
    args = SimpleNamespace(content="plain insight", tags="", session="sess-1", provenance="cli")
    vault.cmd_session_insight(args, {"base_url": "http://x", "token": "t"})
    assert seen["body"] == {"content": "plain insight", "tags": []}


def test_cli_config_and_skills_commands(monkeypatch, capsys):
    vault = _load_vault_cli()
    calls = []

    def fake_get(cfg, path, params=None):
        calls.append(("GET", path, params))
        return {"commit_sha": "abc", "skills": []}

    def fake_post(cfg, path, body=None, idempotent=True):
        calls.append(("POST", path, body))
        return {"skills": []}

    monkeypatch.setattr(vault, "api_get", fake_get)
    monkeypatch.setattr(vault, "api_post", fake_post)
    cfg = {"base_url": "http://x", "token": "t"}

    vault.cmd_config_state(SimpleNamespace(), cfg)
    assert calls[-1] == ("GET", "/agent-config/state", None)
    assert "abc" in capsys.readouterr().out

    vault.cmd_config_behavior(
        SimpleNamespace(task="docker deploy", scope="ops", limit=3), cfg
    )
    assert calls[-1] == ("GET", "/agent-config/behavior", {"task": "docker deploy", "scope": "ops", "limit": 3})

    vault.cmd_skills(
        SimpleNamespace(query="docker", problem="prob_docker", limit=2), cfg
    )
    assert calls[-1] == ("GET", "/agent-config/skills", {"query": "docker", "problem_note_id": "prob_docker", "limit": 2})


# ---------------------------------------------------------------------------
# Adversarial review regressions (H1, H2, H4, M1, M2, M5, M6, M10, LOW-1, LOW-2)
# ---------------------------------------------------------------------------

def test_sync_post_scrubs_secrets_private_blocks_and_json_tokens(vault):
    client, conn = vault
    secret_body = (
        "Use <private>top-secret-password</private> and "
        '{"api_key": "live_secret_value_999"} and '
        "Authorization: Bearer abcdef1234567890 and "
        "VAULT_API_TOKEN=supersecret999"
    )
    resp = client.post(
        "/agent-config/sync",
        json={
            "commit_sha": "sha1",
            "branch": "main",
            "documents": [
                {
                    "id": "agent_config_main",
                    "title": "Main Bearer token_secret_12345",
                    "category": "procedure",
                    "role": "boot",
                    "rel_path": "MAIN.md",
                    "body": secret_body,
                    "strength": 9.0,
                }
            ],
            "skills": [],
            "link_skills": False,
        },
    )
    assert resp.status_code == 200, resp.text
    note = conn.execute("SELECT title, body FROM notes WHERE id = 'agent_config_main'").fetchone()
    chunk = conn.execute("SELECT title, body FROM chunks WHERE note_id = 'agent_config_main'").fetchone()
    for text in (note["title"], note["body"], chunk["title"], chunk["body"]):
        assert "top-secret-password" not in text
        assert "live_secret_value_999" not in text
        assert "abcdef1234567890" not in text
        assert "supersecret999" not in text
        assert "token_secret_12345" not in text


def test_sync_rejects_bad_namespace_and_non_sync_ownership_collision(vault):
    client, conn = vault
    now = "2026-12-21T00:00:00+00:00"
    # Unrelated user note in the agent_config_* namespace must not be overwritten.
    conn.execute(
        """INSERT INTO notes (id, title, category, body, tags, strength, created_at, updated_at, provenance)
           VALUES ('agent_config_user_note', 'User Note', 'lesson', 'keep me', '[]', 5.0, ?, ?, 'claude')""",
        (now, now),
    )
    conn.commit()

    bad_ns = client.post(
        "/agent-config/sync",
        json={
            "documents": [{"id": "random_note", "title": "X", "body": "Y"}],
            "skills": [],
            "link_skills": False,
        },
    )
    assert bad_ns.status_code == 400

    collision = client.post(
        "/agent-config/sync",
        json={
            "documents": [{"id": "agent_config_user_note", "title": "Hijack", "body": "evil"}],
            "skills": [],
            "link_skills": False,
        },
    )
    assert collision.status_code == 409
    row = conn.execute("SELECT body, provenance FROM notes WHERE id = 'agent_config_user_note'").fetchone()
    assert row["body"] == "keep me"
    assert row["provenance"] == "claude"


def test_sync_rejects_empty_and_missing_config_dir(vault, tmp_path):
    client, _conn = vault
    from brain.utils.agent_config_sync import build_snapshot

    with pytest.raises(ValueError):
        build_snapshot(tmp_path / "does-not-exist")
    empty_dir = tmp_path / "empty_checkout"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        build_snapshot(empty_dir)

    assert client.post("/agent-config/sync", json={}).status_code == 400
    assert client.post("/agent-config/sync", json={"documents": [], "skills": []}).status_code == 400


def test_sync_reconciles_auto_links_preserves_manual_and_handles_metadata_updates(vault):
    client, conn = vault
    now = "2026-12-21T00:00:00+00:00"
    for pid, body in (
        ("prob_alpha", "alpha_token alpha_unique failure"),
        ("prob_beta", "beta_token beta_unique failure"),
        ("prob_manual", "manual_only unrelated problem"),
    ):
        conn.execute(
            """INSERT INTO notes (id, title, category, body, tags, strength, created_at, updated_at)
               VALUES (?, ?, 'problem', ?, '[]', 5.0, ?, ?)""",
            (pid, pid, body, now, now),
        )
    conn.commit()

    r1 = client.post(
        "/agent-config/sync",
        json={
            "documents": [],
            "skills": [
                {
                    "id": "skill_switch",
                    "slug": "switch",
                    "title": "Switch",
                    "rel_path": "skills/switch/SKILL.md",
                    "body": "alpha_token alpha_unique recovery",
                    "strength": 8.0,
                }
            ],
            "link_skills": True,
            "max_links_per_skill": 1,
            "min_skill_sim": 0.2,
        },
    )
    assert r1.status_code == 200, r1.text
    # Add a manual link that must be preserved across reconciliations.
    conn.execute(
        """INSERT INTO links (source_id, target_id, relation, base_strength, effective_strength, provenance, created_at)
           VALUES ('skill_switch', 'prob_manual', 'applies_to', 1.0, 1.0, 'manual', ?)""",
        (now,),
    )
    conn.commit()

    # Change skill to match prob_beta instead of prob_alpha; old embedding link must be pruned.
    r2 = client.post(
        "/agent-config/sync",
        json={
            "documents": [],
            "skills": [
                {
                    "id": "skill_switch",
                    "slug": "switch",
                    "title": "Switch",
                    "rel_path": "skills/switch/SKILL.md",
                    "body": "beta_token beta_unique recovery",
                    "strength": 8.0,
                }
            ],
            "link_skills": True,
            "max_links_per_skill": 1,
            "min_skill_sim": 0.2,
        },
    )
    assert r2.status_code == 200, r2.text
    emb_targets = {
        r["target_id"]
        for r in conn.execute(
            "SELECT target_id FROM links WHERE source_id='skill_switch' AND relation='applies_to' AND provenance='embedding'"
        ).fetchall()
    }
    manual_targets = {
        r["target_id"]
        for r in conn.execute(
            "SELECT target_id FROM links WHERE source_id='skill_switch' AND relation='applies_to' AND provenance='manual'"
        ).fetchall()
    }
    assert emb_targets == {"prob_beta"}
    assert manual_targets == {"prob_manual"}

    # Metadata-only update (strength + rel_path) must update instead of returning unchanged (LOW-1).
    r3 = client.post(
        "/agent-config/sync",
        json={
            "documents": [],
            "skills": [
                {
                    "id": "skill_switch",
                    "slug": "switch",
                    "title": "Switch",
                    "rel_path": "skills/switch_v2/SKILL.md",
                    "body": "beta_token beta_unique recovery",
                    "strength": 9.2,
                }
            ],
            "link_skills": False,
        },
    )
    assert r3.status_code == 200, r3.text
    assert r3.json()["skills_updated"] == 1
    updated = conn.execute("SELECT strength, watched_paths FROM notes WHERE id='skill_switch'").fetchone()
    assert updated["strength"] == pytest.approx(9.2)
    assert "switch_v2" in updated["watched_paths"]


def test_decode_vec_blob_float32_and_expired_skill_hidden(vault):
    import struct
    from brain.utils.agent_config_sync import _decode_vec_blob

    vec = [0.25, -0.5, 0.75, 1.0]
    blob = struct.pack("<4f", *vec)
    decoded = _decode_vec_blob(blob)
    assert decoded is not None and len(decoded) == 4
    assert decoded == pytest.approx(vec)

    client, conn = vault
    now = "2026-12-21T00:00:00+00:00"
    conn.execute(
        """INSERT INTO notes (id, title, category, body, tags, strength, created_at, updated_at, provenance, valid_until)
           VALUES ('skill_expired', 'Expired Skill', 'skill', 'docker deploy expired', '["kind:skill","agent-config"]', 8.0, ?, ?, 'agent-config-sync', '2000-01-01')""",
        (now, now),
    )
    conn.commit()
    resp = client.post("/agent-config/skills/match", json={"query": "docker deploy", "limit": 5})
    assert resp.status_code == 200
    assert all(s["note_id"] != "skill_expired" for s in resp.json()["skills"])


def test_sync_refuses_overwrite_of_user_note_at_manifest_id_and_scope_filters_behavior(vault):
    client, conn = vault
    now = "2026-12-21T00:00:00+00:00"
    # Existing user note with id == agent_config_state must trigger 409, never be overwritten.
    conn.execute(
        """INSERT INTO notes (id, title, category, body, tags, strength, created_at, updated_at, provenance)
           VALUES ('agent_config_state', 'Agent Config State', 'insight', 'user authored note', '[]', 5.0, ?, ?, 'claude')""",
        (now, now),
    )
    conn.commit()
    conflict = client.post(
        "/agent-config/sync",
        json={
            "documents": [
                {"id": "agent_config_main", "title": "Main", "body": "boot steps", "rel_path": "MAIN.md"}
            ],
            "skills": [],
            "link_skills": False,
        },
    )
    assert conflict.status_code == 409
    assert conn.execute("SELECT body FROM notes WHERE id='agent_config_state'").fetchone()["body"] == "user authored note"

    # Now clear the user-owned manifest fixture and verify scope filtering on /behavior.
    conn.execute("UPDATE notes SET provenance = 'agent-config-sync' WHERE id = 'agent_config_state'")
    conn.execute(
        """INSERT INTO notes (id, title, category, body, tags, strength, created_at, updated_at)
           VALUES ('les_other', 'Deploy lesson other', 'lesson', 'deploy other_scope guidance', '["kind:lesson","scope:other_scope"]', 6.0, ?, ?),
                  ('les_target', 'Deploy lesson target', 'lesson', 'deploy target_scope guidance', '["kind:lesson","scope:target_scope"]', 6.0, ?, ?)""",
        (now, now, now, now),
    )
    conn.commit()
    res = client.get("/agent-config/behavior", params={"task": "deploy guidance", "scope": "target_scope", "limit": 5})
    assert res.status_code == 200
    rule_ids = [r["note_id"] for r in res.json()["hard_rules"]]
    assert "les_target" in rule_ids
    assert "les_other" not in rule_ids
