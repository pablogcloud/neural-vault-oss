"""End-to-end integration tests for the wired ideal agent memory stack."""
from __future__ import annotations

import asyncio
import importlib.machinery
import importlib.util
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from brain import database
from brain.api import search as search_mod
from brain.main import app


def _load_vault_cli():
    cli_path = Path(__file__).parents[1] / "bin" / "vault"
    loader = importlib.machinery.SourceFileLoader("vault_cli_mod", str(cli_path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


@pytest.fixture
def live_app(tmp_path, monkeypatch):
    db_path = tmp_path / "brain.db"
    database._invalidate_connection()
    monkeypatch.setattr(database, "DB_PATH", db_path)
    for var in ("COMPANY_VAULT", "SEARCH_MIN_VEC_SIM", "SEARCH_MIN_BM25_SCORE"):
        monkeypatch.delenv(var, raising=False)

    import brain.migrate as migrate_mod

    monkeypatch.setattr(migrate_mod, "DB_PATH", db_path)
    migrate_mod.init_schema()

    vectors: list[tuple[str, float]] = []
    monkeypatch.setattr(search_mod, "embed", lambda _: [0.0] * 384)
    monkeypatch.setattr(search_mod, "_vec_knn", lambda *_: vectors)

    with TestClient(app) as client:
        yield client, db_path, vectors
    database._invalidate_connection()


def test_full_closed_loop_through_main_app(live_app):
    client, db_path, vectors = live_app
    now = datetime.now(timezone.utc)
    stale_ts = (now - timedelta(days=120)).isoformat()

    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """INSERT INTO notes (id, title, category, body, tags, strength, created_at, updated_at, watched_paths)
           VALUES (?, ?, 'practice', ?, '[]', 6.0, ?, ?, ?)""",
        (
            "deploy-overlay-note",
            "Code-only brain deploy overlay",
            "Use deploy/deploy-brain-code.sh so docker export never hangs.",
            stale_ts,
            stale_ts,
            json.dumps(["deploy/deploy-brain-code.sh"]),
        ),
    )
    conn.execute(
        "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, '')",
        (
            "deploy-overlay-note",
            "Code-only brain deploy overlay",
            "Use deploy/deploy-brain-code.sh so docker export never hangs.",
        ),
    )
    conn.commit()
    conn.close()

    # 1. Honest no-match on unrelated query (vectors present, below floor: cosine=0.10 -> L2=sqrt(1.8))
    vectors.append(("deploy-overlay-note", 1.8 ** 0.5))
    nm = client.post(
        "/search/v2",
        json={"query": "unrelated quantum zebra", "session_id": "ses-e2e", "caller_source": "codex"},
    )
    assert nm.status_code == 200
    nm_body = nm.json()
    assert nm_body["no_match"] is True
    assert nm_body["results"] == []

    # 2. Relevant query hits the strong-but-stale note and flags refresh_required
    vectors.clear()
    vectors.append(("deploy-overlay-note", 0.15))
    hit = client.post(
        "/search/v2",
        json={"query": "deploy overlay", "session_id": "ses-e2e", "caller_source": "codex"},
    )
    assert hit.status_code == 200
    hit_body = hit.json()
    assert hit_body["no_match"] is False
    assert len(hit_body["results"]) == 1
    first = hit_body["results"][0]
    assert first["note_id"] == "deploy-overlay-note"
    assert first["freshness_band"] == "stale"
    assert first["refresh_required"] is True
    recall_id = hit_body["recall_event_id"]
    assert isinstance(recall_id, int)

    # 3. Refresh queue lists the strong-but-stale note
    rq = client.get("/freshness/refresh-queue")
    assert rq.status_code == 200
    rq_items = rq.json()["items"] if isinstance(rq.json(), dict) else rq.json()
    assert any(item["note_id"] == "deploy-overlay-note" for item in rq_items)

    # 4. Report positive outcome -> auto-confirms freshness and adds receipt-gated savings
    out = client.post(
        "/outcomes/report",
        json={
            "item_type": "note",
            "item_id": "deploy-overlay-note",
            "helped": True,
            "agent_id": "codex-win",
            "session_id": "ses-e2e",
            "recall_event_id": recall_id,
            "tokens_saved_est": 2400,
        },
    )
    assert out.status_code == 200
    assert out.json()["stats"]["distinct_helped_agents"] == 1

    # 5. Re-search confirms note is now fresh and no longer refresh_required
    hit2 = client.post(
        "/search/v2",
        json={"query": "deploy overlay", "session_id": "ses-e2e", "caller_source": "claude"},
    )
    assert hit2.json()["results"][0]["freshness_band"] == "fresh"
    assert hit2.json()["results"][0]["refresh_required"] is False
    assert hit2.json()["results"][0]["distinct_agent_confirmations"] == 1

    # 6. Structured playbook lifecycle: create -> approve -> match -> smoke-test
    pb = client.post(
        "/playbooks/",
        json={
            "slug": "safe-brain-deploy",
            "title": "Safe code-only brain deploy",
            "domain": "ops",
            "trigger_keywords": ["deploy-brain-code", "overlay", "docker export"],
            "trigger_globs": ["deploy/*.sh"],
            "steps": ["Run deploy/deploy-brain-code.sh", "Verify /health returns 200"],
            "checks": ["curl -sf http://localhost:8100/health"],
            "reasoning": "Full compose build hangs on VPS export.",
            "watched_paths": ["deploy/deploy-brain-code.sh"],
            "author": "codex",
        },
    )
    assert pb.status_code == 200
    assert pb.json()["status"] == "draft"
    assert client.post("/playbooks/safe-brain-deploy/approve", json={"approved_by": "owner"}).status_code == 200

    matched = client.post(
        "/playbooks/match",
        json={"query": "deploy-brain-code overlay", "files": ["deploy/deploy-brain-code.sh"], "session_id": "ses-e2e"},
    )
    assert matched.status_code == 200
    assert matched.json()["no_match"] is False
    assert matched.json()["matches"][0]["slug"] == "safe-brain-deploy"

    smoke = client.post("/playbooks/safe-brain-deploy/smoke-test", json={})
    assert smoke.status_code == 200
    assert smoke.json()["ok"] is True

    # 7. Stuck detector surfaces the approved playbook on repeated failures
    stuck = client.post(
        "/stuck/check",
        json={
            "session_id": "ses-e2e",
            "caller_source": "codex",
            "events": [
                {"tool_name": "bash", "target": "deploy/deploy-brain-code.sh", "error_sig": "docker export hang", "succeeded": False},
                {"tool_name": "bash", "target": "deploy/deploy-brain-code.sh", "error_sig": "docker export hang", "succeeded": False},
                {"tool_name": "bash", "target": "deploy/deploy-brain-code.sh", "error_sig": "docker export hang", "succeeded": False},
            ],
            "files": ["deploy/deploy-brain-code.sh"],
        },
    )
    assert stuck.status_code == 200
    assert stuck.json()["stuck"] is True
    assert stuck.json()["no_match"] is False
    assert any(p["slug"] == "safe-brain-deploy" for p in stuck.json()["playbooks"])

    # 8. Session attribution ledger & receipt-gated ROI reflect the entire session
    ses = client.get("/ledger/session/ses-e2e")
    assert ses.status_code == 200
    ses_body = ses.json()
    assert ses_body["summary"]["total_recalls"] >= 4
    assert ses_body["summary"]["no_matches"] >= 1
    assert ses_body["summary"]["helped"] == 1
    assert ses_body["summary"]["tokens_saved_est"] == 2400

    roi = client.get("/ledger/roi", params={"days": 7})
    assert roi.status_code == 200
    assert roi.json()["receipt_gated_tokens_saved"] == 2400


def test_mcp_new_tools_registered_and_delegate_to_api(monkeypatch):
    import brain.mcp_server as m

    calls = []

    async def fake_api(method, path, **kwargs):
        calls.append((method, path, kwargs))
        if path == "/search/v2":
            return {
                "results": [
                    {
                        "note_id": "n1",
                        "title": "Stale Note",
                        "score": 0.88,
                        "freshness_band": "stale",
                        "refresh_required": True,
                        "distinct_agent_confirmations": 3,
                    }
                ],
                "no_match": False,
                "recall_event_id": 42,
            }
        return {"ok": True, "path": path}

    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    monkeypatch.setattr(m, "_api", fake_api)

    async def fake_ensure_session(source="mcp"):
        return "ses-mcp-1"

    monkeypatch.setattr(m, "_ensure_session", fake_ensure_session)
    assert len(m.PROFILE_DENIED_TOOLS) == 9
    for tool_name in (
        "report_outcome",
        "session_attribution",
        "recall_roi",
        "confirm_note",
        "refresh_queue",
        "match_playbooks",
        "save_playbook",
        "smoke_test_playbook",
        "check_stuck",
    ):
        assert tool_name in m._REGISTERED_TOOL_NAMES

    out = json.loads(asyncio.run(m.report_outcome("n1", True, tokens_saved_est=500)))
    assert out["ok"] is True
    assert calls[-1][1] == "/outcomes/report"

    roi = json.loads(asyncio.run(m.recall_roi(days=14)))
    assert roi["ok"] is True
    assert calls[-1][1] == "/ledger/roi"

    conf = json.loads(asyncio.run(m.confirm_note("n1")))
    assert conf["ok"] is True
    assert calls[-1][1] == "/freshness/confirm/n1"


def test_vault_cli_new_commands_dispatch(monkeypatch, capsys):
    cli = _load_vault_cli()
    calls = []

    def fake_post(cfg, path, body, **kwargs):
        calls.append(("POST", path, body, kwargs))
        if path == "/search/v2":
            return {"results": [], "no_match": True, "no_match_reason": "below_threshold"}
        return {"ok": True}

    def fake_get(cfg, path, params=None):
        calls.append(("GET", path, params, {}))
        return {"ok": True}

    monkeypatch.setattr(cli, "load_config", lambda: {"base_url": "http://test", "token": "t", "machine": "dev"})
    monkeypatch.setattr(cli, "api_post", fake_post)
    monkeypatch.setattr(cli, "api_get", fake_get)

    for argv in (
        ["vault", "search", "missing topic"],
        ["vault", "outcome", "report", "note-1", "--helped", "--tokens-saved", "300"],
        ["vault", "ledger", "roi", "--days", "14"],
        ["vault", "freshness", "confirm", "note-1"],
        ["vault", "freshness", "queue"],
        ["vault", "playbook", "match", "deploy"],
        ["vault", "playbook", "tree"],
        ["vault", "playbook", "smoke-test", "safe-deploy"],
    ):
        monkeypatch.setattr("sys.argv", argv)
        cli.main()

    paths = [p for _, p, _, _ in calls]
    assert "/search/v2" in paths
    assert "/outcomes/report" in paths
    outcome_call = next(c for c in calls if c[1] == "/outcomes/report")
    assert outcome_call[3].get("idempotent") is False
    assert "/ledger/roi" in paths
    assert "/freshness/confirm/note-1" in paths
    assert "/freshness/refresh-queue" in paths
    assert "/playbooks/match" in paths
    assert "/playbooks/tree" in paths
    assert "/playbooks/safe-deploy/smoke-test" in paths
    assert "No match for: missing topic (below_threshold)" in capsys.readouterr().out


def test_review_regressions_redaction_mcp_error_cli_cache_and_limits(live_app, tmp_path, monkeypatch):
    import subprocess
    import brain.mcp_server as m

    client, db_path, vectors = live_app

    # 1. MCP search surfaces API error instead of claiming no-match
    async def fake_err_api(method, path, **kwargs):
        return {"detail": "database unavailable"}

    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    monkeypatch.setattr(m, "_api", fake_err_api)
    async def fake_ensure(source="mcp"):
        return "ses-err"
    monkeypatch.setattr(m, "_ensure_session", fake_ensure)
    fake_state = m._SessionState(session_id="ses-err")
    monkeypatch.setattr(m, "_context_session_state", lambda: (object(), fake_state))
    err_out = asyncio.run(m.search("anything"))
    assert "Search error: database unavailable" in err_out
    assert "no match" not in err_out.lower()

    # 2. Reserved playbook slugs 'tree' and 'match' are rejected
    for reserved in ("tree", "match"):
        resp = client.post(
            "/playbooks/",
            json={"slug": reserved, "title": "Bad", "steps": ["step 1"]},
        )
        assert resp.status_code == 422

    # 3. Stuck hook redacts env tokens, API keys, passwords, and basic-auth URLs
    hook_path = Path(__file__).parents[1] / "hooks" / "vault-stuck-detector.js"
    state_dir = tmp_path / "stuck-state"
    env = {"NEURAL_VAULT_STUCK_STATE_DIR": str(state_dir)}
    secret_msg = (
        "Failed with GITHUB_TOKEN=ghp_1234567890abcdef "
        "OPENAI_API_KEY=sk-abcdef1234567890 PGPASSWORD=supersecret "
        "https://alice:topsecret@db.internal/app"
    )
    payload = json.dumps({
        "session_id": "redact-ses",
        "tool_name": "bash",
        "tool_input": {"command": "deploy"},
        "succeeded": False,
        "error": secret_msg,
    })
    res = subprocess.run(
        ["node", str(hook_path)],
        input=payload,
        text=True,
        capture_output=True,
        env={**__import__("os").environ, **env},
        check=True,
    )
    assert res.returncode == 0
    saved = (state_dir / "stuck-window-redact-ses.json").read_text("utf-8")
    for leaked in ("ghp_1234567890abcdef", "sk-abcdef1234567890", "supersecret", "topsecret"):
        assert leaked not in saved

    # 4. bin/vault resolves cached session via _state_path
    cli = _load_vault_cli()
    monkeypatch.setattr(cli, "SESSION_STATE_DIR", str(tmp_path / "cli-state"))
    monkeypatch.delenv("VAULT_SESSION_ID", raising=False)
    cache_file = cli._state_path("codex")
    Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
    Path(cache_file).write_text(json.dumps({"session_id": "ses-cached-123"}), encoding="utf-8")
    args = type("A", (), {"session": None, "provenance": "codex"})()
    assert cli._resolve_session_id_optional(args) == "ses-cached-123"

    # 5. Ledger prune removes old entries cleanly
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "INSERT INTO recall_ledger (session_id, caller_source, trigger_kind, query, created_at) "
        "VALUES ('old', 'codex', 'search', 'ancient', '2020-01-01T00:00:00+00:00')"
    )
    conn.commit()
    conn.close()
    pruned = client.post("/ledger/prune", params={"days": 30})
    assert pruned.status_code == 200
    assert pruned.json()["deleted"] == 1

    # 6. /freshness/refresh-queue honors limit
    rq = client.get("/freshness/refresh-queue", params={"limit": 1})
    assert rq.status_code == 200
    assert len(rq.json()) <= 1

    # 7. Slash session IDs work in /ledger/session/{session_id:path} and prune preserves outcome links
    conn = sqlite3.connect(str(db_path))
    cur = conn.execute(
        "INSERT INTO recall_ledger (session_id, caller_source, trigger_kind, query, created_at) "
        "VALUES ('org/team/ses-1', 'router', 'search', 'old query', '2020-01-01T00:00:00+00:00')"
    )
    old_recall_id = cur.lastrowid
    conn.execute(
        "INSERT INTO note_outcomes (item_type, item_id, session_id, recall_event_id, agent_id, helped, tokens_saved_est, created_at) "
        "VALUES ('note', 'n1', NULL, ?, 'codex', 1, 700, '2026-12-20T00:00:00+00:00')",
        (old_recall_id,),
    )
    conn.commit()
    conn.close()
    assert client.post("/ledger/prune", params={"days": 30}).json()["deleted"] == 1
    slash_ses = client.get("/ledger/session/org/team/ses-1")
    assert slash_ses.status_code == 200
    assert slash_ses.json()["summary"]["tokens_saved_est"] == 700

    # 8. Playbook approval rejects drafts without checks
    draft = client.post(
        "/playbooks/",
        json={
            "slug": "no-checks-draft",
            "title": "Draft without checks",
            "trigger_keywords": ["deploy"],
            "steps": ["step 1"],
            "checks": [],
        },
    )
    assert draft.status_code == 200
    assert client.post("/playbooks/no-checks-draft/approve", json={"approved_by": "owner"}).status_code == 422


def _ledger_count(db_path):
    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute("SELECT COUNT(*) FROM recall_ledger").fetchone()[0]
    finally:
        conn.close()


def test_search_record_ledger_false_writes_no_rows(live_app, monkeypatch):
    monkeypatch.delenv("RECALL_LEDGER_IGNORE_CALLERS", raising=False)
    client, db_path, _vectors = live_app
    resp = client.post(
        "/search/v2",
        json={
            "query": "deploy overlay",
            "session_id": "ses-no-ledger",
            "caller_source": "codex",
            "record_ledger": False,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["recall_event_id"] is None
    assert _ledger_count(db_path) == 0


def test_search_ignored_caller_writes_no_rows(live_app, monkeypatch):
    monkeypatch.delenv("RECALL_LEDGER_IGNORE_CALLERS", raising=False)
    client, db_path, _vectors = live_app
    resp = client.post(
        "/search/v2",
        json={
            "query": "deploy overlay",
            "session_id": "ses-ignored",
            "caller_source": "lesson-loop-sync",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["recall_event_id"] is None
    assert _ledger_count(db_path) == 0


def test_ledger_roi_and_no_matches_exclude_ignored_and_bulk(live_app, monkeypatch):
    monkeypatch.delenv("RECALL_LEDGER_IGNORE_CALLERS", raising=False)
    client, db_path, _vectors = live_app
    now = datetime.now(timezone.utc).isoformat()
    conn = sqlite3.connect(str(db_path))

    def insert(caller, query, matched, result_count, no_match=0):
        conn.execute(
            "INSERT INTO recall_ledger (session_id, caller_source, trigger_kind, "
            "query, matched_ids, result_count, no_match, created_at) "
            "VALUES ('ses-closed-loop', ?, 'search', ?, ?, ?, ?, ?)",
            (caller, query, json.dumps(matched), result_count, no_match, now),
        )

    for _ in range(3):
        insert("codex", "bulk sweep", ["bulk-dud"], 50)
        insert("lesson-loop-sync", "sync sweep", ["ignored-dud"], 1)
        insert("codex", "real recall", ["real-dud"], 1)
    insert("lesson-loop-sync", "ignored gap query", [], 0, no_match=1)
    insert("codex", "real gap query", [], 0, no_match=1)
    conn.commit()
    conn.close()

    roi = client.get("/ledger/roi", params={"days": 7})
    assert roi.status_code == 200
    zero_ids = [c["item_id"] for c in roi.json()["zero_value_candidates"]]
    assert "bulk-dud" not in zero_ids
    assert "ignored-dud" not in zero_ids
    assert "real-dud" in zero_ids

    no_matches = client.get("/ledger/no-matches", params={"days": 7})
    assert no_matches.status_code == 200
    body = no_matches.json()
    assert body["total_no_matches"] == 1
    queries = [item["query"] for item in body["items"]]
    assert "real gap query" in queries
    assert "ignored gap query" not in queries


def test_personal_instructions_mention_closed_loop_tools():
    import brain.mcp_server as m

    assert "match_playbooks" in m.PERSONAL_INSTRUCTIONS
    assert "report_outcome" in m.PERSONAL_INSTRUCTIONS
    assert "confirm_note" in m.PERSONAL_INSTRUCTIONS


def test_stuck_hook_reads_token_from_secrets_file(tmp_path):
    import os
    import subprocess
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    hook_path = Path(__file__).parents[1] / "hooks" / "vault-stuck-detector.js"
    secrets_file = tmp_path / "classify.env"
    secrets_file.write_text(
        "# comment\nOTHER=value\nVAULT_API_TOKEN=secret-from-file-123\n",
        encoding="utf-8",
    )
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(self.headers.get("Authorization"))
            length = int(self.headers["Content-Length"])
            self.rfile.read(length)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"stuck": False, "no_match": True}).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = {**os.environ}
        for var in (
            "VAULT_API_TOKEN",
            "BRAIN_API_TOKEN",
            "BRAIN_API_URL",
            "NEURAL_VAULT_ENABLE_DEFAULT_URL",
        ):
            env.pop(var, None)
        env["VAULT_API_URL"] = f"http://127.0.0.1:{server.server_port}/"
        env["NEURAL_VAULT_SECRETS_FILE"] = str(secrets_file)
        env["NEURAL_VAULT_STUCK_STATE_DIR"] = str(tmp_path / "stuck-state")
        payload = json.dumps({
            "session_id": "closed-loop-hook",
            "tool_name": "Bash",
            "tool_input": {"command": "pytest"},
            "tool_response": {"exit_code": 1, "stderr": "SQLITE_BUSY"},
        })
        for _ in range(2):
            res = subprocess.run(
                ["node", str(hook_path)],
                input=payload,
                text=True,
                capture_output=True,
                env=env,
                timeout=10,
                check=True,
            )
            assert res.returncode == 0
        assert calls == ["Bearer secret-from-file-123"]
    finally:
        server.shutdown()
        thread.join()
