"""Isolated acceptance checks for the playbook and rescue routers and Node hook."""

import json
import os
from pathlib import Path
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread, local

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain import database
from brain.api import playbooks, stuck

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / "hooks" / "vault-stuck-detector.js"
BOOK = {
    "slug": "fix-lock",
    "title": "Clear lock",
    "domain": "db",
    "trigger_keywords": ["deadlock"],
    "trigger_globs": ["db/*.sql"],
    "trigger_regex": r"SQLITE_BUSY\b",
    "watched_paths": ["db/*"],
    "steps": ["Inspect lock", "Retry"],
    "checks": ["SELECT 1"],
}
FAIL = {"tool_name": "Bash", "target": "pytest", "succeeded": False, "error_sig": "SQLITE_BUSY"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(database, "_local", local())
    database.execute_script((ROOT / "brain/schema.sql").read_text(encoding="utf8"))
    connection = database.get_connection()
    app = FastAPI()
    app.include_router(playbooks.router)
    app.include_router(stuck.router)
    with TestClient(app) as api:
        yield api
    connection.close()


def post(client, url, body=None):
    response = client.post(url, json=body)
    assert response.status_code == 200, response.text
    return response.json()


def approve(client):
    return post(client, "/playbooks/fix-lock/approve", {"approved_by": "Owner"})


@pytest.mark.parametrize(
    "patch",
    [
        {"slug": "X"},
        {"slug": "a"},
        {"slug": "a" * 65},
        {"slug": "a/b"},
        {"steps": []},
        {"steps": ["  "]},
        {"trigger_regex": "["},
        {"trigger_regex": r"(a)\1"},
        {"status": "approved"},
        {"approved_by": "agent"},
        {"stale_after_days": 0},
    ],
)
def test_invalid_input(client, patch):
    assert client.post("/playbooks/", json=BOOK | patch).status_code == 422


def test_company_approval_requires_admin(client, monkeypatch):
    post(client, "/playbooks/", BOOK)
    monkeypatch.setenv("COMPANY_VAULT", "1")
    assert (
        client.post("/playbooks/fix-lock/approve", json={"approved_by": "admin"}).status_code == 403
    )


def test_lifecycle(client):
    assert post(client, "/playbooks/", BOOK)["status"] == "draft"
    assert client.get("/playbooks/missing").status_code == 404
    url = "/playbooks/fix-lock"
    assert client.post(url + "/approve", json={"approved_by": " "}).status_code == 422
    approved = approve(client)
    assert approved["approved_by"] == "Owner"
    assert approved["approved_at"] == approved["last_confirmed_at"]
    assert client.post(url + "/approve", json={"approved_by": "A"}).status_code == 409
    assert client.get("/playbooks/?status=draft").json() == []
    assert client.get("/playbooks/?domain=other").json() == []
    assert (
        client.get("/playbooks/?domain=db&status=approved").json()[0]["freshness_band"] == "fresh"
    )
    assert client.get(url).json()["steps"] == BOOK["steps"]
    changed = post(client, "/playbooks/", BOOK | {"steps": ["Replace"]})
    assert changed["status"] == "draft" and changed["approved_at"] is None
    post(client, "/playbooks/", BOOK | {"status": "deprecated"})
    assert client.post(url + "/approve", json={"approved_by": "A"}).status_code == 409
    assert not post(client, "/playbooks/match", {"query": "deadlock", "include_drafts": True})[
        "matches"
    ]


def test_smoke_freshness_and_tree(client):
    url = "/playbooks/fix-lock"
    post(client, "/playbooks/", BOOK)
    approve(client)
    assert post(client, url + "/smoke-test")["ok"]
    drift = post(client, url + "/smoke-test", {"changed_paths": [r"db\schema.sql"]})
    assert drift["refresh_required"] and drift["warnings"]
    database.write_query(
        "UPDATE playbooks SET last_confirmed_at=datetime('now','-80 days'), "
        "updated_at=datetime('now','-80 days'), created_at=datetime('now','-80 days')"
    )
    assert client.get(url).json()["freshness_band"] == "aging"
    database.write_query(
        "UPDATE playbooks SET last_confirmed_at=datetime('now','-91 days'), "
        "updated_at=datetime('now','-91 days'), created_at=datetime('now','-91 days')"
    )
    smoke = post(client, url + "/smoke-test")
    assert smoke["freshness_band"] == "stale" and smoke["refresh_required"]
    for agent in ("one", "one", "two"):
        database.write_query(
            """INSERT INTO note_outcomes(item_type,item_id,agent_id,helped,created_at)
                              VALUES ('playbook','fix-lock',?,1,datetime('now'))""",
            (agent,),
        )
    tree = client.get("/playbooks/tree").json()
    assert tree["domains"]["db"][0]["outcome_stats"]["distinct_agent_confirmations"] == 2
    assert tree["refresh_candidates"][0]["slug"] == "fix-lock"
    assert post(client, url + "/confirm")["freshness_band"] == "fresh"
    assert client.get("/playbooks/tree").json()["strongest"][0]["slug"] == "fix-lock"
    database.write_query("UPDATE note_outcomes SET helped=0")
    assert client.get("/playbooks/tree").json()["suppress_candidates"][0]["slug"] == "fix-lock"
    database.write_query("""UPDATE playbooks SET steps_json='[]', checks_json='[]',
                         trigger_globs='[]', trigger_keywords='[]', trigger_regex='['""")
    invalid = post(client, url + "/smoke-test")
    assert not invalid["ok"] and len(invalid["errors"]) >= 3
    post(
        client,
        "/playbooks/",
        BOOK | {"trigger_globs": [], "trigger_keywords": [], "trigger_regex": None},
    )
    assert not post(client, url + "/smoke-test")["ok"]


def test_match_floor_and_ledger(client):
    post(client, "/playbooks/", BOOK)
    url = "/playbooks/match"
    miss = post(client, url, {"query": "deadlock", "session_id": "s"})
    assert miss["no_match"] and miss["no_match_reason"] and miss["matches"] == []
    assert post(client, url, {"query": "DEADLOCK", "include_drafts": True})["matches"]
    approve(client)
    for body in (
        {"query": "fix DEADLOCK!"},
        {"files": ["db/x.sql"]},
        {"error_text": "SQLITE_BUSY"},
    ):
        assert post(client, url, {"query": ""} | body)["matches"][0]["slug"] == "fix-lock"
    assert post(client, url, {"query": "deadlocked"})["no_match"]
    rows = database.read_query("SELECT * FROM recall_ledger ORDER BY id")
    assert len(rows) == 6 and rows[0]["no_match"] and rows[0]["session_id"] == "s"
    assert rows[2]["trigger_kind"] == "playbook_match" and json.loads(rows[2]["matched_ids"]) == [
        "fix-lock"
    ]
    database.write_query("DROP TABLE recall_ledger")
    assert post(client, url, {"query": "deadlock"})["matches"]


LOOP = [{"tool_name": "Read", "target": "x.py"}] * 4
THRASH = [{"tool_name": op, "target": "x.py"} for op in ("Read", "Edit") * 2]
DIFFERENT = [FAIL | {"error_sig": error} for error in ("aaa", "bbb", "ccc")]
NORMAL = [{"tool_name": "Read", "target": f"{i}.py"} for i in range(12)]


@pytest.mark.parametrize(
    ("events", "signature"),
    [
        ([], None),
        (NORMAL, None),
        (LOOP[:3], None),
        (DIFFERENT[:2], None),
        ([FAIL] * 2 + NORMAL, None),
        ([FAIL | {"succeeded": True}] * 2, None),
        ([FAIL] * 2, "repeated_failure"),
        (DIFFERENT, "repeated_failure"),
        (LOOP, "tool_loop"),
        (THRASH, "file_thrash"),
        ([{"tool_name": name, "target": "a"} for name in ("Read", "Edit", "Check", "Save")], None),
        (
            [FAIL]
            + [{"tool_name": name, "target": "a"} for name in ("Read", "Edit", "Check", "Save")],
            "file_thrash",
        ),
    ],
)
def test_signatures(events, signature):
    result = stuck.detect_stuck_pattern(events)
    assert result["signature"] == signature
    assert (
        result["stuck"] == bool(signature) == bool(result["reason"]) == bool(result["search_query"])
    )


def test_no_search_when_healthy(client, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("healthy checks should not search or log")

    monkeypatch.setattr(stuck, "match_playbooks", unexpected)
    monkeypatch.setattr(database, "get_connection", unexpected)
    assert post(client, "/stuck/check", {"session_id": "s", "events": NORMAL}) == {
        "stuck": False,
        "rescue": None,
    }


def test_rescue_sources_and_audit(client):
    post(client, "/playbooks/", BOOK)
    body = {"session_id": "s", "caller_source": "codex", "events": [FAIL] * 2}
    first = post(client, "/stuck/check", body)
    assert first["stuck"] and first["no_match"] and first["playbooks"] == []
    approve(client)
    database.write_query("""INSERT INTO toolbox(id,category,name,failure_modes,workarounds)
                          VALUES ('sqlite','db','SQLite','[{"error":"SQLITE_BUSY"}]','["Release lock"]')""")
    for nid, text, tags in [
        ("good", "SQLITE_BUSY", "[]"),
        ("unrelated", "Network timeout", '["failed-path"]'),
        ("old", "SQLITE_BUSY", "[]"),
        ("hidden", "SQLITE_BUSY", "[]"),
        ("lesson", "sqlite_busy retry", '["failed-path"]'),
    ]:
        database.write_query(
            """INSERT INTO notes(id,title,body,tags,created_at,updated_at)
                              VALUES (?, 'Help', ?, ?, datetime('now'),datetime('now'))""",
            (nid, text, tags),
        )
        if nid != "lesson":
            database.write_query("INSERT INTO chunks(note_id,body) VALUES (?,?)", (nid, text))
    database.write_query("UPDATE notes SET retracted_at='2025-01-01' WHERE id='hidden'")
    database.write_query("UPDATE notes SET valid_until='2020-01-01' WHERE id='old'")
    result = post(client, "/stuck/check", body)
    assert result["signature"] == "repeated_failure" and not result["no_match"]
    assert result["playbooks"][0]["slug"] == "fix-lock"
    assert result["workarounds"][0]["workarounds"] == ["Release lock"]
    # Fast path: an approved playbook hit skips the note scan entirely.
    # Note-rescue relevance without a playbook is covered before approval
    # in test_cluster_and_recovery.py.
    assert result["notes"] == []
    rows = client.get("/stuck/recent?session_id=s&limit=1").json()
    assert (
        len(rows) == 1 and rows[0]["rescued"] and rows[0]["matched_playbook_slugs"] == ["fix-lock"]
    )
    assert client.get("/stuck/recent?session_id=other").json() == []
    ledger = database.read_query(
        "SELECT * FROM recall_ledger WHERE trigger_kind='stuck_rescue' ORDER BY id"
    )
    # result_count 2 = 1 playbook + 1 workaround; notes skipped on playbook hit.
    assert len(ledger) == 2 and ledger[0]["no_match"] and ledger[1]["result_count"] == 2
    assert ledger[1]["caller_source"] == "codex" and ledger[1]["id"] == result["recall_event_id"]
    database.write_query("DROP TABLE stuck_events")
    database.write_query("DROP TABLE recall_ledger")
    assert post(client, "/stuck/check", body)["playbooks"]


def test_hook_syntax():
    subprocess.run(["node", "--check", HOOK], check=True)


@pytest.fixture
def hook(tmp_path):
    calls = []
    reply = {"stuck": True, "no_match": False, "playbooks": [BOOK]}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(
                (self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            )
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def run(data):
            env = {
                **os.environ,
                "NEURAL_VAULT_STUCK_STATE_DIR": str(tmp_path),
                "VAULT_API_URL": f"http://127.0.0.1:{server.server_port}/",
                "VAULT_API_TOKEN": "",
                "BRAIN_API_TOKEN": "",
            }
            result = subprocess.run(
                ["node", HOOK],
                input=json.dumps(data),
                text=True,
                env=env,
                timeout=6,
                capture_output=True,
                check=True,
            )
            assert not result.stderr
            return result.stdout

        try:
            yield run, calls, reply
        finally:
            server.shutdown()
            thread.join()


def test_hook_bounded_state_and_quiet_misses(hook, tmp_path):
    run, calls, reply = hook
    for e in NORMAL + NORMAL[:2]:
        assert not run(e | {"session_id": "healthy"})
    window = json.loads((tmp_path / "stuck-window-healthy.json").read_text())
    assert len(window) == 12 and window[0]["target"] == "2.py"
    failure = {
        "session_id": "failed",
        "tool_name": "Bash",
        "tool_input": {"command": "pytest --secret"},
        "tool_response": {"exit_code": 1, "stderr": "SQLITE_BUSY\nprivate output"},
    }
    assert not run(failure)
    assert not calls
    reply["no_match"] = True
    assert not run(failure)
    assert len(calls) == 1 and calls[0][0] == "/stuck/check"
    payload = calls[0][1]
    assert len(payload["events"]) == 2 and payload["session_id"] == "failed"
    assert "secret" not in str(payload) and "private output" not in str(payload)
    assert stuck.detect_stuck_pattern(payload["events"])["signature"] == "repeated_failure"
    reply["no_match"] = False
    assert "fix-lock" in run(failure)
    reply["stuck"] = False
    assert not run(failure)


@pytest.mark.parametrize("events", [THRASH, LOOP, DIFFERENT])
def test_hook_threshold_matches_server(hook, events):
    run, calls, _ = hook
    for event in events[:-1]:
        assert not run(event | {"session_id": "tools"})
    assert not calls
    assert "Clear lock" in run(events[-1] | {"session_id": "tools"})
    assert len(calls) == 1
    assert stuck.detect_stuck_pattern(calls[0][1]["events"])["stuck"]


def test_ranking_and_empty_regex(client):
    for slug, pattern in (("weak", ".*"), ("strong", "SQLITE_BUSY")):
        post(client, "/playbooks/", BOOK | {"slug": slug, "trigger_regex": pattern})
        post(client, f"/playbooks/{slug}/approve", {"approved_by": "Owner"})
    result = post(client, "/playbooks/match", {"query": "deadlock SQLITE_BUSY", "limit": 1})
    assert [item["slug"] for item in result["matches"]] == ["strong"]
    assert post(client, "/playbooks/match", {"query": "something unrelated"})["no_match"]


def test_generic_errors_do_not_surface_unrelated_rescue(client):
    database.write_query("""INSERT INTO toolbox(id,category,name,failure_modes,workarounds)
                          VALUES ('foo','db','Foo','["connection refused"]','["Restart service"]')""")
    for error in ("error: command failed", "connection reset"):
        body = {"session_id": "s", "events": [FAIL | {"error_sig": error}] * 2}
        assert post(client, "/stuck/check", body)["no_match"]


def test_hook_fails_open_and_isolates_session_paths(tmp_path):
    env = {
        **os.environ,
        "NEURAL_VAULT_STUCK_STATE_DIR": str(tmp_path),
        "VAULT_API_URL": "http://127.0.0.1:1",
        "VAULT_API_TOKEN": "",
        "BRAIN_API_TOKEN": "",
    }
    event = json.dumps(
        {"session_id": "../unsafe", "tool_name": "Bash", "tool_output": "Error: SQLITE_BUSY"}
    )
    for raw in ("not json", event, event):
        proc = subprocess.run(
            ["node", HOOK],
            input=raw,
            env=env,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        assert not proc.stdout and not proc.stderr
    (window,) = tmp_path.glob("stuck-window-*.json")
    assert stuck.detect_stuck_pattern(json.loads(window.read_text()))["stuck"]
