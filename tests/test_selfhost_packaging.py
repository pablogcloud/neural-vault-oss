"""Self-host package (selfhost/), router bridge and MCP config generator."""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SELFHOST = ROOT / "selfhost"
BRIDGE = SELFHOST / "router-bridge"
ADAPTER = BRIDGE / "router_adapter.mjs"
GENERATOR = BRIDGE / "generate-mcp-config.mjs"
COMPOSE = SELFHOST / "docker-compose.selfhost.yml"
CLIENTS = ["claude", "codex", "cursor", "gemini", "opencode", "t3"]
SECRET_KEYS = ["NEURAL_VAULT_API_TOKEN", "NEURAL_VAULT_MCP_PATH_SECRET"]
TOKEN = "test-token-0123456789abcdef0123456789abcdef"

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def _posix_shell():
    """bash for the .sh tests. On Windows use Git Bash, never the WSL launcher."""
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    roots = [Path(git).parents[1]] if git else []
    roots.append(Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git")
    for root in roots:
        candidate = root / "bin" / "bash.exe"
        if candidate.exists():
            return str(candidate)
    return None


BASH = _posix_shell()
needs_bash = pytest.mark.skipif(BASH is None, reason="bash is not installed")
POWERSHELL = shutil.which("powershell" if os.name == "nt" else "pwsh")


def _compose():
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


def _package_files():
    """Shipped files. A local .env or data folder is not part of the package."""
    for path in SELFHOST.rglob("*"):
        relative = path.relative_to(SELFHOST)
        if path.is_file() and relative.parts[0] != "data" and relative.name != ".env":
            yield path


# --- Compose, env and proxy -------------------------------------------------


def test_compose_brain_service():
    brain = _compose()["services"]["brain"]
    assert brain["build"] == {"context": "..", "dockerfile": "brain/Dockerfile"}
    assert (SELFHOST / brain["build"]["context"] / brain["build"]["dockerfile"]).is_file()
    assert brain["volumes"] == ["${NEURAL_VAULT_DATA_DIR:-./data}:/data/vault"]
    # The services have no authentication, so the default bind is loopback.
    assert brain["ports"] == [
        "${NEURAL_VAULT_BIND_ADDR:-127.0.0.1}:${NEURAL_VAULT_API_PORT:-8100}:8100",
        "${NEURAL_VAULT_BIND_ADDR:-127.0.0.1}:${NEURAL_VAULT_MCP_PORT:-3334}:3334",
    ]
    env = brain["environment"]
    assert env["VAULT_DIR"] == "/data/vault"
    assert env["TIER_WORKER_DRY_RUN"] == "${TIER_WORKER_DRY_RUN:-1}"
    assert {"SEARCH_MIN_VEC_SIM", "SEARCH_MIN_BM25_SCORE"} <= set(env)
    assert env["VAULT_API_TOKEN"].startswith("${NEURAL_VAULT_API_TOKEN:?")
    assert "http://localhost:8100/health" in brain["healthcheck"]["test"]
    assert "container_name" not in brain


def test_compose_tls_profile():
    services = _compose()["services"]
    assert "profiles" not in services["brain"]
    caddy = services["caddy"]
    assert caddy["profiles"] == ["tls"]
    for key in SECRET_KEYS:
        assert caddy["environment"][key].startswith("${%s:?" % key)
    assert "./Caddyfile.selfhost:/etc/caddy/Caddyfile:ro" in caddy["volumes"]


def test_every_compose_variable_is_documented():
    text = COMPOSE.read_text(encoding="utf-8")
    used = set(re.findall(r"(?<!\$)\$\{([A-Z0-9_]+)", text))
    used |= {"SEARCH_MIN_VEC_SIM", "SEARCH_MIN_BM25_SCORE"}
    example = (SELFHOST / ".env.example").read_text(encoding="utf-8")
    guide = (ROOT / "docs" / "self-hosting.md").read_text(encoding="utf-8")
    for name in used:
        assert re.search(rf"^(# )?{name}=", example, re.M), f"{name} missing in .env.example"
        assert f"`{name}`" in guide, f"{name} missing in docs/self-hosting.md"


def test_env_example_has_placeholders_only():
    text = (SELFHOST / ".env.example").read_text(encoding="utf-8")
    for key in SECRET_KEYS:
        assert re.search(rf"^{key}=CHANGE_ME_[A-Z_]+$", text, re.M)


def test_caddyfile_takes_every_secret_from_the_environment():
    text = (SELFHOST / "Caddyfile.selfhost").read_text(encoding="utf-8")
    assert text.count("{") == text.count("}")
    for name in ["NEURAL_VAULT_DOMAIN", *SECRET_KEYS]:
        assert "{$%s}" % name in text
    matchers = re.findall(r'header Authorization "Bearer ([^"\n]*)"', text)
    assert matchers == ["{$NEURAL_VAULT_API_TOKEN}"] * 2
    # Fail closed: the last handler rejects, and /health is the only open path.
    assert text.rindex('respond "Unauthorized" 401') > text.rindex("reverse_proxy")


def _run_guard(service, env):
    script = _compose()["services"][service]["command"][2].replace("$$", "$")
    script = script.replace(
        "exec caddy run --config /etc/caddy/Caddyfile --adapter caddyfile", "echo STARTED"
    )
    script = re.sub(r"tr -d .*\n\s*exec sh /tmp/entrypoint\.sh", "echo STARTED", script)
    assert "echo STARTED" in script
    return subprocess.run(
        [BASH, "-c", script], env={**os.environ, **env}, capture_output=True, text=True, timeout=30
    )


@needs_bash
@pytest.mark.parametrize(
    "bad", ["", "CHANGE_ME_API_TOKEN" + "x" * 40, "a" * 31, "a" * 40 + "*", "a" * 20 + " " + "a" * 20]
)
def test_caddy_guard_refuses_unsafe_secrets(bad):
    good = "a" * 64
    for env in (
        {"NEURAL_VAULT_API_TOKEN": bad, "NEURAL_VAULT_MCP_PATH_SECRET": good},
        {"NEURAL_VAULT_API_TOKEN": good, "NEURAL_VAULT_MCP_PATH_SECRET": bad},
    ):
        result = _run_guard("caddy", env)
        assert result.returncode != 0 and "STARTED" not in result.stdout


@needs_bash
def test_guards_accept_generated_secrets_and_brain_refuses_placeholder():
    good = {"NEURAL_VAULT_API_TOKEN": "a" * 64, "NEURAL_VAULT_MCP_PATH_SECRET": "b" * 64}
    assert "STARTED" in _run_guard("caddy", good).stdout
    assert "STARTED" in _run_guard("brain", {"INGEST_CLASSIFIED_TOKEN": "a" * 64}).stdout
    refused = _run_guard("brain", {"INGEST_CLASSIFIED_TOKEN": "CHANGE_ME_API_TOKEN"})
    assert refused.returncode == 1 and "STARTED" not in refused.stdout


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not installed")
def test_docker_compose_config_is_valid():
    env = {**os.environ, **{key: "a" * 64 for key in SECRET_KEYS}}
    result = subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE), "--profile", "tls", "config", "--quiet"],
        env=env, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr


# --- Zero-leak scan ----------------------------------------------------------

# Publishers can add their own brand, host and account names without shipping
# the values in the test source. The whole-tree check uses the same list.
FORBIDDEN = [
    *(re.escape(term.strip()) for term in os.environ.get("VAULT_RELEASE_DENY", "").split(",") if term.strip()),
    r"duckdns|/root/[\w-]+|sslip\.io|\bbu:[a-z]{3}\b",
    r"\$2[aby]\$\d\d\$",  # password hash
    r"BEGIN [A-Z ]*PRIVATE KEY",
    r"\b(sk|ghp|gho|cvk)[-_][A-Za-z0-9_-]{16,}",
    r"\b[0-9a-f]{40,}\b",  # generated secret
    r"[\w.+-]+@(?!example\.(com|org))[\w-]+\.[a-z]{2,}",  # email address
    r"\b(?!127\.0\.0\.1\b|0\.0\.0\.0\b)(\d{1,3}\.){3}\d{1,3}\b",  # IP address
]


def test_selfhost_package_has_no_private_data():
    files = list(_package_files())
    assert len(files) >= 9
    leaks = []
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            leaks += [
                f"{path.relative_to(ROOT)}:{number}: matched a restricted pattern"
                for pattern in FORBIDDEN
                if re.search(pattern, line, re.I)
            ]
    assert leaks == []


# --- Installers --------------------------------------------------------------


def _package_copy(tmp_path):
    target = tmp_path / "with space" / "selfhost"
    shutil.copytree(SELFHOST, target, ignore=shutil.ignore_patterns(".env", "data"))
    # A Windows checkout can have CRLF. The repository content is LF.
    script = target / "install.sh"
    script.write_bytes(script.read_bytes().replace(b"\r\n", b"\n"))
    return target


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("NEURAL_VAULT_")}
    env.pop("PSModulePath", None)
    return {**env, **extra}


def _run_sh(folder, *args, **env):
    return subprocess.run(
        [BASH, (folder / "install.sh").as_posix(), *args],
        env=_clean_env(**env), capture_output=True, text=True, timeout=60,
    )


def _run_ps(folder, *args, **env):
    return subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
         "-File", str(folder / "install.ps1"), *args],
        env=_clean_env(**env), capture_output=True, text=True, timeout=120,
    )


def _env_values(path):
    pairs = (line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines()
             if "=" in line and not line.startswith("#"))
    return dict(pairs)


INSTALLERS = [
    pytest.param(_run_sh, "--dry-run", "--skip-docker-check", marks=needs_bash, id="sh"),
    pytest.param(
        _run_ps, "-DryRun", "-SkipDockerCheck", id="ps1",
        marks=pytest.mark.skipif(POWERSHELL is None, reason="PowerShell is not installed"),
    ),
]


@needs_bash
@pytest.mark.parametrize("flags", [["-n"], ["--posix", "-n"]])
def test_install_sh_syntax(tmp_path, flags):
    script = _package_copy(tmp_path) / "install.sh"
    result = subprocess.run([BASH, *flags, script.as_posix()], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("run, dry, skip", INSTALLERS)
def test_installer_dry_run_changes_nothing(tmp_path, run, dry, skip):
    folder = _package_copy(tmp_path)
    before = sorted(folder.rglob("*"))
    result = run(folder, dry)
    assert result.returncode == 0, result.stderr
    assert sorted(folder.rglob("*")) == before
    for expected in ("docker compose", "generate-mcp-config.mjs", "--client claude"):
        assert expected in result.stdout


@pytest.mark.parametrize("run, dry, skip", INSTALLERS)
def test_installer_creates_secrets_once(tmp_path, run, dry, skip):
    folder = _package_copy(tmp_path)
    result = run(folder, skip)
    assert result.returncode == 0, result.stderr
    env_file = folder / ".env"
    first = env_file.read_bytes()
    assert not first.startswith(b"\xef\xbb\xbf")
    values = _env_values(env_file)
    for key in SECRET_KEYS:
        assert re.fullmatch(r"[0-9a-f]{64}", values[key])
        assert values[key] not in result.stdout + result.stderr
    assert values[SECRET_KEYS[0]] != values[SECRET_KEYS[1]]
    assert (folder / "data").is_dir()

    again = run(folder, skip)
    assert again.returncode == 0, again.stderr
    assert env_file.read_bytes() == first


@pytest.mark.parametrize("run, dry, skip", INSTALLERS)
def test_installer_keeps_own_secret_and_checks_data_dir(tmp_path, run, dry, skip):
    folder = _package_copy(tmp_path)
    (folder / ".env").write_text(f"NEURAL_VAULT_API_TOKEN={TOKEN}\n", encoding="utf-8")
    result = run(folder, skip, NEURAL_VAULT_DATA_DIR="vault-data")
    assert result.returncode == 0, result.stderr
    values = _env_values(folder / ".env")
    assert values["NEURAL_VAULT_API_TOKEN"] == TOKEN
    assert re.fullmatch(r"[0-9a-f]{64}", values["NEURAL_VAULT_MCP_PATH_SECRET"])
    assert not (folder / "data").exists()
    # Compose would read a bare name as an undeclared volume.
    assert run(folder, skip, NEURAL_VAULT_DATA_DIR="mydata").returncode != 0


# --- Manifest and Node syntax ------------------------------------------------


@needs_node
@pytest.mark.parametrize("script", [ADAPTER, GENERATOR], ids=lambda p: p.name)
def test_node_syntax(script):
    result = subprocess.run([NODE, "--check", str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@needs_node
def test_manifest_matches_adapter_and_api_routes():
    manifest = json.loads((BRIDGE / "vault-router-manifest.json").read_text(encoding="utf-8"))
    routes = {(c["method"], c["path"]) for c in manifest["capabilities"]}
    assert {path for _, path in routes} == {
        "/search/v2", "/playbooks/match", "/outcomes/report", "/ledger/session/{id}",
        "/ledger/roi", "/stuck/check", "/freshness/refresh-queue", "/health",
    }
    assert manifest["fail_open"]["enabled"] is True

    program = (f"import {{ DEFAULT_TIMEOUTS_MS }} from {json.dumps(ADAPTER.as_uri())};"
               "console.log(JSON.stringify(DEFAULT_TIMEOUTS_MS));")
    result = subprocess.run(
        [NODE, "--input-type=module", "-e", program], capture_output=True, text=True, timeout=30
    )
    adapter_timeouts = json.loads(result.stdout)
    documented = manifest["defaults"]["timeout_ms"]
    assert {k: documented[k] for k in adapter_timeouts} == adapter_timeouts

    from brain.api import freshness, ledger, outcomes, playbooks, search, stuck

    real = {("GET", "/health")}
    assert '@app.get("/health")' in (ROOT / "brain" / "main.py").read_text(encoding="utf-8")
    for module in (freshness, ledger, outcomes, playbooks, search, stuck):
        for route in module.router.routes:
            path = re.sub(r"\{[^}]+\}", "{id}", route.path)
            real |= {(method, path) for method in route.methods}
    assert routes <= real, routes - real


# --- Router adapter against a mock vault -------------------------------------


class MockVault:
    """HTTP server with one scripted reply per path. Records every request."""

    def __init__(self):
        self.replies: dict[str, dict] = {}
        self.requests: list[dict] = []
        vault = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _serve(self):
                raw = self.rfile.read(int(self.headers.get("content-length") or 0))
                vault.requests.append({
                    "method": self.command,
                    "path": self.path,
                    "authorization": self.headers.get("authorization"),
                    "body": json.loads(raw) if raw else None,
                })
                reply = vault.replies.get(self.path, {"status": 404})
                try:
                    if "barrier" in reply:
                        reply["barrier"].wait()
                    time.sleep(reply.get("delay", 0))
                    payload = reply.get("raw", json.dumps(reply.get("body", {})).encode())
                    self.send_response(reply.get("status", 200))
                    for name, value in reply.get("headers", {}).items():
                        self.send_header(name, value)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except (OSError, threading.BrokenBarrierError):
                    self.close_connection = True

            do_GET = do_POST = _serve

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def mock_vault():
    server = MockVault()
    yield server
    server.close()


def adapter(function, options):
    """Call one adapter function in Node and return its result."""
    program = (
        f"import * as api from {json.dumps(ADAPTER.as_uri())};"
        f"const result = await api[{json.dumps(function)}]({json.dumps(options)});"
        "console.log(JSON.stringify(result));"
    )
    result = subprocess.run(
        [NODE, "--input-type=module", "-e", program],
        capture_output=True, text=True, encoding="utf-8", timeout=30,
    )
    # A non-zero exit means the function threw, which breaks the contract.
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


NOTE = {"note_id": "n1", "title": "Pool fix", "category": "db", "score": 0.9,
        "snippet": "x" * 900, "refresh_required": True, "freshness_band": "stale"}
BOOK = {"slug": "fix-lock", "title": "Clear lock", "status": "approved", "score": 3,
        "steps": ["Inspect"], "checks": ["SELECT 1"], "refresh_required": False}
SEARCH_OK = {"results": [NOTE], "no_match": False, "recall_event_id": 7}
MATCH_OK = {"matches": [BOOK], "no_match": False, "recall_event_id": 8}


@needs_node
def test_prime_context_runs_both_calls_in_parallel(mock_vault):
    barrier = threading.Barrier(2, timeout=3)  # breaks if the calls are sequential
    mock_vault.replies = {
        "/search/v2": {"body": SEARCH_OK, "barrier": barrier},
        "/playbooks/match": {"body": MATCH_OK, "barrier": barrier},
    }
    bundle = adapter("primeContext", {
        "baseUrl": mock_vault.url + "/", "token": TOKEN, "query": "database is locked",
        "files": ["db/a.sql"], "sessionId": "s1", "callerSource": "router", "timeoutMs": 5000,
    })
    assert (bundle["ok"], bundle["degraded"], bundle["no_match"]) == (True, False, False)
    assert bundle["playbooks"][0]["slug"] == "fix-lock"
    assert bundle["playbooks"][0]["recall_event_id"] == 8
    assert bundle["notes"][0]["recall_event_id"] == 7
    assert len(bundle["notes"][0]["snippet"]) == 403
    assert bundle["refresh_required"] == [{"item_type": "note", "item_id": "n1", "title": "Pool fix"}]
    assert bundle["recall_event_ids"] == {"search": 7, "playbooks": 8}

    from brain.api.playbooks import MatchRequest
    from brain.models import SearchRequest

    sent = {r["path"]: r for r in mock_vault.requests}
    assert {r["authorization"] for r in mock_vault.requests} == {f"Bearer {TOKEN}"}
    search = SearchRequest.model_validate(sent["/search/v2"]["body"])
    assert (search.session_id, search.caller_source) == ("s1", "router")
    match = MatchRequest.model_validate(sent["/playbooks/match"]["body"])
    assert match.files == ["db/a.sql"] and match.include_drafts is False


@needs_node
def test_prime_context_respects_no_match(mock_vault):
    mock_vault.replies = {
        # A server that says no_match wins over any result it also sends.
        "/search/v2": {"body": {"results": [NOTE], "no_match": True, "no_match_reason": "below_threshold"}},
        "/playbooks/match": {"body": {"matches": [], "no_match": True, "no_match_reason": "none"}},
    }
    bundle = adapter("primeContext", {"baseUrl": mock_vault.url, "query": "unknown thing"})
    assert bundle["no_match"] is True and bundle["degraded"] is False
    assert bundle["notes"] == [] and bundle["playbooks"] == []
    assert "below_threshold" in bundle["no_match_reason"]
    assert mock_vault.requests[0]["authorization"] is None


@needs_node
def test_prime_context_with_files_only_skips_note_search(mock_vault):
    mock_vault.replies = {"/playbooks/match": {"body": MATCH_OK}}
    bundle = adapter("primeContext", {"baseUrl": mock_vault.url, "files": ["db/a.sql"]})
    assert bundle["ok"] and not bundle["degraded"]
    assert [r["path"] for r in mock_vault.requests] == ["/playbooks/match"]


@needs_node
@pytest.mark.parametrize("reply, error", [
    ({"status": 500}, "http_500"),
    ({"status": 401}, "http_401"),
    ({"raw": b"<html>"}, "invalid_json"),
    ({"body": {"unexpected": True}}, "invalid_response"),
    ({"body": MATCH_OK, "delay": 1.5}, "timeout"),
])
def test_prime_context_is_fail_open(mock_vault, reply, error):
    mock_vault.replies = {"/search/v2": {"body": SEARCH_OK}, "/playbooks/match": reply}
    bundle = adapter("primeContext", {"baseUrl": mock_vault.url, "query": "q", "timeoutMs": 700})
    assert bundle["ok"] is True and bundle["degraded"] is True
    assert bundle["no_match"] is False
    assert [e["error"] for e in bundle["errors"]] == [error]
    assert bundle["notes"][0]["note_id"] == "n1"


def _closed_port_url():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{probe.getsockname()[1]}"


@needs_node
def test_every_function_survives_an_unreachable_vault():
    url = _closed_port_url()
    bundle = adapter("primeContext", {"baseUrl": url, "query": "q"})
    assert (bundle["ok"], bundle["degraded"], bundle["no_match"]) == (False, True, False)
    for function, extra in [
        ("reportOutcome", {"itemId": "n1", "helped": True}),
        ("checkStuck", {"sessionId": "s1"}),
        ("getSessionAttribution", {"sessionId": "s1"}),
    ]:
        result = adapter(function, {"baseUrl": url, **extra})
        assert result["ok"] is False and result["degraded"] is True
        assert result["error"].startswith("network") or result["error"] == "timeout"
    assert adapter("primeContext", {"baseUrl": "not a url", "query": "q"})["degraded"] is True


@needs_node
def test_token_is_never_redirected_or_echoed(mock_vault):
    other = MockVault()
    try:
        mock_vault.replies = {"/ledger/session/s1": {
            "status": 307, "headers": {"location": other.url + "/steal"}}}
        result = adapter("getSessionAttribution",
                         {"baseUrl": mock_vault.url, "token": TOKEN, "sessionId": "s1"})
        assert result["degraded"] is True and other.requests == []

        broken = adapter("getSessionAttribution",
                         {"baseUrl": mock_vault.url, "token": "secret\nvalue", "sessionId": "s1"})
        assert broken["degraded"] is True and "secret" not in json.dumps(broken)
    finally:
        other.close()


@needs_node
def test_report_outcome(mock_vault):
    from brain.api.outcomes import OutcomeReport

    mock_vault.replies = {"/outcomes/report": {"body": {"id": 1}}}
    result = adapter("reportOutcome", {
        "baseUrl": mock_vault.url, "token": TOKEN, "itemType": "playbook", "itemId": "fix-lock",
        "helped": False, "agentId": "worker-a", "sessionId": "s1", "recallEventId": 8,
        "reason": "old step", "tokensSavedEst": 0,
    })
    assert result["ok"] is True and result["data"] == {"id": 1}
    report = OutcomeReport.model_validate(mock_vault.requests[0]["body"])
    assert (report.item_type, report.helped, report.agent_id) == ("playbook", False, "worker-a")

    # Wrong input is not sent and is not a vault failure.
    for bad in ({"itemId": "n1", "helped": "false"}, {"helped": True},
                {"itemId": "n1", "helped": True, "itemType": "other"}):
        rejected = adapter("reportOutcome", {"baseUrl": mock_vault.url, **bad})
        assert rejected["ok"] is False and rejected["degraded"] is False
    assert len(mock_vault.requests) == 1


@needs_node
def test_check_stuck_and_session_attribution(mock_vault):
    from brain.api.stuck import StuckCheck

    mock_vault.replies = {
        "/stuck/check": {"body": {"stuck": False, "rescue": None}},
        "/ledger/session/run%201%2Fa": {"body": {"session_id": "run 1/a"}},
    }
    events = [{"toolName": "Bash", "errorSig": "e" * 900, "succeeded": False},
              {"tool_name": "Read", "target": "a.py"}, {"target": "no tool name"}]
    result = adapter("checkStuck", {"baseUrl": mock_vault.url, "sessionId": "s1", "events": events})
    assert result["data"] == {"stuck": False, "rescue": None}
    body = StuckCheck.model_validate(mock_vault.requests[0]["body"])
    assert [(e.tool_name, e.succeeded) for e in body.events] == [("Bash", False), ("Read", True)]
    assert len(body.events[0].error_sig) == 512
    assert adapter("checkStuck", {"baseUrl": mock_vault.url})["error"] == "missing_session_id"

    found = adapter("getSessionAttribution", {"baseUrl": mock_vault.url, "sessionId": "run 1/a"})
    assert found["data"] == {"session_id": "run 1/a"}
    for bad in ("", "..", "."):
        rejected = adapter("getSessionAttribution", {"baseUrl": mock_vault.url, "sessionId": bad})
        assert rejected["error"] == "missing_session_id"
    assert len(mock_vault.requests) == 2


# --- Router adapter against the real API routers ------------------------------


@pytest.fixture
def real_vault(tmp_path, monkeypatch):
    """The real routers on a new database. Embeddings are stubbed (no model)."""
    import uvicorn
    from fastapi import FastAPI

    from brain import database
    from brain.api import ledger, outcomes, playbooks, search, stuck

    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    monkeypatch.setenv("SEARCH_MIN_BM25_SCORE", "-1000")
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "brain.db")
    monkeypatch.setattr(database, "_local", threading.local())
    monkeypatch.setattr(search, "embed", lambda text: [0.0] * 384)
    database.execute_script((ROOT / "brain" / "schema.sql").read_text(encoding="utf-8"))
    database.write_query(
        "INSERT INTO notes (id, title, body, created_at, updated_at) VALUES "
        "('n1', 'Deadlock fix', 'Retry after a deadlock.', '2026-01-01', '2026-01-01')"
    )
    database.write_query(
        "INSERT INTO chunks (note_id, title, body, tags) VALUES "
        "('n1', 'Deadlock fix', 'Retry after a deadlock.', '')"
    )
    app = FastAPI()
    for module in (search, playbooks, outcomes, ledger, stuck):
        app.include_router(module.router)
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started
    yield f"http://127.0.0.1:{listener.getsockname()[1]}"
    server.should_exit = True
    thread.join(timeout=10)
    listener.close()


@needs_node
def test_full_loop_against_real_routers(real_vault):
    import httpx

    book = {"slug": "fix-lock", "title": "Clear lock", "trigger_keywords": ["deadlock"],
            "steps": ["Inspect lock"], "checks": ["SELECT 1"]}
    httpx.post(f"{real_vault}/playbooks/", json=book).raise_for_status()
    httpx.post(f"{real_vault}/playbooks/fix-lock/approve",
               json={"approved_by": "reviewer"}).raise_for_status()

    common = {"baseUrl": real_vault, "sessionId": "s1", "timeoutMs": 10000}
    bundle = adapter("primeContext", {**common, "query": "deadlock", "callerSource": "router"})
    assert bundle["errors"] == []
    assert bundle["playbooks"][0]["steps"] == ["Inspect lock"]
    assert [n["note_id"] for n in bundle["notes"]] == ["n1"]

    report = adapter("reportOutcome", {
        **common, "itemType": "playbook", "itemId": "fix-lock", "helped": True,
        "agentId": "worker-a", "recallEventId": bundle["playbooks"][0]["recall_event_id"],
        "tokensSavedEst": 120,
    })
    assert report["ok"], report

    failure = {"tool_name": "Bash", "target": "run", "succeeded": False, "error_sig": "deadlock"}
    stuck = adapter("checkStuck", {**common, "events": [failure] * 3})
    assert stuck["data"]["stuck"] is True
    assert stuck["data"]["playbooks"][0]["slug"] == "fix-lock"

    session = adapter("getSessionAttribution", common)["data"]
    assert session["summary"]["helped"] == 1
    assert session["summary"]["tokens_saved_est"] == 120
    assert session["summary"]["total_recalls"] >= 3


# --- MCP config generator ----------------------------------------------------


def generate(*args, env_token=None):
    env = {k: v for k, v in os.environ.items() if k != "NEURAL_VAULT_API_TOKEN"}
    if env_token:
        env["NEURAL_VAULT_API_TOKEN"] = env_token
    return subprocess.run(
        [NODE, str(GENERATOR), *args], env=env, capture_output=True, text=True, timeout=30
    )


def _server_entry(client, output):
    if client == "codex":
        entry = tomllib.loads(output)["mcp_servers"]["neural-vault"]
        return entry["url"], entry.get("http_headers")
    data = json.loads(output)
    if client == "opencode":
        entry = data["mcp"]["servers"]["neural-vault"]
        assert entry["type"] == "remote" and entry["oauth"] is False
    elif client == "t3":
        assert data["name"] == "neural-vault"
        entry = data["server"]
    else:
        entry = data["mcpServers"]["neural-vault"]
        if client in ("claude", "gemini"):
            assert entry["type"] == "http"
    return entry["url"], entry.get("headers")


@needs_node
@pytest.mark.parametrize("client", CLIENTS)
def test_generate_mcp_config(client):
    url = "https://vault.example.com/mcp"
    result = generate("--client", client, "--url", url, "--token", TOKEN)
    assert result.returncode == 0, result.stderr
    assert _server_entry(client, result.stdout) == (url, {"Authorization": f"Bearer {TOKEN}"})
    assert TOKEN not in result.stderr and "Put this in:" in result.stderr

    open_config = generate(f"--client={client}", "--url=http://localhost:3334/")
    assert _server_entry(client, open_config.stdout) == ("http://localhost:3334/", None)


@needs_node
def test_generate_mcp_config_token_sources_and_errors():
    from_env = generate("--client", "claude", "--url", "http://vault.example.com/mcp", env_token=TOKEN)
    assert TOKEN in from_env.stdout and "plain HTTP" in from_env.stderr
    for args in (
        ["--client", "vim", "--url", "http://localhost:3334/"],
        ["--client", "constructor", "--url", "http://localhost:3334/"],
        ["--client", "claude"],
        ["--client", "claude", "--url", "ftp://localhost"],
        ["--client", "codex", "--url", "http://localhost", "--name", "a]\n[b"],
        ["--client", "claude", "--url", "http://localhost", "--token", "a b"],
        ["--client", "claude", "--url", "http://localhost", "--token"],
        [TOKEN],
    ):
        result = generate(*args)
        assert result.returncode == 2 and result.stdout == "", args
        assert TOKEN not in result.stderr
