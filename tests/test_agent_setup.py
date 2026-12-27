"""Public workstation setup, agent-config interchange, and real executable entry points."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bin"))
from vault_agents import catalog, profile, sources, wizard  # noqa: E402


@pytest.fixture
def private(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith(("NEURAL_VAULT_", "VAULT_", "USAGE_T3_", "BRAIN_")):
            monkeypatch.delenv(key)
    for key in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(key, str(tmp_path))
    return tmp_path


def run(*args, input="", code=0):
    result = subprocess.run([sys.executable, "-B", str(ROOT / "bin/vault"), "config", *args],
                            input=input, text=True, capture_output=True, timeout=20)
    assert result.returncode == code, result.stdout + result.stderr
    return result


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return str(path)


def inventory():
    return {"version": 1, "plans": [{
        "id": "studio", "provider": "editor", "plan": "Plus", "billing": "subscription",
        "monthly": 24, "tasksPerMonth": 300, "models": [{"id": "demo-1.0", "effort": "medium"}],
    }]}


def test_empty_profile_no_defaults_no_redirected_prompts(private):
    assert not json.loads(run("report", "--json").stdout)["plans"]
    assert json.loads(run("route", "--task", "normal", "--json", code=3).stdout)["winner"] is None
    assert "terminal" in run("setup", input="yes\n", code=2).stderr
    assert not profile.location().exists()


def test_confirm_merge_report_unlink_and_import_numerics_only(private):
    f = write(private / "in.json", inventory())
    data = {"privateNotes": "DO_NOT_COPY", "rows": {
        "demo-1-0/medium": {"index": 62, "codingIndex": 58, "costPerTask": 2.5,
                            "notes": "DO_NOT_COPY", "ownerBarFloor": 2},
        "demo-1-0/high": {"index": 95, "codingIndex": 91},
    }, "swePromo": {"freeThrough": None}, "updatedAt": "2026-12-15"}
    table = write(private / "table.json", data)
    opts = ("setup", "--inventory", f, "--catalog", table, "--json")
    result = run(*opts)
    run(*opts)
    path = profile.location()
    raw = path.read_text()
    assert "DO_NOT_COPY" not in raw + result.stdout and "swePromo" not in raw
    if os.name == "posix":
        assert path.stat().st_mode & 0o077 == 0
    assert len(profile.load()["plans"]) == 1
    pick = json.loads(run("route", "--stdin", "--json", input="review a change").stdout)
    assert pick["task"] == "review"
    assert pick["winner"]["costUsd"] == pytest.approx(.08)
    assert pick["winner"]["basis"] == "agent-config"
    assert pick["winner"]["quality"] == pytest.approx(.35 * 62 + .65 * 58)
    assert json.loads(run("unlink", "studio", "--json").stdout)["plans"] == []


def test_reject_excess_metadata_without_logging_or_destroying_prior(private):
    data = inventory()
    file = write(private / "input.json", data)
    run("setup", "--inventory", file)
    before = profile.location().read_bytes()
    for fields in [{"token": "SECRET_CONTENT"}, {"source": "codex"}, {"id": "bad@example.com"}]:
        data = inventory()
        data["plans"][0].update(fields)
        write(Path(file), data)
        result = run("setup", "--inventory", file, code=2)
        assert "SECRET_CONTENT" not in result.stderr + result.stdout
        assert profile.location().read_bytes() == before


def test_agent_config_usage_reader_and_worst_window(private):
    data = inventory()
    data["plans"][0]["models"][0].update(index=80, codingIndex=80)
    now = datetime.now(timezone.utc)
    usage = {"pools": {"studio": {
        "source": "authoritative", "observedAt": now.isoformat(),
        "five": {"pct": 3, "resetAt": (now+timedelta(hours=2)).isoformat(), "windowMins": 300},
        "week": {"pct": 21, "others": [{"pct": 100, "resetAt": (now+timedelta(days=1)).isoformat()}]},
    }}}
    saved = json.loads(run("setup", "--json", "--inventory", write(private/"inv.json", data),
                           "--usage", write(private/"usage.json", usage)).stdout)
    assert saved["plans"][0]["pressure"] == "exhausted"
    assert saved["routes"]["normal"]["winner"] is None
    usage["pools"]["studio"]["source"] = "unknown"
    run("refresh", "--usage", write(private/"usage.json", usage), code=2)
    assert len(profile.load()["plans"][0]["windows"]) == 3


def test_t3_offer_not_automatic_and_refresh_withdraws_models(private, monkeypatch):
    cache = private / ".t3/caches/editor.json"
    data = {"models": [{"slug": "alpha", "email": "PRIVATE"}, {"slug": "beta"}, {"slug": "hidden", "hidden": True}],
            "usageLimits": {"planType": "Standard", "checkedAt": datetime.now(timezone.utc).isoformat(),
                            "windows": [{"usedPercent": 5, "id": "session"}]}, "token": "PRIVATE"}
    write(cache, data)
    assert sources.discover()[1] == ["editor"]
    assert not profile.load()["plans"]
    monkeypatch.setattr(sys, "stdin", type("Tty", (), {"isatty": lambda self: True})())
    monkeypatch.setattr(sources, "discover", lambda: ([], ["editor"]))
    answers = iter(["y", "y", "1", "", "", "", "20", "100", "y", "1.5", "n", "n", "y"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    table = catalog.Catalog({"alpha": {"index": 85, "codingIndex": 72, "basis": "agent-config"}})
    linked = wizard.enroll({"version": 1, "plans": []}, table)
    assert "PRIVATE" not in json.dumps(linked)
    assert linked["plans"][0]["models"][0]["multiplier"] == 1.5
    profile.save(linked)
    assert json.loads(run("route", "--json", "--task", "normal").stdout)["winner"]["model"] == "alpha"
    data["usageLimits"]["planType"] = "Changed"
    write(cache, data)
    assert "unavailable" in run("route", "--task", "normal", code=3).stdout
    data["usageLimits"]["planType"] = "Standard"
    data["models"] = [{"slug": "beta"}]
    write(cache, data)
    assert "model unavailable" in run("route", "--task", "normal", code=3).stdout
    cache.unlink()
    assert "unavailable" in run("report").stdout


def test_decline_never_reads_provider_or_catalog(private, monkeypatch):
    monkeypatch.setattr(sys, "stdin", type("Tty", (), {"isatty": lambda self: True})())
    monkeypatch.setattr("builtins.input", lambda prompt: "no")
    monkeypatch.setattr(sources, "discover", lambda: pytest.fail("scanned without consent"))
    assert wizard.enroll(profile.load()) is None
    assert not profile.location().exists()


def test_distinct_t3_quota_pools_and_overlapping_windows(private):
    cache = private / ".t3/caches/editor.json"
    data = {"models": [{"slug": "alpha"}], "usageLimits": {
        "checkedAt": datetime.now(timezone.utc).isoformat(),
        "windows": [{"id": "plan-short", "usedPercent": 16},
                    {"id": "plan-week", "usedPercent": 42},
                    {"id": "independent-plan", "usedPercent": 100}]}}
    write(cache, data)
    ids = ["plan-short", "plan-week"]
    reading = sources.read_t3("editor", ids)
    assert [w["usedPercent"] for w in reading["windows"]] == [16, 42]
    assert len(sources.read_t3("editor")["windows"]) == 3
    assert sources.read_t3("editor", list_meters=True)["_meters"] == ids + ["independent-plan"]
    data["usageLimits"]["windows"].pop(1)
    write(cache, data)
    with pytest.raises(ValueError):
        sources.read_t3("editor", ids)


def test_public_metadata_fetched_without_ids_and_ambiguous_names_fail_closed(monkeypatch):
    calls = []

    def fetch(url):
        calls.append(url)
        if url.endswith("models"):
            return [{"id": "lab/alpha-1.2", "pricing": {"inputPerM": 2, "outputPerM": 4}}]
        return [{"modelId": mid, "metric": url.split("=")[1], "value": 1400, "unit": "elo",
                 "observedAt": "2026-12-22"} for mid in ("lab/alpha-1.2", "other/beta", "lab/beta")]

    monkeypatch.setattr(catalog, "fetch", fetch)
    table = catalog.public_catalog()
    assert len(calls) == 3 and not any("alpha" in c for c in calls)
    assert not table.match({"id": "beta"})
    assert table.match({"id": "alpha-1-2"})["index"] == 50
    assert table.match({"id": "lab/alpha-1.2"})["outputPerM"] == 4
    assert not table.match({"id": "alpha-1.3"})


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_bridge_matches_cli_without_network(private):
    plan = inventory()
    plan["plans"][0]["models"][0].update(index=85, codingIndex=83)
    profile.save(plan)
    url = (ROOT / "selfhost/router-bridge/router_adapter.mjs").as_uri()
    js = (f"import {{recommendModel}} from {json.dumps(url)};\n"
          "console.log(JSON.stringify(await recommendModel({description:'review SECRET_MARKER'})));")
    call = subprocess.run(["node", "--input-type=module", "-e", js], timeout=15, capture_output=True, text=True)
    assert call.returncode == 0 and "SECRET_MARKER" not in call.stdout + call.stderr
    expected = json.loads(run("route", "--task", "review", "--json").stdout)
    assert json.loads(call.stdout)["winner"] == expected["winner"]


@pytest.mark.parametrize("shell", ["sh", "powershell"])
def test_offline_installer_keeps_config_and_does_not_enroll(private, shell):
    if shell == "sh" and os.name == "nt":
        pytest.skip("POSIX installer is tested on Linux")
    program = shutil.which(shell) or (shutil.which("pwsh") if shell == "powershell" else None)
    if not program:
        pytest.skip("shell unavailable")
    checkout = private / "checkout with spaces"
    for folder in ("selfhost", "bin"):
        shutil.copytree(ROOT / folder, checkout / folder, ignore=shutil.ignore_patterns(".env", "data", "__pycache__"))
    (checkout / "scripts").mkdir()
    shutil.copy2(ROOT / "scripts/setup_vault.py", checkout / "scripts")
    invalid = ([program, "selfhost/setup.sh", "--no-start", "--viewer", "--tls"] if shell == "sh"
               else [program, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                     "-File", "selfhost/setup.ps1", "-NoStart", "-Viewer", "-Tls"])
    assert subprocess.run(invalid, cwd=checkout, capture_output=True, timeout=15).returncode != 0
    assert not (checkout / "selfhost/.env").exists()
    args = ([program, "selfhost/setup.sh", "--non-interactive", "--review-mode", "--no-start"]
            if shell == "sh" else [program, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
                                    "selfhost/setup.ps1", "-NonInteractive", "-ReviewMode", "-NoStart"])
    first = subprocess.run(args, cwd=checkout, capture_output=True, text=True, timeout=30)
    assert first.returncode == 0, first.stdout + first.stderr
    config = private / ".config/neural-vault/config.env"
    env = (checkout / "selfhost/.env").read_text()
    assert "INGEST_LOOP_ENABLED=1" in env and "INGEST_CLASSIFY_BACKEND=rules" in env
    assert "VAULT_LLM_FALLBACKS=none" in env and "CATEGORIZATION_ENABLED=0" in env
    token = next(line.split("=", 1)[1] for line in env.splitlines() if line.startswith("NEURAL_VAULT_API_TOKEN="))
    assert token in config.read_text() and token not in first.stdout + first.stderr
    assert "VAULT_APPROVAL_MODE=review" in env and "config setup" in first.stdout
    assert "not started" in first.stdout and not profile.location().exists()
    config.write_text("existing remote\n", encoding="utf-8")
    process_env = os.environ.copy()
    if shell == "powershell" and os.name != "nt":
        # PowerShell on Linux may have python3 without the optional python alias.
        tools = private / "python3 only"
        tools.mkdir()
        (tools / "python3").symlink_to(sys.executable)
        process_env["PATH"] = str(tools)
    again = subprocess.run(args, cwd=checkout, env=process_env, capture_output=True, text=True, timeout=30)
    assert again.returncode == 0 and config.read_text() == "existing remote\n"
    assert (checkout / "selfhost/.env").read_text() == env


def test_agent_config_directory_and_explicit_cost_survive_refresh(private):
    cfg = private / "agent-config"
    source = cfg / "data/aa-intelligence.json"
    source.parent.mkdir(parents=True)
    inventory_data = inventory()
    plan = inventory_data["plans"][0]
    plan["billing"] = "api"
    plan["models"][0]["costPerTask"] = .06
    write(source, {"rows": {"demo-1-0/medium": {"index": 65, "codingIndex": 70, "costPerTask": 12}}})
    table = catalog.local_catalog(source)
    assert table.efforts({"id": "demo-1.0"}) == ["medium"]
    run("setup", "--inventory", write(private / "sample.json", inventory_data), "--agent-config", str(cfg))
    write(source, {"rows": {"demo-1-0/medium": {"index": 75, "codingIndex": 76, "costPerTask": 14}}})
    updated = json.loads(run("refresh", "--agent-config", str(cfg), "--json").stdout)
    assert updated["routes"]["normal"]["winner"]["costUsd"] == .06
    assert updated["plans"][0]["models"][0]["index"] == 75


@pytest.mark.parametrize(("derived", "manual"), [
    ("index", "codingIndex"), ("codingIndex", "index"),
    ("inputPerM", "outputPerM"), ("outputPerM", "inputPerM"),
])
def test_refresh_owns_individual_fields(derived, manual):
    m = {"id": "demo"}
    catalog.Catalog({"demo": {derived: 65, "basis": "agent-config"}}).apply(m)
    m.update({manual: 70, "basis": "manual"})
    catalog.Catalog({"demo": {derived: 68, manual: 41, "basis": "agent-config"}}).apply(m, refresh=True)
    assert m[manual] == 70
    assert m[derived] == 68
    assert m["catalogFields"] == [derived]


@pytest.mark.skipif(os.name != "nt", reason="Windows npm command wrappers")
def test_windows_command_wrapper_discovery_probe_and_refresh(private, monkeypatch):
    folder = private / "programs with spaces"
    folder.mkdir()
    (folder / "claude.cmd").write_text('@echo off\necho {"loggedIn":true,"subscriptionType":"plus"}\n')
    (folder / "opencode.cmd").write_text("@echo off\necho demo/alpha\n")
    monkeypatch.setenv("PATH", str(folder))
    assert "claude" in sources.discover()[0]
    plan = sources.probe("claude")
    assert plan["plan"] == "plus"
    sources.refresh(plan, native=True)
    assert plan["available"] is True
    assert sources.probe("opencode")["models"] == [{"id": "demo/alpha"}]


def test_readonly_app_server_metadata_protocol(private, monkeypatch):
    # Respond on stdio as a client would. No provider account or network.
    fake = private / ("fake.py" if os.name == "nt" else "codex")
    if os.name == "nt":
        (private / "codex.cmd").write_text(f'@echo off\n"{sys.executable}" "{fake}" %*\n')
    fake.write_text(f"#!{sys.executable}\n" + """
import sys,json
for line in sys.stdin:
    msg=json.loads(line)
    method=msg['method']
    if method=='initialized': continue
    if method=='initialize': result={}
    elif method=='account/read':
        assert msg['params']['refreshToken'] is False
        result={'account':{'type':'chatgpt','planType':'plus','email':'hidden@example.org'}}
    elif method=='model/list':
        if msg['params']['cursor'] is None:
            result={'data':[{'model':'small'},{'model':'internal','hidden':True}],'nextCursor':'more'}
        else: result={'data':[{'model':'large'}]}
    elif method=='account/rateLimits/read':
        result={'rateLimits':{'primary':{'usedPercent':84,'resetsAt':2000000000,'windowDurationMins':300}}}
    else: sys.exit(1)
    print(json.dumps({'id':msg['id'],'result':result}),flush=True)
""", encoding="utf-8")
    fake.chmod(0o700)
    monkeypatch.setenv("PATH", str(private))
    got = sources.probe("codex")
    assert got["models"] == [{"id": "large"}, {"id": "small"}]
    assert got["plan"] == "plus" and got["windows"][0]["usedPercent"] == 84
    assert "hidden" not in json.dumps(got)


def test_minimal_environment_uses_compose_ports(private):
    (private / "selfhost").mkdir()
    (private / "selfhost/.env").write_text("NEURAL_VAULT_API_TOKEN=example\n")
    shutil.copytree(ROOT / "bin", private / "bin")
    (private / "scripts").mkdir()
    script = private / "scripts/setup_vault.py"
    shutil.copyfile(ROOT / "scripts/setup_vault.py", script)
    result = subprocess.run([sys.executable, str(script), "--no-start", "--non-interactive"],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert "http://127.0.0.1:8100" in result.stdout
    assert "http://127.0.0.1:3334/" in result.stdout


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
@pytest.mark.parametrize("client,contains", [
    ("codex", 'bearer_token_env_var = "VAULT_KEY"'), ("claude", '${VAULT_KEY}'),
    ("cursor", '${env:VAULT_KEY}'), ("gemini", '${VAULT_KEY}'), ("opencode", '{env:VAULT_KEY}'),
])
def test_mcp_env_references_do_not_print_credentials(private, client, contains):
    env = {**os.environ, "NEURAL_VAULT_API_TOKEN": "PRIVATE_SENTINEL"}
    cmd = ["node", str(ROOT / "selfhost/router-bridge/generate-mcp-config.mjs"), "--client", client]
    for opts in (["--token-env", "VAULT_KEY", "--url", "https://vault.example.org/mcp"],
                 ["--no-token", "--url", "http://127.0.0.1:3334/"]):
        got = subprocess.run(cmd + opts, capture_output=True, text=True, env=env, timeout=10)
        assert got.returncode == 0
        assert "PRIVATE_SENTINEL" not in got.stdout + got.stderr
        if "--no-token" in opts:
            assert "Authorization" not in got.stdout and "bearer_token" not in got.stdout
        else:
            assert contains in got.stdout


def test_readme_example_is_runnable_and_local_links_exist(private):
    import re
    guide = ROOT / "docs/agent-router-bundle.md"
    doc = guide.read_text(encoding="utf-8")
    example = json.loads(re.search(r"```json\n(.*?)\n```", doc, re.S)[1])
    out = run("setup", "--inventory", write(private / "example.json", example), "--json")
    assert len(json.loads(out.stdout)["routes"]["normal"]["candidates"]) == 3
    for path in (guide, ROOT / "docs/self-hosting.md", ROOT / "README.md"):
        body = path.read_text(encoding="utf-8")
        for href in re.findall(r"\]\(([^)]+)\)", body):
            if "://" in href or href.startswith("#"):
                continue
            assert (path.parent / href.split("#")[0]).is_file(), (path.name, href)


def test_personal_mcp_uses_service_token_only(monkeypatch):
    import asyncio
    import brain.mcp_server as m

    seen = {}

    class Client:
        def __init__(self, **kwargs):
            assert kwargs["base_url"].startswith("http://127.0.0.1:")
            assert not kwargs["trust_env"]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def get(self, path, **opts):
            seen.update(opts["headers"])
            return self

        def json(self):
            return {"ok": True}

    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    monkeypatch.setenv("VAULT_API_TOKEN", "service-in-test")
    monkeypatch.setattr(m.httpx, "AsyncClient", Client)
    asyncio.run(m._api("GET", "/agent-config/state"))
    assert seen["Authorization"] == "Bearer service-in-test"
