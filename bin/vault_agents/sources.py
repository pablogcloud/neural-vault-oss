"""Read selected local clients' public metadata. Never read auth files, logs or prompts."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

from .catalog import fetch
from .profile import LABEL, MAX_BYTES, MODEL, instant, number, read_json, safe

# Presence is a hint for the wizard, never proof of a plan or an entitlement.
CLIENTS = {
    "claude": (".claude.json", "claude"),
    "codex": (".codex/config.toml", "codex"),
    "cursor": (".cursor", "cursor-agent"),
    "gemini": (".gemini", "gemini"),
    "opencode": (".config/opencode", "opencode"),
    "copilot": (".copilot", "copilot"),
    "ollama": (".ollama", "ollama"),
    "antigravity": (".gemini/antigravity", "antigravity"),
}
PROBES = {
    "codex": "Codex app-server (account, models and limits)",
    "claude": "claude auth status (sign-in and plan hint)",
    "opencode": "opencode models (catalog, may include models outside your plan)",
    "ollama": "Ollama on the local loopback interface (installed models)",
}


def _cache_dir():
    return Path(os.environ.get("USAGE_T3_CACHE_DIR", "~/.t3/caches")).expanduser()


def discover():
    clients = [key for key, (relative, binary) in CLIENTS.items()
               if (Path.home() / relative).exists() or shutil.which(binary)]
    caches = sorted(p.stem for p in _cache_dir().glob("*.json")
                    if safe(p.stem) and p.is_file() and not p.is_symlink())
    return clients, caches


def _models(names):
    return [{"id": mid} for mid in sorted({n for n in names if safe(n, MODEL)})]


def _usage(at, windows):
    stamp = instant(at)
    if not isinstance(windows, list) or len(windows) > 64:
        raise ValueError("Invalid usage windows.")
    result = []
    for item in windows:
        if not isinstance(item, dict) or not number(item.get("usedPercent"), 0, 100):
            raise ValueError("Invalid quota reading.")
        row = {"usedPercent": item["usedPercent"]}
        reset = item.get("resetsAt")
        if reset is not None:
            if number(reset, 1, 253402300799):
                reset = datetime.fromtimestamp(reset, timezone.utc).isoformat()
            row["resetsAt"] = instant(reset).isoformat()
        minutes = item.get("windowDurationMins")
        if number(minutes, 1, 1e7):
            row["windowDurationMins"] = minutes
        result.append(row)
    return {"observedAt": stamp.isoformat(), "windows": result}


def read_t3(provider, meter_ids=(), *, list_meters=False):
    if not safe(provider):
        raise ValueError("Invalid provider.")
    data = read_json(_cache_dir() / (provider + ".json"))
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise ValueError("No T3 model catalog.")
    models = _models(m.get("slug") for m in data["models"]
                     if isinstance(m, dict) and m.get("available") is not False and not m.get("hidden"))
    limits = data.get("usageLimits") or {}
    if not models or not isinstance(limits, dict) or data.get("authenticated") is False:
        raise ValueError("No active model catalog. Check the provider in T3.")
    info = {"provider": provider, "source": "t3", "models": models}
    label = limits.get("planType") or data.get("planType")
    if safe(label, LABEL):
        info["plan"] = label
    if limits.get("unavailable"):
        reason = limits["unavailable"].get("reason")
        # A provider can advertise models without a machine-readable quota.
        if reason not in ("unsupported", "unavailable_for_provider", "no_usage_data"):
            info["available"] = False
    elif limits.get("windows") and not any(limits.get(k) for k in ("stale", "future", "invalid", "estimate")):
        windows = limits["windows"]
        ids = [w.get("id") for w in windows]
        if meter_ids:
            if not set(meter_ids).issubset(ids):
                raise ValueError("Previously linked quota windows are missing.")
            windows = [w for w in windows if w["id"] in meter_ids]
        elif list_meters and all(safe(i, MODEL) for i in ids) and len(set(ids)) > 1:
            info["_meters"] = ids
        info.update(_usage(limits.get("checkedAt"), windows))
    elif meter_ids:
        raise ValueError("No readings for the linked quota windows.")
    return info


def apply_usage(profile, path):
    """Support JSON output from the agent-config usage reader. Match only exact pool IDs."""
    data = read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("pools"), dict):
        raise ValueError("Expected an object named pools.")
    matched = 0
    for plan in profile["plans"]:
        pool = data["pools"].get(plan["id"])
        if pool is None:
            continue
        if (not isinstance(pool, dict) or pool.get("source") != "authoritative"
                or any(pool.get(k) for k in ("estimate", "stale", "malformed", "invalid", "future"))
                or pool.get("provider") not in (None, plan["id"], plan["provider"])):
            raise ValueError("Use authoritative readings only.")
        windows = []
        for key in ("five", "week", "weekOpus"):
            head = pool.get(key)
            if head is None:
                continue
            if not isinstance(head, dict) or not isinstance(head.get("others", []), list):
                raise ValueError("Invalid usage data.")
            for row in [head, *head.get("others", [])]:
                if not isinstance(row, dict):
                    raise ValueError("Invalid usage data.")
                windows.append({"usedPercent": row.get("pct"), "resetsAt": row.get("resetAt"),
                                "windowDurationMins": row.get("windowMins")})
        if not windows:
            raise ValueError("No authoritative windows for this plan.")
        reading = _usage(pool.get("observedAt"), windows)
        if plan.get("observedAt") and instant(reading["observedAt"]) < instant(plan["observedAt"]):
            raise ValueError("An older usage reading cannot replace a newer one.")
        plan.update(reading)
        matched += 1
    if not matched:
        raise ValueError("No pool IDs match linked plan IDs.")


def _client_binary(name):
    # Windows resolves npm .cmd wrappers through PATHEXT only during discovery.
    # Pass the absolute path and fixed arguments. No user input goes to a shell.
    binary = shutil.which(name)
    if not binary:
        raise ValueError("The selected client is not installed.")
    return str(Path(binary).absolute())


def _codex(cwd):
    """Read only the documented app-server metadata RPCs. No threads or inference."""
    proc = subprocess.Popen([_client_binary("codex"), "app-server"], cwd=cwd, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    def stop():
        # Signal EOF to the actual server first. Killing only a Windows
        # wrapper can orphan its child and keep the scratch directory locked.
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)

    timer = threading.Timer(20, stop)
    timer.start()
    sequence = 0

    def send(message):
        proc.stdin.write(json.dumps(message).encode() + b"\n")
        proc.stdin.flush()

    def rpc(method, params):
        nonlocal sequence
        sequence += 1
        send({"id": sequence, "method": method, "params": params})
        while True:
            line = proc.stdout.readline(MAX_BYTES)
            if not line or len(line) >= MAX_BYTES:
                raise ValueError("Codex did not reply.")
            msg = json.loads(line)
            if msg.get("id") == sequence:
                return msg.get("result") or {}

    try:
        rpc("initialize", {"clientInfo": {"name": "neural_vault", "title": "Neural Vault", "version": "1"}})
        send({"method": "initialized", "params": {}})
        account = rpc("account/read", {"refreshToken": False}).get("account") or {}
        if account.get("type") not in ("chatgpt", "apiKey"):
            raise ValueError("Sign in with the provider first.")
        info = {"billing": "api" if account["type"] == "apiKey" else "subscription"}
        if safe(account.get("planType"), LABEL):
            info["plan"] = account["planType"]
        names, cursor = [], None
        for _ in range(32):
            page = rpc("model/list", {"limit": 100, "cursor": cursor})
            if "data" not in page:
                raise ValueError("No Codex model list.")
            names.extend(m.get("model") or m.get("id") for m in page["data"] if not m.get("hidden"))
            cursor = page.get("nextCursor")
            if not cursor:
                break
        if cursor:
            raise ValueError("Too many model pages.")
        info["models"] = _models(names)
        limits = rpc("account/rateLimits/read", {}).get("rateLimits") or {}
        windows = [limits[k] for k in ("primary", "secondary") if limits.get(k)]
        if windows:
            info.update(_usage(datetime.now(timezone.utc).isoformat(), windows))
        return info
    finally:
        timer.cancel()
        timer.join()
        stop()
        proc.stdout.close()


def probe(source):
    if source not in PROBES:
        raise ValueError("Unknown source.")
    info = {"provider": source, "source": source, "models": []}
    with tempfile.TemporaryDirectory() as cwd:
        if source == "codex":
            info.update(_codex(cwd))
        elif source == "ollama":
            data = fetch("http://127.0.0.1:11434/api/tags")
            info.update(billing="local", models=_models(m.get("name") for m in data["models"]
                                                       if not m.get("remote_host")))
        else:
            args = [_client_binary(source), *(["auth", "status"] if source == "claude" else ["models"])]
            output = subprocess.check_output(args, timeout=20, cwd=cwd, stderr=subprocess.DEVNULL)
            if len(output) > MAX_BYTES:
                raise ValueError("Client output too large.")
            if source == "opencode":
                info["models"] = _models(output.decode().splitlines())
            else:
                data = json.loads(output)
                if not data.get("loggedIn"):
                    raise ValueError("Sign in with the provider first.")
                if safe(data.get("subscriptionType"), LABEL):
                    info["plan"] = data["subscriptionType"]
                if data.get("authMethod") in ("api_key", "api_key_helper"):
                    info["billing"] = "api"
    return info


PROBE_ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError)


def refresh(plan, *, native=False):
    """A new catalog can withdraw access. Never opt a user into a new model on refresh."""
    source = plan.get("source", "manual")
    if source != "t3" and not (native and source in PROBES):
        return
    try:
        data = read_t3(plan["provider"], plan.get("meterIds", ())) if source == "t3" else probe(source)
    except PROBE_ERRORS:
        plan["available"] = False
        return
    # Switching between a subscription and pay-as-you-go changes the price
    # basis. Never apply a previous account's economics to a different tier.
    if any(plan.get(saved) and plan[saved] != data.get(key) for saved, key in
           (("detectedBilling", "billing"), ("detectedPlan", "plan"))):
        plan["available"] = False
        return
    plan["available"] = data.get("available", True)
    if source != "claude":
        names = {m["id"] for m in data["models"]}
        for m in plan["models"]:
            m["available"] = m["id"] in names
    if data.get("observedAt") and (not plan.get("observedAt")
                                  or instant(data["observedAt"]) >= instant(plan["observedAt"])):
        plan.update(observedAt=data["observedAt"], windows=data["windows"])
