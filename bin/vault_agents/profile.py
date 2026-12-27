"""Strict local schema. Do not serialize client metadata or arbitrary source fields."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile

MAX_BYTES = 4 * 1024 * 1024
BILLING = ("subscription", "api", "local", "free")
SOURCES = ("manual", "t3", "codex", "ollama", "claude", "opencode")
METRICS = ("index", "codingIndex", "inputPerM", "outputPerM", "costPerTask")
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,95}")
MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+:/-]{0,159}")
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9 .+()_-]{0,63}")
SECRET = re.compile(r"(?i)(?:^|[/ ])(?:sk[-_]|gh[pousr]_|github_pat_|xox[baprs]-|bearer |eyJ[A-Za-z0-9_-]{16})|[0-9a-f]{40,}")


def safe(value, pattern=ID):
    return (isinstance(value, str) and pattern.fullmatch(value) is not None
            and ".." not in value and not SECRET.search(value))


def number(value, low=0, high=1e9):
    return (type(value) in (int, float) and low <= value <= high and math.isfinite(value))


def metric(key, value):
    return (number(value, 0, 100 if key in ("index", "codingIndex") else 1e7)
            and (value == 0 or value >= 1e-12))


def instant(value):
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
            if dt.tzinfo is not None:
                return dt.astimezone(timezone.utc)
        except (ValueError, OverflowError):
            pass
    raise ValueError("Use a timestamp with a time zone, e.g. 2030-01-02T15:00:00Z.")


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _fields(obj, allowed):
    _check(isinstance(obj, dict) and obj.keys() <= set(allowed.split()),
           "Unexpected field or object. Use only the documented metadata, never credentials.")


def _rows(obj, key, maximum, minimum=0):
    rows = obj.get(key, [])
    _check(isinstance(rows, list) and minimum <= len(rows) <= maximum, f"Invalid {key} list.")
    return rows


def validate(profile):
    _fields(profile, "version plans")
    _check(type(profile.get("version")) is int and profile["version"] == 1 and "plans" in profile,
           "Expected a version 1 inventory with a plans list.")
    seen = set()
    for plan in _rows(profile, "plans", 128):
        _fields(plan, "id provider plan billing models monthly tasksPerMonth observedAt windows "
                "promos available source expiresAt detectedPlan detectedBilling meterIds")
        _check(safe(plan.get("id")) and safe(plan.get("provider")) and safe(plan.get("plan"), LABEL),
               "Use short, anonymous IDs and a plan name. Do not enter emails or tokens.")
        _check(plan["id"].casefold() not in seen, "Duplicate plan ID.")
        seen.add(plan["id"].casefold())
        _check(plan.get("billing") in BILLING and plan.get("source", "manual") in SOURCES,
               "Invalid billing or source.")
        _check(safe(plan.get("detectedPlan", "unspecified"), LABEL)
               and plan.get("detectedBilling", plan["billing"]) in BILLING, "Invalid provider metadata.")
        _check(isinstance(plan.get("available", True), bool), "Invalid availability.")
        _check(all(safe(mid, MODEL) for mid in _rows(plan, "meterIds", 64)), "Invalid meter IDs.")
        for key in ("monthly", "tasksPerMonth"):
            if key in plan:
                _check(number(plan[key], 0 if key == "monthly" else 1)
                       and (plan[key] == 0 or plan[key] >= 1e-12), f"Invalid {key}.")
        for key in ("observedAt", "expiresAt"):
            if key in plan:
                instant(plan[key])
        for w in _rows(plan, "windows", 64):
            _fields(w, "usedPercent resetsAt windowDurationMins")
            _check("observedAt" in plan and number(w.get("usedPercent"), 0, 100),
                   "A window needs an observation timestamp and 0-100 percent usage.")
            if "resetsAt" in w:
                instant(w["resetsAt"])
            if "windowDurationMins" in w:
                _check(number(w["windowDurationMins"], 1, 1e7), "Invalid usage interval.")
        ids = set()
        for m in _rows(plan, "models", 2048, 1):
            _fields(m, "id family effort index codingIndex costPerTask inputPerM outputPerM "
                    "multiplier basis asOf available catalogFields")
            _check(safe(m.get("id"), MODEL) and safe(m.get("family", "default"))
                   and safe(m.get("effort", "default")), "Invalid model, family or effort.")
            _check(m.get("basis", "manual") in ("manual", "arena", "agent-config"), "Unknown score source.")
            _check(isinstance(m.get("available", True), bool), "Invalid model availability.")
            _check(all(field in METRICS for field in _rows(m, "catalogFields", len(METRICS))),
                   "Invalid catalog metadata.")
            if "asOf" in m:
                instant(m["asOf"])
            key = (m["id"], m.get("effort"))
            _check(key not in ids, "Duplicate model and effort on a plan.")
            ids.add(key)
            for key in METRICS:
                if key in m:
                    _check(metric(key, m[key]), f"Invalid {key}.")
            _check(number(m.get("multiplier", 1), .001, 1e4), "Invalid model multiplier.")
        for offer in _rows(plan, "promos", 64):
            _fields(offer, "startsAt endsAt discountPct model")
            _check(instant(offer.get("startsAt")) < instant(offer.get("endsAt"))
                   and number(offer.get("discountPct"), 0, 100), "Invalid offer dates or discount.")
            _check("model" not in offer or any(m[0] == offer["model"] for m in ids),
                   "Offer references an unlinked model.")
    return profile


def read_json(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Expected a regular local JSON file.")
    with path.open("rb") as f:
        data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Local JSON exceeds 4 MiB.")
    try:
        return json.loads(data)  # UTF-8 or a BOM-marked PowerShell export
    except (ValueError, RecursionError):
        raise ValueError("Unreadable JSON. Use UTF-8 and the documented schema.") from None


def location():
    path = Path(os.environ.get("NEURAL_VAULT_ROUTING", "~/.config/neural-vault/routing.json")).expanduser()
    if (not path.is_absolute() or path.suffix.lower() != ".json" or path.is_symlink()
            or path.resolve().is_relative_to(Path(__file__).resolve().parents[2])):
        raise ValueError("Use an absolute routing JSON path outside the checkout.")
    return path


def load():
    path = location()
    return validate(read_json(path)) if path.exists() else {"version": 1, "plans": []}


def save(profile):
    data = json.dumps(validate(profile), indent=2, allow_nan=False) + "\n"
    if len(data.encode()) > MAX_BYTES:
        raise ValueError("Routing profile exceeds 4 MiB.")
    path = location()
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
            temp = Path(f.name)
            f.write(data)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
