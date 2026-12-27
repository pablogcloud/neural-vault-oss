"""Import measurements only. No workflow rules, pin lists, prompts or provider credentials."""
from __future__ import annotations

from datetime import date
import json
import re
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .profile import METRICS, MODEL, MAX_BYTES, metric as valid_metric, number, read_json, safe

BOARD = "https://api.llmbenchmark.ai/v1/"
PRICE_LIST = "https://examenos.com/open-data/plans.json"
ATTRIBUTION = "Arena scores and list prices via https://llmbenchmark.ai (CC BY 4.0), converted to task points."


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def fetch(url):
    # Only constant, whole-table URLs. Never include the user's model IDs or task.
    req = Request(url, headers={"Accept": "application/json", "User-Agent": "NeuralVault/3.0 (public benchmark metadata)"})
    with build_opener(_NoRedirect()).open(req, timeout=8) as response:
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Public catalog response too large.")
    return json.loads(data)


def _date(value):
    try:
        return date.fromisoformat(str(value)[:10]).isoformat() + "T00:00:00Z"
    except ValueError:
        return None


def public_catalog():
    """Arena Elo is a relative preference signal. Never divide raw Elo by dollars."""
    entries = {}
    for metric, field in (("arena_text_elo", "index"), ("arena_text_coding_elo", "codingIndex")):
        rows = fetch(BOARD + "scores?metric=" + metric)
        if not isinstance(rows, list):
            raise ValueError("Invalid benchmark response.")
        for row in rows:
            if not isinstance(row, dict):
                continue
            mid = row.get("modelId")
            stamp = _date(row.get("observedAt"))
            if (not safe(mid, MODEL) or row.get("unit") != "elo" or row.get("metric") != metric
                    or not stamp or not number(row.get("value"), 1, 4000)):
                continue
            entry = entries.setdefault(mid, {"basis": "arena", "asOf": stamp})
            entry["asOf"] = min(entry["asOf"], stamp)
            entry[field] = round(100 / (1 + 10 ** ((1400 - row["value"]) / 400)), 3)
    rows = fetch(BOARD + "models")
    if not isinstance(rows, list) or not entries:
        raise ValueError("Empty public catalog.")
    for row in rows:
        if not isinstance(row, dict) or not safe(row.get("id"), MODEL) or row["id"] not in entries:
            continue
        if safe(row.get("provider")):
            entries[row["id"]]["family"] = row["provider"]
        prices = row.get("pricing")
        for key in ("inputPerM", "outputPerM"):
            if isinstance(prices, dict) and valid_metric(key, prices.get(key)):
                entries[row["id"]][key] = prices[key]
    return Catalog(entries)


def public_plans():
    """Show dated verified list prices as suggestions. The subscriber confirms actual spend."""
    data = fetch(PRICE_LIST)
    prices = {}
    for row in data.get("plans", []):
        if (not isinstance(row, dict) or row.get("price_status") != "verified"
                or not safe(row.get("id")) or not isinstance(row.get("price_as_of"), str)
                or not _date(row.get("price_as_of"))):
            continue
        try:
            price = float(row.get("monthly_price"))
        except (ValueError, TypeError):
            continue
        if number(price, .01):
            prices[row["id"]] = (price, row["price_as_of"][:10])
    return prices


def local_catalog(path):
    """Read the rows in agent-config's data/aa-intelligence.json or a compatible file."""
    data = read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("rows"), dict):
        raise ValueError("Expected an agent-config catalog with an object named rows.")
    entries = {}
    for key, row in data["rows"].items():
        if not isinstance(row, dict) or not safe(key, MODEL) or not valid_metric("index", row.get("index")):
            continue
        values = {field: row[field] for field in METRICS if valid_metric(field, row.get(field))}
        stamp = _date(row.get("readAt") or data.get("updatedAt"))
        if stamp:
            values["asOf"] = stamp
        entries[key] = {**values, "basis": "agent-config"}
    if not entries:
        raise ValueError("No numeric measurements in this catalog.")
    return Catalog(entries)


def _normalize(name):
    # Model names use both '1.2' and '1-2'. Never guess a version, suffix or effort.
    return re.sub(r"(?<=\d)\.(?=\d)", "-", name.casefold())


class Catalog:
    def __init__(self, entries):
        self.entries = entries
        self.aliases = {}
        for name in entries:
            aliases = {_normalize(name)}
            if entries[name]["basis"] == "arena":
                aliases.add(_normalize(name.split("/", 1)[-1]))
            for alias in aliases:
                self.aliases[alias] = name if alias not in self.aliases else None

    def match(self, model):
        key = model["id"]
        if model.get("effort"):
            key += "/" + model["effort"]
        name = key if key in self.entries else self.aliases.get(_normalize(key))
        return self.entries.get(name, {})

    def efforts(self, model):
        if model.get("effort") or self.match(model):
            return []
        prefix = _normalize(model["id"]) + "/"
        return sorted({key.rsplit("/", 1)[1] for key, row in self.entries.items()
                       if row["basis"] == "agent-config" and _normalize(key).startswith(prefix)
                       and "/" in key and safe(key.rsplit("/", 1)[1])})

    def apply(self, model, *, refresh=False):
        values = self.match(model)
        if not values:
            return
        if refresh and model.get("catalogFields"):
            for key in model.pop("catalogFields", []):
                model.pop(key, None)
            model.pop("asOf", None)
        # Per-field ownership lets a manual coding score coexist with a
        # refreshed general score. Manual rates outrank a task-cost estimate.
        manual_rates = "inputPerM" in model or "outputPerM" in model
        manual_task = "costPerTask" in model
        derived = []
        for key in METRICS:
            if key not in values or key in model:
                continue
            if key == "costPerTask" and manual_rates:
                continue
            if key in ("inputPerM", "outputPerM") and manual_task:
                continue
            model[key] = values[key]
            derived.append(key)
        if "family" in values:
            model.setdefault("family", values["family"])
        if "index" in derived or "codingIndex" in derived:
            model["basis"] = values["basis"]
            if "asOf" in values:
                model["asOf"] = values["asOf"]
        if derived:
            model["catalogFields"] = derived
