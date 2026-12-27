"""Consent-first enrollment from the workstation running the agents."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys

from . import catalog, sources
from .profile import BILLING, LABEL, MODEL, instant, number, safe, validate


def yes(question):
    return input(question + " [y/N] ").strip().casefold() in ("y", "yes")


def ask(label, default="", check=safe, *, optional=False):
    while True:
        answer = input(label + (f" [{default}]" if default != "" else "") + ": ").strip() or str(default)
        if (not answer and optional) or check(answer):
            return answer
        print("Invalid entry. Use the requested format, without credentials or personal details.")


def amount(label, low=0, high=1e7, *, optional=False):
    while True:
        raw = input(label + (" (blank if unknown)" if optional else "") + ": ").strip()
        if not raw and optional:
            return None
        try:
            value = float(raw)
            if number(value, low, high):
                return value
        except ValueError:
            pass
        print(f"Enter a number between {low:g} and {high:g}.")


def timestamp(label):
    while True:
        try:
            return instant(input(label + " (ISO with zone, e.g. 2030-01-02T15:00Z): ").strip()).isoformat()
        except ValueError as exc:
            print(exc)


def _select(models):
    if models:
        print("Advertised models (check your plan before including them)")
        for i, model in enumerate(models, 1):
            print(f"  {i:3}  {model['id']}")
        while True:
            raw = input("Confirm accessible model numbers, comma-separated, 'all', or Enter for manual IDs: ").strip()
            if raw.casefold() == "all":
                return models
            if not raw:
                break
            try:
                indices = sorted(set(int(v.strip()) for v in raw.split(",")))
                if min(indices) > 0 and max(indices) <= len(models):
                    return [models[i-1] for i in indices]
            except ValueError:
                pass
            print("Use only numbers from this list.")
    while True:
        raw = input("Model IDs from the plan's model picker, comma-separated (blank to skip): ").strip()
        if not raw:
            return []
        ids = sorted(set(item.strip() for item in raw.split(",")))
        if all(safe(i, MODEL) for i in ids):
            return [{"id": i} for i in ids]
        print("Use model IDs only.")


def _rate(plan, table):
    # A catalog entry is evidence of performance, not a provider entitlement.
    # Confirm available efforts instead of silently picking the highest index.
    expanded = []
    for m in plan["models"]:
        efforts = table.efforts(m)
        if efforts:
            selected = ask(f"{m['id']} available efforts ({', '.join(efforts)}), comma-separated or blank",
                           check=lambda s: all(v.strip() in efforts for v in s.split(",")), optional=True)
            if selected:
                expanded.extend({**m, "effort": effort} for effort in sorted(set(v.strip() for v in selected.split(","))))
                continue
        expanded.append(m)
    plan["models"] = expanded
    for m in plan["models"]:
        table.apply(m)
    unrated = [m for m in plan["models"] if "index" not in m or "codingIndex" not in m]
    if unrated:
        print(f"{len(unrated)} models lack general or coding measurements. Unknown scores do not pass a quality floor.")
        if yes("Enter your own comparable 0-100 scores now?"):
            for m in unrated:
                for key in ("index", "codingIndex"):
                    if key not in m:
                        value = amount(f"{m['id']} {key}", 0, 100, optional=True)
                        if value is not None:
                            m[key] = value
                            m["basis"] = "manual"
    if plan["billing"] in ("api", "local"):
        for m in plan["models"]:
            local = plan["billing"] == "local"
            if (local and "costPerTask" in m.get("catalogFields", [])) or (
                    "costPerTask" not in m and (local or not {"inputPerM", "outputPerM"} <= m.keys())):
                cost = amount(f"{m['id']} estimated USD/task, 0 only if free", optional=True)
                if cost is not None:
                    m["costPerTask"] = cost
                    if "costPerTask" in m.get("catalogFields", []):
                        m["catalogFields"].remove("costPerTask")
                else:
                    # Do not substitute a cloud list price for local compute.
                    m.pop("inputPerM", None)
                    m.pop("outputPerM", None)


def _plan(info, table, prices):
    provider = info["provider"]
    if info.get("available") is False:
        print(f"{provider} reports unavailable. Check your account and retry.")
        return None
    models = _select(info.get("models", []))
    if not models:
        return None
    meters = info.pop("_meters", [])
    if meters:
        print("Quota windows: " + ", ".join(sorted(set(meters))))
        ids = ask("Keep all limits for one plan. Only for separate pools, list applicable IDs or leave blank for all",
                  check=lambda s: all(v.strip() in meters for v in s.split(",")), optional=True)
        if ids:
            info["meterIds"] = sorted({v.strip() for v in ids.split(",")})
            info["windows"] = [w for mid, w in zip(meters, info["windows"]) if mid in info["meterIds"]]
    billing = ask("Billing (subscription/api/local/free)", info.get("billing", "subscription"),
                  lambda value: value in BILLING)
    label = ask("Plan name (no account or email)", info.get("plan", ""), lambda v: safe(v, LABEL))
    pid = ask("Unique local plan ID, e.g. editor-pro", provider)
    plan = {**info, "id": pid, "plan": label, "models": models, "billing": billing}
    if info.get("plan"):
        plan["detectedPlan"] = info["plan"]
    if info.get("billing"):
        plan["detectedBilling"] = info["billing"]
    if billing == "subscription":
        plan_key = label.casefold().replace(" ", "-")
        brand = {"codex": "chatgpt", "claudeagent": "claude", "gemini": "google-ai"}.get(
            provider.casefold(), provider.casefold())
        price = prices.get(plan_key) or prices.get(brand + "-" + plan_key)
        if price:
            print(f"Examenos lists USD {price[0]:g}/month as of {price[1]}. Check your invoice.")
        fee = amount("Actual monthly USD, use free billing for zero", .001, optional=True)
        if fee is not None:
            plan["monthly"] = fee
            count = amount("Typical tasks per month across this plan", 1, optional=True)
            if count is not None:
                plan["tasksPerMonth"] = count
    _rate(plan, table)
    if billing == "subscription" and yes("Does your plan charge different credit amounts per model?"):
        for m in plan["models"]:
            name = m["id"] + ("/" + m["effort"] if m.get("effort") else "")
            factor = amount(f"{name} relative credits per task (1 for standard)", .001, 10000, optional=True)
            if factor is not None:
                m["multiplier"] = factor
    if not plan.get("windows") and billing != "local" and yes("Add current usage and reset times?"):
        plan["observedAt"] = datetime.now(timezone.utc).isoformat()
        plan["windows"] = []
        while True:
            window = {"usedPercent": amount("Quota used in percent", 0, 100),
                      "resetsAt": timestamp("Next reset")}
            duration = amount("Window length in minutes, e.g. 300 or 10080", 1, optional=True)
            if duration:
                window["windowDurationMins"] = duration
            plan["windows"].append(window)
            if not yes("Add another simultaneous limit?"):
                break
    while yes("Add a temporary discount or free promotion?"):
        offer = {"discountPct": amount("Percent off, 100 for free", 0, 100),
                 "startsAt": timestamp("Start"), "endsAt": timestamp("End")}
        if instant(offer["endsAt"]) <= instant(offer["startsAt"]):
            print("End must be later than start. Offer skipped.")
            continue
        target = ask("Specific model ID, blank for all", check=lambda s: s in {m["id"] for m in models}, optional=True)
        if target:
            offer["model"] = target
        plan.setdefault("promos", []).append(offer)
    return plan


def enroll(current, table=None):
    if not sys.stdin.isatty():
        raise ValueError("Use a terminal for setup, or supply --inventory with confirmed plans.")
    print("\nLink all your subscriptions on this agent workstation. Sign in through each provider first.")
    print("Only plan metadata is saved locally. Do not paste passwords, keys or email addresses.")
    if not yes("Review available subscriptions, API plans and local models now?"):
        return None
    clients, caches = sources.discover()
    print("Detected clients (installation does not confirm a subscription): " + (", ".join(clients) or "none"))
    prices = {}
    local = Path.home() / "agent-config" / "data" / "aa-intelligence.json"
    if table is None and local.is_file() and yes("Import numeric benchmark rows from ~/agent-config/data/aa-intelligence.json?"):
        try:
            table = catalog.local_catalog(local)
        except (OSError, ValueError):
            print("No usable local measurements. You can import a catalog later.")
    if table is None and yes("Fetch public scores and list prices from LLMBenchmark.ai and Examenos? No account or task data is sent."):
        try:
            table = catalog.public_catalog()
            print(catalog.ATTRIBUTION)
        except sources.PROBE_ERRORS:
            print("Public scores unavailable. You can enter ratings or import a catalog later.")
        try:
            prices = catalog.public_plans()
            print("Price hints from https://examenos.com/open-data/ are optional. Confirm actual costs.")
        except sources.PROBE_ERRORS:
            print("Plan list unavailable. Use your own prices.")
    table = table or catalog.Catalog({})
    plans = {p["id"].casefold(): p for p in current["plans"]}
    changed = False

    def add(info):
        nonlocal changed
        plan = _plan(info, table, prices)
        if plan:
            key = plan["id"].casefold()
            if key in plans and not yes("Replace this existing plan and its previous settings?"):
                return
            plans[key] = plan
            changed = True

    if caches:
        print("T3 provider caches: " + ", ".join(caches))
        all_caches = yes("Read model lists and usage from all of these local caches?")
        for name in caches:
            if not all_caches and not yes(f"Read local T3 metadata for {name}?"):
                continue
            try:
                info = sources.read_t3(name, list_meters=True)
            except sources.PROBE_ERRORS:
                print(f"{name}: no usable catalog. Link manually below.")
                continue
            print(f"{name}: {len(info['models'])} advertised models. Confirm only the ones you can use.")
            add(info)
    for name in clients:
        if name in sources.PROBES:
            if not yes(f"Query {sources.PROBES[name]}? The client may contact its provider."):
                continue
            try:
                info = sources.probe(name)
            except sources.PROBE_ERRORS:
                print(f"{name}: metadata unavailable. Check sign-in or enter the plan manually.")
                continue
            add(info)
        elif yes(f"Link a plan for {name} manually?"):
            add({"provider": name})
    while yes("Add another subscription, API or local provider manually?"):
        add({"provider": ask("Provider ID")})
    if not changed:
        return None
    result = validate({"version": 1, "plans": list(plans.values())})
    print("Plans to keep: " + ", ".join(f"{p['id']} ({len(p['models'])} models)" for p in plans.values()))
    return result if yes("Save this selection on this machine and analyze it now?") else None
