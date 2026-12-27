"""Deterministic, local cost per task-quality point. Providers have no fixed rank."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import re

from .profile import instant, validate

# Each row describes the same work for every candidate. The two floors are
# independent so a high general score cannot hide a missing coding measurement.
# Input tokens, output tokens, general floor, coding floor, coding weight,
# minimum fraction of the strongest eligible model's task score.
TASKS = {
    "volume":   (1000,  250, 20,  0, 0.0, .50),
    "normal":   (4000, 1000, 30, 30, .60, .70),
    "complex": (16000, 4000, 45, 40, .65, .93),
    "review":  (12000, 1500, 40, 40, .65, .88),
    "planning": (8000, 2000, 45,  0, 0.0, .92),
    "research": (6000, 1500, 35,  0, 0.0, .80),
}


def classify(text):
    for seat, pattern in (
        ("review", r"review|audit|critique|verify"),
        ("complex", r"migration|migrate|concurren\w*|deadlock|transaction|distributed|cross[- ]service"),
        ("planning", r"architect\w*|design doc|plan|roadmap|specification"),
        ("research", r"research|compare|investigate|survey|analyze|analyse"),
        ("volume", r"batch|bulk|rename|format|typos?|summarize|summarise"),
    ):
        if re.search(r"\b(?:" + pattern + r")\b", text, re.I):
            return seat
    return "normal"


def pressure(plan, now):
    """Do not assume a reset replenishes capacity until the next observation."""
    info = {"pressure": "unknown", "factor": 1.25, "usedPercent": None,
            "pacePercent": None, "nextReset": None, "resetDiscount": 0}
    if not plan.get("available", True):
        return {**info, "pressure": "unavailable"}
    if plan.get("expiresAt") and instant(plan["expiresAt"]) <= now:
        return {**info, "pressure": "expired"}
    windows = plan.get("windows", [])
    if not windows:
        if plan["billing"] in ("local", "api"):
            info.update(pressure="unmetered", factor=1)
        return info
    observed = instant(plan["observedAt"])
    if observed > now:
        return info
    fresh = now - observed <= timedelta(minutes=15)
    reset_since_reading = False
    live, resets, pace = [], [], []
    for window in windows:
        pct = window["usedPercent"]
        reset = instant(window["resetsAt"]) if window.get("resetsAt") else None
        if reset and reset <= now:
            reset_since_reading = True
            continue
        if reset:
            resets.append(reset)
        live.append(pct)
        duration = window.get("windowDurationMins")
        if duration and duration >= 1440 and reset:
            elapsed = 1 - (reset - observed).total_seconds() / (60 * duration)
            if 0 < elapsed <= 1:
                pace.append(pct / elapsed)
    if resets:
        info["nextReset"] = min(resets).isoformat()
    if live and max(live) >= 100:
        return {**info, "pressure": "exhausted", "usedPercent": 100}
    if not fresh or not live:
        return info
    worst = max(live)
    projection = max(pace, default=0)
    band = "critical" if worst >= 90 else "elevated" if worst >= 60 or projection >= 100 else "ok"
    if reset_since_reading and band == "ok":
        return {**info, "usedPercent": worst, "pacePercent": round(projection, 2) if pace else None}
    # Only discount otherwise healthy, expiring *prepaid* headroom. A short
    # window cannot make a nearly spent longer window artificially cheap.
    boost = 0
    if band == "ok" and resets and plan["billing"] == "subscription":
        hours = (min(resets) - now).total_seconds() / 3600
        boost = .35 * (1 - worst / 100) * max(0, 1 - hours / 24)
    factor = {"ok": 1, "elevated": 2, "critical": 5}[band] * (1 - boost)
    return {**info, "pressure": band, "factor": factor, "usedPercent": worst,
            "pacePercent": round(projection, 2) if pace else None, "resetDiscount": round(boost, 4)}


def _price(plan, model, inputs, outputs, now):
    """Allocate prepaid fees across expected work. Never add an API bill to a subscription."""
    kind = plan["billing"]
    cost = None
    if kind == "free":
        cost = 0
    elif kind == "subscription":
        if plan.get("monthly") and plan.get("tasksPerMonth"):
            cost = plan["monthly"] / plan["tasksPerMonth"]
    elif "costPerTask" in model and not (kind == "local" and "costPerTask" in model.get("catalogFields", [])):
        cost = model["costPerTask"]
    elif kind == "api" and "inputPerM" in model and "outputPerM" in model:
        cost = (inputs * model["inputPerM"] + outputs * model["outputPerM"]) / 1_000_000
    discount = max((p["discountPct"] for p in plan.get("promos", [])
                    if p.get("model", model["id"]) == model["id"]
                    and instant(p["startsAt"]) <= now < instant(p["endsAt"])), default=0)
    if discount == 100:
        return 0, discount
    if cost is None:
        return None, discount
    return cost * model.get("multiplier", 1) * (1 - discount / 100), discount


def _candidate(plan, model, usage, task, now, producer_family):
    inputs, outputs, floor, coding_floor, weight, _ = TASKS[task]
    general, coding = model.get("index"), model.get("codingIndex")
    cost, discount = _price(plan, model, inputs, outputs, now)
    reasons = []
    if usage["pressure"] in ("unavailable", "exhausted", "expired"):
        reasons.append(usage["pressure"])
    if not model.get("available", True):
        reasons.append("model unavailable")
    if task == "review" and producer_family:
        if not model.get("family") or model["family"].casefold() == producer_family.casefold():
            reasons.append("independent family required")
    if general is None or general < floor:
        reasons.append("missing quality" if general is None else "below general floor")
    if coding_floor and (coding is None or coding < coding_floor):
        reasons.append("missing coding quality" if coding is None else "below coding floor")
    quality = None
    if general is not None and (not weight or coding is not None):
        quality = (1 - weight) * general + weight * (coding or 0)
    if cost is None:
        reasons.append("unknown cost")
    effective = cost * usage["factor"] if cost is not None else None
    return {
        "plan": plan["id"], "provider": plan["provider"], "model": model["id"],
        "effort": model.get("effort"), "family": model.get("family"),
        "basis": model.get("basis", "manual"), "asOf": model.get("asOf"),
        "quality": quality, "costUsd": cost, "discountPct": discount,
        "pressure": usage["pressure"], "effectiveCost": effective, "free": cost == 0,
        "pointsPerDollar": quality / effective if effective and quality is not None else None,
        "reasons": reasons,
    }


def _rank(row):
    # No artificial epsilon for a zero-dollar offer. Break ties by pressure,
    # quality and stable identifiers, independent of discovery or import order.
    pressure = {"ok": 0, "unmetered": 0, "unknown": 1, "elevated": 2, "critical": 3}
    return (bool(row["reasons"]), not row["free"], -(row["pointsPerDollar"] or 0),
            pressure.get(row["pressure"], 4), -(row["quality"] or 0),
            row["plan"], row["model"], row["effort"] or "")


def analyze(profile, *, now=None, producer_family=None, task=None):
    now = now or datetime.now(timezone.utc)
    plans = sorted(validate(profile)["plans"], key=lambda p: p["id"])
    usage = {p["id"]: pressure(p, now) for p in plans}
    result = {"asOf": now.isoformat(), "plans": [], "routes": {}}
    for p in plans:
        result["plans"].append({**p, **usage[p["id"]]})
    for seat in ([task] if task else TASKS):
        inputs, outputs, general, coding, weight, fraction = TASKS[seat]
        rows = [_candidate(p, m, usage[p["id"]], seat, now, producer_family)
                for p in plans for m in p["models"]]
        best = max((r["quality"] for r in rows if not r["reasons"]), default=0)
        for row in rows:
            if not row["reasons"] and row["quality"] < best * fraction:
                row["reasons"].append("below relative quality floor")
        rows.sort(key=_rank)
        result["routes"][seat] = {
            "inputTokens": inputs, "outputTokens": outputs, "generalFloor": general,
            "codingFloor": coding, "codingWeight": weight, "qualityFloor": best * fraction,
            "winner": rows[0] if rows and not rows[0]["reasons"] else None, "candidates": rows,
        }
    return result
