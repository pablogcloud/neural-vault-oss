
"""Local recommendations on confirmed plans, with a fixed clock and no live accounts."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
from vault_agents.routing import analyze, classify, validate  # noqa: E402

NOW = datetime(2026, 10, 10, 12, tzinfo=timezone.utc)


def stamp(hours=0):
    return (NOW + timedelta(hours=hours)).isoformat()


def plan(name="team", *, quality=80, coding=80, **fields):
    return {
        "id": name, "provider": "demo", "plan": "Standard", "billing": "subscription",
        "monthly": 20, "tasksPerMonth": 100,
        "models": [{"id": name + "-model", "index": quality, "codingIndex": coding}],
        **fields,
    }


def window(used, hours=1, duration=300):
    return {"usedPercent": used, "resetsAt": stamp(hours), "windowDurationMins": duration}


def report(*plans, now=NOW, **opts):
    return analyze(validate({"version": 1, "plans": list(plans)}), now=now, **opts)


def pick(data, task="normal"):
    return data["routes"][task]["winner"]


def test_cold_start_and_unknown_are_not_credentials_or_quality():
    assert pick(report()) is None
    result = report(plan(models=[{"id": "experimental"}]), plan("metered", billing="api"))
    assert pick(result) is None
    reasons = {row["plan"]: row["reasons"] for row in result["routes"]["normal"]["candidates"]}
    assert "missing quality" in reasons["team"]
    assert "unknown cost" in reasons["metered"]
    assert len(result["plans"]) == 2


def test_task_bars_and_stable_explicit_plan_model_identity():
    cheap = plan("small", monthly=2, quality=62, coding=60)
    deep = plan("deep", monthly=80, quality=97, coding=96)
    r = report(deep, cheap)
    assert pick(r, "volume")["plan"] == "small"
    assert pick(r, "complex")["plan"] == "deep"
    assert pick(r, "review")["model"] == "deep-model"
    assert pick(r, "planning")["plan"] == "deep"
    assert r == report(cheap, deep)
    assert set(r["routes"]) >= {"normal", "volume", "review", "complex", "planning", "research"}
    assert pick(report(plan(coding=5))) is None
    assert pick(report(plan(coding=5)), "research") is not None
    assert classify("bulk rename and format files") == "volume"
    assert classify("design an architecture plan") == "planning"
    assert classify("review a change") == "review"
    assert classify("migrate a database transaction") == "complex"


def test_usage_exhaustion_stale_readings_resets_and_pace():
    healthy = plan("steady", observedAt=stamp(), windows=[window(40, 60, 10080)])
    soon = plan("soon", observedAt=stamp(), windows=[window(25, .25)])
    assert pick(report(healthy, soon))["plan"] == "soon"
    soon["windows"].append(window(100, 24, 10080))
    assert pick(report(soon)) is None
    assert pick(report(soon, now=NOW + timedelta(hours=4))) is None
    assert report(soon, now=NOW + timedelta(hours=25))["plans"][0]["pressure"] == "unknown"
    soon["windows"] = [window(45, 160, 10080)]
    assert pick(report(healthy, soon))["plan"] == "steady"
    for hours in (-1, 1):
        p = plan(observedAt=stamp(hours), windows=[window(15)])
        assert report(p)["plans"][0]["pressure"] == "unknown"
    assert pick(report(plan(available=False))) is None


def test_offer_boundaries_and_cost_math():
    one = plan("promo", monthly=90, promos=[{
        "startsAt": stamp(), "endsAt": stamp(1), "discountPct": 100, "model": "promo-model",
    }])
    two = plan("standard")
    r = report(one, two)
    assert pick(r)["plan"] == "promo"
    assert pick(r)["costUsd"] == 0 and pick(r)["free"] is True
    json.dumps(r, allow_nan=False)
    assert pick(report(one, two, now=NOW - timedelta(seconds=1)))["plan"] == "standard"
    assert pick(report(one, two, now=NOW + timedelta(hours=1)))["plan"] == "standard"
    one["promos"][0]["discountPct"] = 80
    assert pick(report(one))["costUsd"] == pytest.approx(0.18)
    one["models"][0]["multiplier"] = 2
    assert pick(report(one))["costUsd"] == pytest.approx(0.36)
    one["observedAt"], one["windows"] = stamp(), [window(100)]
    assert pick(report(one)) is None


@pytest.mark.parametrize(("used", "expected"), [(95, "critical"), (65, "elevated"), (12, "unknown")])
def test_short_reset_cannot_erase_an_active_week(used, expected):
    first = plan("rolling", observedAt=stamp(-2/60),
                 windows=[window(100, -1/60), window(used, 10, 10080)])
    active = report(first)["plans"][0]
    assert active["pressure"] == expected
    assert active["usedPercent"] == used
    assert active["resetDiscount"] == 0
    if used == 95:
        other = plan("other", observedAt=stamp(), windows=[window(65, 20, 10080)])
        assert pick(report(first, other))["plan"] == "other"


def test_api_cost_uses_task_tokens_and_independent_review():
    paid = plan(billing="api")
    paid["models"][0].update(inputPerM=2, outputPerM=10, family="producer")
    r = report(paid, producer_family="producer")
    assert pick(r, "review") is None
    normal = r["routes"]["normal"]
    assert pick(r)["costUsd"] == pytest.approx((normal["inputTokens"]*2 + normal["outputTokens"]*10)/1e6)
    assert pick(r, "volume")["costUsd"] < pick(r, "complex")["costUsd"]
    assert pick(report(plan(monthly=0))) is None
    assert pick(report(plan(billing="free")))["free"] is True


@pytest.mark.parametrize("edit", [
    {"id": "../unsafe"}, {"id": "name@example.org"}, {"key": "sensitive"},
    {"monthly": -1}, {"monthly": True}, {"tasksPerMonth": 0}, {"monthly": float("nan")},
    {"windows": [window(101)]}, {"observedAt": "2026-01-01"}, {"models": []},
    {"models": [{"id": "a"}, {"id": "a"}]}, {"models": [{"id": "a", "index": 101}]},
    {"promos": [{"discountPct": 100}]}, {"promos": [{"startsAt": stamp(1), "endsAt": stamp(), "discountPct": 50}]},
])
def test_invalid_inventory_rejected(edit):
    with pytest.raises(ValueError):
        report(plan(**edit))
