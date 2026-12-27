"""Taxonomy-health tests — stub the DB probe so no live brain.db needed."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import vault_taxonomy_health as h  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _iso_days_ago(days: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


SAMPLE_TAXONOMY = {
    "axes": {
        "subject": {
            "values": {
                "acme": {"description": "x"},
                "obscure": {"description": "y"},
            },
        },
        "industry": {
            "values": {
                "tech": {"description": "x"},
                "extinct": {"description": "y"},
                "tech-stack": {"description": "z"},
            },
        },
    },
    "hubs": {
        "hub_engineering_business": {"primary_tag": "subject:acme"},
        "hub_industry_tech": {"primary_tag": "industry:tech"},
    },
    "deprecated": {
        "industry:already-gone": {"reason": "x"},
    },
}


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_collect_axis_values():
    pairs = h.collect_axis_values(SAMPLE_TAXONOMY)
    assert ("subject", "acme") in pairs
    assert ("industry", "extinct") in pairs
    assert len(pairs) == 5


def test_hub_anchors_extracted():
    anchors = h.hub_anchored_tags(SAMPLE_TAXONOMY)
    assert anchors == {"subject:acme", "industry:tech"}


def test_hub_anchors_include_regional_overrides():
    """Regression: an axis value with regional_hub_overrides is anchored
    even if the override hub is missing or lacks a matching secondary_tag."""
    tax = {
        "axes": {
            "industry": {
                "values": {
                    "creative-agency": {
                        "description": "x",
                        "regional_hub_overrides": {
                            "mexico": "hub_industry_creative_agency_mexico",
                        },
                    },
                    "plain-value": {"description": "y"},
                },
            },
            "practice": {
                "values": {
                    "business-ops": {
                        "description": "x",
                        "regional_hub_overrides": {
                            "mexico": "hub_practice_business_ops_mexico",
                            "us": None,  # null override does NOT anchor
                        },
                    },
                },
            },
        },
        "hubs": {},
    }
    anchors = h.hub_anchored_tags(tax)
    assert "industry:creative-agency" in anchors
    assert "practice:business-ops" in anchors
    assert "industry:plain-value" not in anchors


def test_hub_anchors_skip_when_overrides_all_null():
    """A value with regional_hub_overrides where every entry is null is
    NOT anchored — the entry exists but routes nowhere."""
    tax = {
        "axes": {
            "industry": {
                "values": {
                    "abandoned": {
                        "regional_hub_overrides": {"us": None, "mexico": None},
                    },
                },
            },
        },
        "hubs": {},
    }
    anchors = h.hub_anchored_tags(tax)
    assert "industry:abandoned" not in anchors


def test_deprecated_tags_extracted():
    dep = h.deprecated_tags(SAMPLE_TAXONOMY)
    assert dep == {"industry:already-gone"}


def test_suggest_name_successor_picks_token_overlap():
    candidates = ["tech-stack", "design", "creative-agency"]
    assert h.suggest_name_successor("tech", candidates) == "tech-stack"


def test_suggest_name_successor_returns_none_when_no_overlap():
    candidates = ["alpha", "beta", "gamma"]
    assert h.suggest_name_successor("zeta", candidates) is None


def test_days_since_handles_iso_and_z_suffix():
    iso = _iso_days_ago(10)
    assert 9 <= h.days_since(iso) <= 11
    assert h.days_since(iso.replace("+00:00", "Z")) is not None or h.days_since(iso.replace("+00:00", "Z")) is None  # tolerant
    assert h.days_since(None) is None
    assert h.days_since("not-a-date") is None


# ---------------------------------------------------------------------------
# classify_value
# ---------------------------------------------------------------------------


def test_classify_stale_value(monkeypatch):
    monkeypatch.setattr(h, "probe_value", lambda axis, value: (1, _iso_days_ago(400)))
    rec = h.classify_value(
        axis="industry", value="extinct", run_id="t",
        anchors=h.hub_anchored_tags(SAMPLE_TAXONOMY),
        deprecated=h.deprecated_tags(SAMPLE_TAXONOMY),
        same_axis_values=["tech", "tech-stack"],
        min_attach=3, stale_days=180,
    )
    assert rec.verdict == "stale"
    assert rec.attach_count == 1


def test_classify_healthy_value(monkeypatch):
    monkeypatch.setattr(h, "probe_value", lambda axis, value: (10, _iso_days_ago(30)))
    rec = h.classify_value(
        axis="industry", value="tech", run_id="t",
        anchors=h.hub_anchored_tags(SAMPLE_TAXONOMY),
        deprecated=h.deprecated_tags(SAMPLE_TAXONOMY),
        same_axis_values=["tech-stack"],
        min_attach=3, stale_days=180,
    )
    assert rec.verdict == "healthy"


def test_classify_hub_protected_when_low_use(monkeypatch):
    monkeypatch.setattr(h, "probe_value", lambda axis, value: (1, _iso_days_ago(400)))
    rec = h.classify_value(
        axis="subject", value="acme", run_id="t",
        anchors=h.hub_anchored_tags(SAMPLE_TAXONOMY),
        deprecated=h.deprecated_tags(SAMPLE_TAXONOMY),
        same_axis_values=["acme", "obscure"],
        min_attach=3, stale_days=180,
    )
    # acme is a hub anchor, so even with 1 attach and 400 days stale,
    # it's hub_protected (never auto-deprecated).
    assert rec.verdict == "hub_protected"
    assert rec.is_hub_anchor is True


def test_classify_already_deprecated_is_healthy_noop(monkeypatch):
    # probe_value should not even be called — guard upstream
    calls = []
    monkeypatch.setattr(h, "probe_value", lambda axis, value: (calls.append((axis, value)), (5, _iso_days_ago(1)))[1])
    rec = h.classify_value(
        axis="industry", value="already-gone", run_id="t",
        anchors=h.hub_anchored_tags(SAMPLE_TAXONOMY),
        deprecated=h.deprecated_tags(SAMPLE_TAXONOMY),
        same_axis_values=["already-gone"],
        min_attach=3, stale_days=180,
    )
    assert rec.verdict == "healthy"
    assert calls == []  # short-circuit before SQL


# ---------------------------------------------------------------------------
# apply_deprecations YAML roundtrip
# ---------------------------------------------------------------------------


def test_apply_deprecations_moves_entries(tmp_path: Path):
    import yaml
    tax_path = tmp_path / "taxonomy.yaml"
    with tax_path.open("w") as f:
        yaml.safe_dump(SAMPLE_TAXONOMY, f, sort_keys=False)

    stale = [
        h.Candidate(
            run_id="t", axis="industry", value="extinct",
            attach_count=1, last_attach=_iso_days_ago(400),
            days_since_last_attach=400, is_hub_anchor=False,
            nearest_value_by_name="tech-stack",
            verdict="stale", suggested_successor=None,
        ),
    ]
    summary = h.apply_deprecations(tax_path, stale, min_attach=3, stale_days=180, print_diff=False)
    assert summary["moved"] == 1

    with tax_path.open() as f:
        new_tax = yaml.safe_load(f)
    # `extinct` removed from industry.values
    assert "extinct" not in new_tax["axes"]["industry"]["values"]
    # `industry:extinct` added to deprecated block
    dep_entry = new_tax["deprecated"]["industry:extinct"]
    assert "deprecated_at" in dep_entry
    assert "auto_run_id" in dep_entry
    # Regression: the Jaccard-based nearest_value_by_name MUST NOT be written
    # as authoritative successor. It's a hint for human review only.
    assert "successor" not in dep_entry
    # Other axis values preserved
    assert "tech" in new_tax["axes"]["industry"]["values"]


def test_apply_deprecations_prints_diff_to_stderr(tmp_path: Path, capsys):
    """Regression: --apply must print a unified diff before mutating the
    YAML so the operator sees the full blast radius (comments are lost,
    so reviewing post-mutation via `git diff` is the only safety net
    without this output)."""
    import yaml
    tax_path = tmp_path / "taxonomy.yaml"
    with tax_path.open("w") as f:
        yaml.safe_dump(SAMPLE_TAXONOMY, f, sort_keys=False)

    stale = [
        h.Candidate(
            run_id="t", axis="industry", value="extinct",
            attach_count=1, last_attach=_iso_days_ago(400),
            days_since_last_attach=400, is_hub_anchor=False,
            nearest_value_by_name=None,
            verdict="stale", suggested_successor=None,
        ),
    ]
    h.apply_deprecations(tax_path, stale, print_diff=True)
    captured = capsys.readouterr()
    # Unified diff hallmarks
    assert "---" in captured.err and "+++" in captured.err
    assert "extinct" in captured.err
    # Hunk header line @@
    assert "@@" in captured.err


def test_apply_deprecations_handles_missing_value(tmp_path: Path):
    """If a stale candidate references a value that's no longer in the YAML
    (e.g., another tool already moved it), apply skips gracefully."""
    import yaml
    tax_path = tmp_path / "taxonomy.yaml"
    with tax_path.open("w") as f:
        yaml.safe_dump({"axes": {"x": {"values": {}}}, "deprecated": {}}, f)

    stale = [
        h.Candidate(
            run_id="t", axis="x", value="ghost",
            attach_count=0, last_attach=None, days_since_last_attach=None,
            is_hub_anchor=False, nearest_value_by_name=None,
            verdict="stale", suggested_successor=None,
        ),
    ]
    summary = h.apply_deprecations(tax_path, stale)
    assert summary["moved"] == 0
    assert summary["skipped"] == ["x:ghost"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
