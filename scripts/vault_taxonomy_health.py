#!/usr/bin/env python3
"""P6 — Taxonomy health: stale-tag deprecation report.

Identify axis values in docs/taxonomy.yaml that have fallen out of use and
propose them for deprecation. Pure SQL + YAML — no Sonnet calls, no
embeddings.

Stale criteria (all must hold):
  - attach_count < MIN_ATTACH (default 3)
  - now - max(created_at_of_notes_with_tag) > STALE_DAYS (default 180)
  - NOT referenced as primary_tag or secondary_tag in any hub
  - NOT already in the deprecated: block

With --apply, moves stale entries from axes.<axis>.values.<value> to
the deprecated: block in taxonomy.yaml and re-serializes. Operator is
responsible for committing the YAML change after review.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

LOG = logging.getLogger("vault-taxonomy-health")

MIN_ATTACH = 3
STALE_DAYS = 180

TAXONOMY_PATH = REPO_ROOT / "docs" / "taxonomy.yaml"
REPORT_PATH = REPO_ROOT / ".planning" / "vault-taxonomy-health.jsonl"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Candidate:
    run_id: str
    axis: str
    value: str
    attach_count: int
    last_attach: Optional[str]
    days_since_last_attach: Optional[int]
    is_hub_anchor: bool
    nearest_value_by_name: Optional[str]
    verdict: str  # "stale" | "healthy" | "hub_protected"
    suggested_successor: Optional[str]


# ---------------------------------------------------------------------------
# Taxonomy I/O
# ---------------------------------------------------------------------------


def load_taxonomy(path: Path = TAXONOMY_PATH) -> Dict[str, Any]:
    import yaml
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def collect_axis_values(taxonomy: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Return list of (axis, value) pairs across all axes."""
    pairs: List[Tuple[str, str]] = []
    axes = taxonomy.get("axes") or {}
    for axis_name, axis_spec in axes.items():
        values = (axis_spec or {}).get("values") or {}
        if not isinstance(values, dict):
            continue
        for value_name in values:
            pairs.append((axis_name, value_name))
    return pairs


def hub_anchored_tags(taxonomy: Dict[str, Any]) -> set:
    """Return the set of `axis:value` strings that any hub anchors,
    directly or indirectly. These are never auto-deprecated.

    Sources walked:
      1. hubs.*.primary_tag and hubs.*.secondary_tag — direct anchors.
      2. axes.*.values.*.regional_hub_overrides — if an axis value has
         any override mapping to a hub, the value itself is anchored
         (the routing entry is intent). This protects regional values
         even if the override hub is missing, renamed, or lacks a
         matching secondary_tag.
    """
    anchors: set = set()
    hubs = taxonomy.get("hubs") or {}
    for hub_spec in hubs.values():
        if not isinstance(hub_spec, dict):
            continue
        for key in ("primary_tag", "secondary_tag"):
            t = hub_spec.get(key)
            if isinstance(t, str):
                anchors.add(t)

    axes = taxonomy.get("axes") or {}
    for axis_name, axis_spec in axes.items():
        values = (axis_spec or {}).get("values") or {}
        if not isinstance(values, dict):
            continue
        for value_name, value_spec in values.items():
            if not isinstance(value_spec, dict):
                continue
            overrides = value_spec.get("regional_hub_overrides")
            if isinstance(overrides, dict) and any(
                v is not None for v in overrides.values()
            ):
                anchors.add(f"{axis_name}:{value_name}")
    return anchors


def deprecated_tags(taxonomy: Dict[str, Any]) -> set:
    """Return the set of `axis:value` strings already in the deprecated block.

    The deprecated block is keyed by `<axis>:<value>` strings — preserving that
    shape so this set lookup is direct."""
    deprecated = taxonomy.get("deprecated") or {}
    return set(deprecated.keys()) if isinstance(deprecated, dict) else set()


# ---------------------------------------------------------------------------
# Per-value SQL probe
# ---------------------------------------------------------------------------


def probe_value(axis: str, value: str) -> Tuple[int, Optional[str]]:
    """Returns (attach_count, last_attach_iso).

    Uses LIKE pattern `%"<axis>:<value>"%` against notes.tags JSON column.
    """
    from brain.database import read_query

    pattern = f'%"{axis}:{value}"%'
    rows = read_query(
        "SELECT COUNT(*) AS c, MAX(created_at) AS last_attach FROM notes WHERE tags LIKE ?",
        (pattern,),
    )
    if not rows:
        return 0, None
    row = rows[0]
    return int(row["c"] or 0), (row["last_attach"] if row["last_attach"] else None)


def days_since(iso: Optional[str]) -> Optional[int]:
    if not iso:
        return None
    try:
        # Tolerate Z suffix and absent timezone
        dt_str = iso.replace("Z", "+00:00")
        dt = datetime.fromisoformat(dt_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    delta = datetime.now(timezone.utc) - dt
    return int(delta.total_seconds() // 86400)


# ---------------------------------------------------------------------------
# Successor hint by name similarity
# ---------------------------------------------------------------------------


def _tokenize(s: str) -> set:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def suggest_name_successor(
    stale_value: str,
    same_axis_values: List[str],
) -> Optional[str]:
    """Pure-string hint: highest Jaccard overlap of token sets within same axis.

    Centroid-based successor suggestion is deferred; this string heuristic is
    a tiebreaker for human reviewers, not an authoritative recommendation.
    """
    target = _tokenize(stale_value)
    if not target:
        return None
    best: Optional[str] = None
    best_score = 0.0
    for v in same_axis_values:
        if v == stale_value:
            continue
        candidate_tokens = _tokenize(v)
        if not candidate_tokens:
            continue
        union = target | candidate_tokens
        if not union:
            continue
        score = len(target & candidate_tokens) / len(union)
        if score > best_score:
            best_score = score
            best = v
    return best if best_score > 0 else None


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def classify_value(
    *,
    axis: str,
    value: str,
    run_id: str,
    anchors: set,
    deprecated: set,
    same_axis_values: List[str],
    min_attach: int,
    stale_days: int,
) -> Candidate:
    full_tag = f"{axis}:{value}"
    if full_tag in deprecated:
        return Candidate(
            run_id=run_id, axis=axis, value=value, attach_count=0,
            last_attach=None, days_since_last_attach=None,
            is_hub_anchor=False, nearest_value_by_name=None,
            verdict="healthy",  # already deprecated; nothing to do
            suggested_successor=None,
        )

    attach, last = probe_value(axis, value)
    days = days_since(last)
    is_anchor = full_tag in anchors
    nearest = suggest_name_successor(value, same_axis_values)

    if is_anchor and (attach < min_attach or (days is not None and days > stale_days)):
        verdict = "hub_protected"
    elif attach < min_attach and (last is None or (days is not None and days > stale_days)):
        verdict = "stale"
    else:
        verdict = "healthy"

    return Candidate(
        run_id=run_id, axis=axis, value=value, attach_count=attach,
        last_attach=last, days_since_last_attach=days,
        is_hub_anchor=is_anchor, nearest_value_by_name=nearest,
        verdict=verdict,
        suggested_successor=None,  # reserved for future centroid-based suggestion
    )


def write_report(records: List[Candidate]) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(dataclasses.asdict(r)) + "\n")


# ---------------------------------------------------------------------------
# Apply mode — YAML mutation
# ---------------------------------------------------------------------------


def apply_deprecations(
    taxonomy_path: Path,
    stale: List[Candidate],
    reason_template: str = "auto-deprecated: <{} attaches and >{} days stale",
    min_attach: int = MIN_ATTACH,
    stale_days: int = STALE_DAYS,
    print_diff: bool = True,
) -> Dict[str, Any]:
    """Move each stale value from its axis.values block into the
    deprecated: block. Preserves yaml.safe_load round-trip — comments
    and key order are NOT preserved (PyYAML limitation). Operator should
    inspect the diff and commit.

    When `print_diff` is True (default), a unified diff is emitted to
    stderr before the file is replaced, so the operator can review the
    full blast radius even with comments lost.

    Returns a summary dict for the caller.
    """
    import difflib
    import yaml

    if not stale:
        return {"moved": 0}

    original_text = taxonomy_path.read_text(encoding="utf-8")
    data = yaml.safe_load(original_text) or {}

    axes = data.setdefault("axes", {})
    deprecated_block = data.setdefault("deprecated", {})
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    moved: List[str] = []
    skipped: List[str] = []
    for cand in stale:
        axis_block = axes.get(cand.axis) or {}
        values_block = axis_block.get("values") or {}
        if cand.value not in values_block:
            skipped.append(f"{cand.axis}:{cand.value}")
            continue
        values_block.pop(cand.value)
        # NOTE: deliberately NOT writing a `successor` field. The Jaccard
        # token heuristic in suggest_name_successor is a hint for human
        # reviewers, not authoritative taxonomy data; promoting it to
        # YAML would mislead downstream consumers. The nearest_value_by_name
        # remains in the per-run JSONL report for review.
        deprecated_block[f"{cand.axis}:{cand.value}"] = {
            "reason": reason_template.format(min_attach, stale_days),
            "deprecated_at": today,
            "auto_run_id": cand.run_id,
        }
        moved.append(f"{cand.axis}:{cand.value}")

    new_text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=88)
    if print_diff:
        diff = difflib.unified_diff(
            original_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"{taxonomy_path.name} (pre-apply)",
            tofile=f"{taxonomy_path.name} (post-apply)",
            n=3,
        )
        sys.stderr.write("".join(diff))
        sys.stderr.flush()

    tmp = taxonomy_path.with_suffix(".yaml.tmp")
    tmp.write_text(new_text, encoding="utf-8")
    tmp.replace(taxonomy_path)
    return {"moved": len(moved), "moved_tags": moved, "skipped": skipped}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    p = argparse.ArgumentParser(description="P6: taxonomy health & stale-tag report")
    p.add_argument("--apply", action="store_true",
                   help="mutate taxonomy.yaml — move stale values to the deprecated block")
    p.add_argument("--min-attach", type=int, default=MIN_ATTACH,
                   help=f"stale if attach_count < this (default {MIN_ATTACH})")
    p.add_argument("--stale-days", type=int, default=STALE_DAYS,
                   help=f"stale if last_attach > N days old (default {STALE_DAYS})")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    )

    run_id = f"taxhealth_{int(time.time())}"
    LOG.info("vault-taxonomy-health start | run_id=%s | apply=%s | min_attach=%d | stale_days=%d",
             run_id, args.apply, args.min_attach, args.stale_days)

    taxonomy = load_taxonomy()
    pairs = collect_axis_values(taxonomy)
    anchors = hub_anchored_tags(taxonomy)
    deprecated = deprecated_tags(taxonomy)
    LOG.info("axis values: %d | hub anchors: %d | already deprecated: %d",
             len(pairs), len(anchors), len(deprecated))

    # Group values by axis for the successor heuristic
    by_axis: Dict[str, List[str]] = {}
    for axis, value in pairs:
        by_axis.setdefault(axis, []).append(value)

    records: List[Candidate] = []
    for axis, value in pairs:
        rec = classify_value(
            axis=axis, value=value, run_id=run_id,
            anchors=anchors, deprecated=deprecated,
            same_axis_values=by_axis.get(axis, []),
            min_attach=args.min_attach, stale_days=args.stale_days,
        )
        records.append(rec)

    counts = {"stale": 0, "healthy": 0, "hub_protected": 0}
    for r in records:
        counts[r.verdict] = counts.get(r.verdict, 0) + 1

    write_report(records)

    LOG.info("verdicts: stale=%d healthy=%d hub_protected=%d",
             counts["stale"], counts["healthy"], counts["hub_protected"])
    print(f"\n## Taxonomy health (run {run_id})\n")
    print("### Stale (deprecation candidates)")
    stale = [r for r in records if r.verdict == "stale"]
    if not stale:
        print("- _(none)_\n")
    else:
        for r in stale:
            hint = r.nearest_value_by_name and f" | hint: {r.axis}:{r.nearest_value_by_name}"
            print(f"- `{r.axis}:{r.value}` — {r.attach_count} attach, last {r.days_since_last_attach}d ago{hint or ''}")
        print()

    print("### Hub-protected (low-use but anchors a hub)")
    protected = [r for r in records if r.verdict == "hub_protected"]
    for r in protected:
        print(f"- `{r.axis}:{r.value}` — {r.attach_count} attach")
    print(f"\n### Healthy: {counts['healthy']} values\n")

    if args.apply:
        if not stale:
            LOG.info("--apply requested but no stale candidates; taxonomy unchanged")
            return 0
        summary = apply_deprecations(
            TAXONOMY_PATH, stale,
            min_attach=args.min_attach, stale_days=args.stale_days,
        )
        LOG.info("APPLY moved=%d skipped=%d", summary["moved"], len(summary.get("skipped") or []))
        if summary["moved"]:
            LOG.info("taxonomy.yaml mutated — review the diff and commit. "
                     "yaml.safe_dump does NOT preserve comments; expect a "
                     "substantial whitespace/comment diff.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
