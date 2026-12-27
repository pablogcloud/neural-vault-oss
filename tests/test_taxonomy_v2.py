# tests/test_taxonomy_v2.py
"""Guards for the v2 taxonomy: the kind axis is present, complete, and the
sole primary axis, and it round-trips through the real loader/validator."""
from __future__ import annotations

from brain.utils.classification import (
    category_for_primary_tag,
    load_taxonomy,
)

EXPECTED_KINDS = {
    "solution", "problem", "finding", "implementation", "lesson", "reference",
    "decision", "plan", "entity", "tool", "insight", "cluster", "artifact",
    "unsorted",
}


def test_taxonomy_v2_loads():
    tax = load_taxonomy(force=True)
    assert tax.version == 2


def test_kind_axis_complete():
    tax = load_taxonomy(force=True)
    assert "kind" in tax.axes
    assert EXPECTED_KINDS.issubset(set(tax.axes["kind"]["values"].keys()))


def test_kind_is_sole_primary_axis():
    tax = load_taxonomy(force=True)
    assert tax.primary_eligible_axes == ["kind"]  # subject/industry/practice demoted


def test_kind_tags_validate_and_derive_category():
    tax = load_taxonomy(force=True)
    for kind in EXPECTED_KINDS:
        tag = f"kind:{kind}"
        assert tag in tax.all_tags                       # classifier will accept it
        assert category_for_primary_tag(tag) == kind      # category is the value
