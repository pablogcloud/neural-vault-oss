"""Hub nodes must not act as super-connectors during graph traversal.

Two lessons may share a hub without having any direct relationship. A
two-hop search must not return every lesson solely because of that hub.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from brain.api import search as search_mod  # noqa: E402
from brain.api.search import (  # noqa: E402
    HUB_TRAVERSAL_DEGREE,
    graph_neighbors,
)

HUB = "hub_behaviour"


def _fake_graph(monkeypatch, edges):
    """Serve `edges` (list of (source, target)) to search.read_query."""

    def read_query(sql, params=()):
        s = " ".join(sql.split()).lower()
        if "group by node_id" in s:
            # Batched degree query: params is the id list repeated twice.
            wanted = set(params)
            return [
                {
                    "node_id": nid,
                    "c": sum(1 for a, b in edges if a == nid or b == nid),
                }
                for nid in wanted
            ]
        nid = params[0]
        out = []
        for a, b in edges:
            if a == nid:
                out.append({"neighbor_id": b, "effective_strength": 0.5,
                            "relation": "derives_from"})
            elif b == nid:
                out.append({"neighbor_id": a, "effective_strength": 0.5,
                            "relation": "derives_from"})
        return out

    monkeypatch.setattr(search_mod, "read_query", read_query)


def _hub_graph(n_lessons):
    """One hub anchoring n lessons, plus one genuine lesson-to-note edge."""
    edges = [(f"lesson_{i}", HUB) for i in range(n_lessons)]
    edges.append(("lesson_0", "genuinely_related"))
    return edges


def test_hub_is_returned_but_not_expanded(monkeypatch):
    _fake_graph(monkeypatch, _hub_graph(HUB_TRAVERSAL_DEGREE + 50))

    got = asyncio.run(graph_neighbors("lesson_0", hops=2))
    ids = {n["note_id"] for n in got}

    assert HUB in ids, "the hub must still be reachable as a neighbour"
    assert "genuinely_related" in ids, "real neighbours must survive"
    assert "lesson_7" not in ids, "walking through the hub must not reach siblings"
    assert len(got) == 2, f"expected hub + real neighbour, got {len(got)}"


def test_low_degree_nodes_are_still_traversed(monkeypatch):
    """The barrier must not break ordinary two-hop traversal."""
    _fake_graph(monkeypatch, [("a", "b"), ("b", "c")])

    ids = {n["note_id"] for n in asyncio.run(graph_neighbors("a", hops=2))}

    assert ids == {"b", "c"}


def test_origin_node_is_always_expanded_even_if_it_is_a_hub(monkeypatch):
    """Asking for a hub's own neighbours must still work."""
    _fake_graph(monkeypatch, _hub_graph(HUB_TRAVERSAL_DEGREE + 50))

    # limit raised past the default so this measures expansion, not the cap
    got = asyncio.run(graph_neighbors(HUB, hops=1, limit=1000))

    assert len(got) == HUB_TRAVERSAL_DEGREE + 50


def test_limit_caps_results(monkeypatch):
    _fake_graph(monkeypatch, _hub_graph(HUB_TRAVERSAL_DEGREE + 50))

    got = asyncio.run(graph_neighbors(HUB, hops=1, limit=10))

    assert len(got) == 10


def test_barrier_threshold_is_not_hit_by_ordinary_notes(monkeypatch):
    """A note just under the threshold is still a normal, traversable node."""
    # degree of "busy" must land at THRESHOLD - 1: the n_* edges plus the one
    # to "beyond" all count toward it.
    edges = [(f"n_{i}", "busy") for i in range(HUB_TRAVERSAL_DEGREE - 2)]
    edges.append(("busy", "beyond"))
    _fake_graph(monkeypatch, edges)

    # limit raised past the default: every fixture edge has the same strength,
    # so the default cap of 100 would truncate "beyond" purely by insertion
    # order and mask whether traversal actually happened.
    ids = {
        n["note_id"]
        for n in asyncio.run(graph_neighbors("n_0", hops=2, limit=1000))
    }

    assert "beyond" in ids, "sub-threshold nodes must still be traversed"


def test_limit_is_clamped_to_a_sane_range(monkeypatch):
    """`limit=-1` would slice as [:-1] and return nearly everything."""
    _fake_graph(monkeypatch, _hub_graph(HUB_TRAVERSAL_DEGREE + 50))

    assert len(asyncio.run(graph_neighbors(HUB, hops=1, limit=-1))) == 1
    assert len(asyncio.run(graph_neighbors(HUB, hops=1, limit=0))) == 1

    huge = asyncio.run(graph_neighbors(HUB, hops=1, limit=10**9))
    assert len(huge) <= search_mod.MAX_NEIGHBOR_LIMIT


def test_degree_lookup_is_batched_not_per_node(monkeypatch):
    """One degree query per hop, not one per frontier node (was an N+1)."""
    calls = {"degree": 0}
    edges = _hub_graph(HUB_TRAVERSAL_DEGREE + 50)

    def read_query(sql, params=()):
        s = " ".join(sql.split()).lower()
        if "group by node_id" in s:
            calls["degree"] += 1
            wanted = set(params)
            return [
                {"node_id": n,
                 "c": sum(1 for a, b in edges if a == n or b == n)}
                for n in wanted
            ]
        nid = params[0]
        out = []
        for a, b in edges:
            if a == nid:
                out.append({"neighbor_id": b, "effective_strength": 0.5,
                            "relation": "derives_from"})
            elif b == nid:
                out.append({"neighbor_id": a, "effective_strength": 0.5,
                            "relation": "derives_from"})
        return out

    monkeypatch.setattr(search_mod, "read_query", read_query)

    asyncio.run(graph_neighbors(HUB, hops=2, limit=1000))

    # 2 hops => at most one batched degree query each, regardless of the
    # hundreds of nodes in the second frontier.
    assert calls["degree"] <= 2, f"expected batched lookups, got {calls['degree']}"
