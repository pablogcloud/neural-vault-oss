"""Unit tests for the v2 canonical graph generator.

Pure-unit: the module is loaded by path and fed an injected read_fn, so these
run under pytest without the brain package, a live DB, or a server.
"""
import importlib.util
import json
import os
import tempfile

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SPEC = importlib.util.spec_from_file_location(
    "regen_graph_canonical",
    os.path.join(_HERE, "scripts", "regen_graph_canonical.py"),
)
regen = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(regen)


def _fake_read_fn():
    """A read_fn that serves fixture rows keyed by the table in the SQL.

    The notes query also mentions `links` (in its aggregation subquery), so the
    dispatch checks `from notes` before `from links`.
    """
    notes = [
        {"id": "note-a", "title": "Note A", "category": "practice", "strength": 6.0,
         "updated_at": "2026-07-05T10:00:00", "created_at": "2026-01-02T09:00:00",
         "valid_until": "2026-12-31", "conn_count": 5},
        {"id": "note-b", "title": "Note B", "category": "subject", "strength": 3.0,
         "updated_at": "2025-01-01T10:00:00", "created_at": "2025-01-01T09:00:00",
         "valid_until": None, "conn_count": 3},
        {"id": "note-c", "title": "Note C", "category": "clusters", "strength": 1.0,
         "updated_at": None, "created_at": "2026-06-01T00:00:00",
         "valid_until": None, "conn_count": 0},  # pinned category: kept despite low degree
    ]
    personality = [
        {"id": "p1", "domain": "work", "key": "style", "confidence": 0.8,
         "last_reinforced": "2026-07-01T00:00:00", "first_seen": "2026-01-01T00:00:00"},
    ]
    toolbox = [
        {"id": "t1", "name": "ripgrep", "use_count": 42, "last_used": "2026-07-04T00:00:00"},
        {"id": "t2", "name": "never-used", "use_count": 0, "last_used": None},
    ]
    links = [
        {"source_id": "note-a", "target_id": "note-b", "relation": "related_to"},
        # dropped: endpoint not kept
        {"source_id": "note-a", "target_id": "missing", "relation": "related_to"},
    ]

    def read_fn(sql, params=()):
        s = sql.lower()
        if "from notes" in s:
            return [dict(r) for r in notes]
        if "from personality" in s:
            return [dict(r) for r in personality]
        if "from toolbox" in s:
            return [dict(r) for r in toolbox]
        if "from links" in s:
            return [dict(r) for r in links]
        raise AssertionError("unexpected query: " + sql)

    return read_fn


def _build():
    return regen.build_graph(_fake_read_fn())


def test_schema_version_and_meta():
    m = _build()["meta"]
    assert m["schema_version"] == 2
    assert m["layout"] == "precomputed"
    assert "T" in m["generated_at"]              # ISO8601
    assert m["has_toolbox_nodes"] is True
    assert isinstance(m["total_notes"], int)


def test_total_notes_matches_node_count():
    g = _build()
    assert g["meta"]["total_notes"] == len(g["nodes"])


def test_every_node_has_layout_coords():
    for nd in _build()["nodes"]:
        for c in ("x", "y", "z"):
            assert c in nd and isinstance(nd[c], float)


def test_every_node_has_created_and_valid_until_keys():
    for nd in _build()["nodes"]:
        assert "created" in nd
        assert "valid_until" in nd


def test_note_dates_derived_from_db():
    a = next(nd for nd in _build()["nodes"] if nd["id"] == "note-a")
    assert a["created"] == "2026-01-02"
    assert a["valid_until"] == "2026-12-31"


def test_toolbox_nodes_carry_use_count():
    tb = [nd for nd in _build()["nodes"] if nd["id"].startswith("toolbox:")]
    assert tb and all("use_count" in nd for nd in tb)
    assert next(nd for nd in tb if nd["id"] == "toolbox:t1")["use_count"] == 42
    # use_count is toolbox-only
    non_tb = [nd for nd in _build()["nodes"] if not nd["id"].startswith("toolbox:")]
    assert all("use_count" not in nd for nd in non_tb)


def test_seed_stability_identical_coords():
    a, b = _build(), _build()
    ca = {nd["id"]: (nd["x"], nd["y"], nd["z"]) for nd in a["nodes"]}
    cb = {nd["id"]: (nd["x"], nd["y"], nd["z"]) for nd in b["nodes"]}
    assert ca == cb


def test_layout_independent_of_node_order():
    """Coords must depend on the node/edge SET, not input (DB row) order."""
    ids = ["n%d" % i for i in range(60)]
    edges = [("n%d" % i, "n%d" % ((i * 7 + 1) % 60)) for i in range(60)]
    a, _ = regen.compute_layout_3d(list(ids), list(edges))
    b, _ = regen.compute_layout_3d(list(reversed(ids)), list(reversed(edges)))
    assert a == b


def test_layout_samples_zero_does_not_crash():
    ids = ["a", "b", "c"]
    coords, _ = regen.compute_layout_3d(ids, [("a", "b")], samples=0)
    assert set(coords) == set(ids)


def test_edges_filtered_to_kept_nodes():
    g = _build()
    ids = {nd["id"] for nd in g["nodes"]}
    for e in g["edges"]:
        assert e["source"] in ids and e["target"] in ids
    assert not any(e["target"] == "missing" for e in g["edges"])


def test_generate_writes_valid_json_atomically():
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "graph.json")
        regen.generate(out_path=out, read_fn=_fake_read_fn())
        with open(out) as f:
            g = json.load(f)
        assert g["meta"]["schema_version"] == 2
        assert g["nodes"] and all("x" in nd for nd in g["nodes"])
        # no leftover temp files from the atomic write
        assert [p for p in os.listdir(d)] == ["graph.json"]


def test_layout_world_scale_rms():
    # Unit-scale regression: pooled per-axis RMS of generated coordinates must
    # stay normalized to LAYOUT_TARGET_RMS, rather than depending on graph size.
    g = _build()
    vals = [nd[c] for nd in g["nodes"] for c in ("x", "y", "z")]
    rms = (sum(v * v for v in vals) / len(vals)) ** 0.5
    assert abs(rms - regen.LAYOUT_TARGET_RMS) / regen.LAYOUT_TARGET_RMS < 0.05


def test_telemetry_personality_rows_are_not_emitted_as_nodes():
    """Exclude active_topic_* session events from the graph."""
    notes = [
        {"id": "note-a", "title": "Note A", "category": "practice", "strength": 6.0,
         "updated_at": "2026-07-05T10:00:00", "created_at": "2026-01-02T09:00:00",
         "valid_until": None, "conn_count": 1},
    ]
    personality = [
        {"id": "identity_name", "domain": "identity", "key": "name",
         "confidence": 0.9, "last_reinforced": "2026-07-01", "first_seen": "2026-01-01"},
        {"id": "priorities_active_topic_pytest", "domain": "priorities",
         "key": "active_topic_pytest", "confidence": 0.5,
         "last_reinforced": "2026-07-01", "first_seen": "2026-01-01"},
    ]

    def read_fn(sql, params=()):
        s = sql.lower()
        if "from notes" in s:
            return [dict(r) for r in notes]
        if "from personality" in s:
            return [dict(r) for r in personality]
        return []

    graph = regen.build_graph(read_fn)
    pnodes = [n for n in graph["nodes"] if n.get("type") == "personality"]
    labels = [n["label"] for n in pnodes]

    assert labels == ["identity.name"], f"telemetry leaked into graph: {labels}"
    assert all("connections" not in n for n in pnodes), \
        "personality nodes must not claim a fake degree"
