"""Fast offline deterministic smoke tests for eval/benchmarks suite."""
from __future__ import annotations

from eval.benchmarks import bench_closed_loop, bench_scale, bench_skills
from eval.benchmarks.run_all import render_results_markdown


def test_skill_selection_benchmark_smoke():
    res = bench_skills.run_benchmark(embed_mode="hash")
    t12 = res["tiers"]["cognitum_parity_12"]
    t60 = res["tiers"]["real_scale_60"]
    assert t12["token_savings_pct"] >= 70.0
    assert t12["recall_at_3"] >= 0.90
    assert t60["token_savings_pct"] >= 85.0
    assert t60["recall_at_3"] >= 0.85
    assert t60["negative_control_abstention_rate"] >= 0.80


def test_closed_loop_reliability_benchmark_smoke():
    res = bench_closed_loop.run_benchmark(embed_mode="hash")
    m = res["metrics"]
    assert m["cross_agent_oneshot_recall"]["exact_solution_delivered_rate"] >= 0.90
    assert m["stuck_loop_rescue"]["rescue_hit_rate"] >= 0.85
    assert m["stuck_loop_rescue"]["negative_control_specificity"] == 1.0
    assert m["supersession_and_freshness"]["canonical_outranks_superseded_rate"] >= 0.85
    assert m["review_gating_and_abstention"]["pending_leak_rate"] == 0.0
    assert m["review_gating_and_abstention"]["honest_abstention_rate"] >= 0.90


def test_scale_benchmark_smoke_and_markdown_render():
    res = bench_scale.run_benchmark(
        num_notes=400,
        num_edges=1500,
        queries_per_endpoint=5,
        pending_notes=20,
    )
    assert res["dataset"]["notes"] == 400
    assert res["dataset"]["edges_inserted"] > 0
    assert res["endpoints"]["search_v2"]["hit_rate"] == 1.0
    md = render_results_markdown({"env": res["env"], "scale": res}, "deadbeef")
    assert "## 3. Scale & Tail-Latency Stress Test" in md
    assert "$0/mo" in md


def test_temporal_grounding_resolves_relative_dates():
    from brain.utils.temporal_grounding import ground_relative_dates, parse_anchor_date

    anchor = parse_anchor_date("1:56 pm on 8 May, 2023")
    assert anchor is not None and anchor.isoformat() == "2023-05-08"
    assert "7 May 2023" in ground_relative_dates("Yesterday I went to the group.", anchor)
    assert "2022" in ground_relative_dates("I painted a sunrise last year.", anchor)
    assert "June 2023" in ground_relative_dates("We plan to go camping next month.", anchor)
    assert "5 May 2023" in ground_relative_dates("I met them last Friday.", anchor)
    assert "5 May 2023" in ground_relative_dates("It happened 3 days ago.", anchor)
    # Ambiguous "this weekend" must not be forced to a future date.
    assert ground_relative_dates("I went hiking this weekend.", anchor) == "I went hiking this weekend."


def test_fts_single_char_and_strict_exact_match():
    from brain.api.search import _sanitize_fts_query
    from eval.benchmarks.bench_locomo import exact_match

    assert _sanitize_fts_query('"R"') == '"R"'
    assert _sanitize_fts_query('"R"?') == '"R"'
    assert _sanitize_fts_query('("R")') == '"R"'
    assert _sanitize_fts_query('"no," refunds') == '"refunds"'
    assert _sanitize_fts_query('"R" "..."') == '"R"'
    assert _sanitize_fts_query('"R" the') == '"R"'
    assert _sanitize_fts_query('"J. D."') == '"J" OR "D"'
    assert _sanitize_fts_query('"A. B."') == '"B"'
    assert _sanitize_fts_query(" x ") == ""
    assert exact_match("Not 7 May 2023", "7 May 2023") == 0.0
    assert exact_match("7 May, 2023", "7 May 2023") == 1.0
