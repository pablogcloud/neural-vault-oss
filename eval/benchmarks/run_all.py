"""Unified runner & Markdown scorecard generator for the 4-part Neural Vault eval suite.

Usage:
  python -m eval.benchmarks.run_all --only skills,closed_loop,scale
  python -m eval.benchmarks.run_all --only locomo --locomo-retrieval-only
  python -m eval.benchmarks.run_all --reader-model READER --judge-model JUDGE
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from eval.benchmarks import bench_closed_loop, bench_locomo, bench_scale, bench_skills
from eval.benchmarks.common import ARTIFACTS_DIR, env_metadata, sha256_file


def render_results_markdown(bundle: Dict[str, Any], artifact_sha: str) -> str:
    env = bundle.get("env") or {}
    lines: List[str] = [
        "# Neural Vault — Reproducible Benchmark Scorecard",
        "",
        f"- **Generated (UTC):** `{env.get('timestamp_utc', 'unknown')}`",
        f"- **Git Commit:** `{env.get('git_sha', 'unknown')}`",
        f"- **Environment:** Python `{env.get('python')}` on `{env.get('os')}` ({env.get('cpu_count')} CPUs)",
        f"- **Tokenizer:** `{env.get('tokenizer')}`",
        f"- **Artifact SHA-256:** `{artifact_sha}` (`eval/benchmarks/artifacts/latest.json`)",
        "",
        "Neural Vault measurements use isolated databases. The scale test exercises SQLite, full-text search and graph traversal with vector search disabled. Results from other systems are references and use their own test conditions.",
        "",
    ]

    skills = bundle.get("skills")
    if skills:
        t12 = skills["tiers"]["cognitum_parity_12"]
        t60 = skills["tiers"]["real_scale_60"]
        lines.extend(
            [
                "## 1. Skill Selection Token Savings (`o200k_base`)",
                "",
                "| Benchmark Tier | Catalog Size | Prompts | Baseline Tokens | Selected (Top-1 / Top-3) | Token Savings (Top-1 / Top-3) | Recall@1 | Recall@3 | Precision@1 | Neg-Control Abstention | p50 / p95 Latency |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                "| Cognitum Published Ref (12 skills) | 12 | 12 | 2,640 | 465 | 82.4% | n/a | n/a | n/a | n/a | n/a |",
                f"| **Neural Vault — Parity Tier** | {t12['skill_count']} | {t12['prompt_count']} | {t12['baseline_tokens_per_prompt']:,.1f} | {t12.get('selected_tokens_top1', 0):,.1f} / {t12['selected_tokens_per_prompt']:,.1f} | **{t12.get('token_savings_top1_pct', 0):.2f}%** / {t12['token_savings_pct']:.2f}% | {t12['recall_at_1']*100:.1f}% | {t12['recall_at_3']*100:.1f}% | {t12.get('precision_at_1', 0)*100:.1f}% | — | {t12['latency']['p50_ms']} / {t12['latency']['p95_ms']} ms |",
                f"| **Neural Vault — Real Scale Tier** | {t60['skill_count']} | {t60['prompt_count']} (5 neg) | {t60['baseline_tokens_per_prompt']:,.1f} | {t60.get('selected_tokens_top1', 0):,.1f} / {t60['selected_tokens_per_prompt']:,.1f} | **{t60.get('token_savings_top1_pct', 0):.2f}%** / {t60['token_savings_pct']:.2f}% | {t60['recall_at_1']*100:.1f}% | {t60['recall_at_3']*100:.1f}% | {t60.get('precision_at_1', 0)*100:.1f}% | {(t60['negative_control_abstention_rate'] or 0)*100:.1f}% | {t60['latency']['p50_ms']} / {t60['latency']['p95_ms']} ms |",
                "",
            ]
        )

    closed = bundle.get("closed_loop")
    if closed:
        m = closed["metrics"]
        ps = m["cross_agent_oneshot_recall"]
        st = m["stuck_loop_rescue"]
        su = m["supersession_and_freshness"]
        rg = m["review_gating_and_abstention"]
        lines.extend(
            [
                "## 2. Closed-Loop Agent Memory Reliability",
                "",
                "| Capability | Cases | Primary Metric | Secondary / Negative Control | Latency (p50 / p95) |",
                "|---|---:|---|---|---:|",
                f"| Cross-Agent 1-Shot `problem -> solution` Recall | {ps['cases']} | **{ps['exact_solution_delivered_rate']*100:.1f}%** exact solution delivered | {ps['problem_or_solution_top3_rate']*100:.1f}% problem/solution in top-3 | {ps['latency']['p50_ms']} / {ps['latency']['p95_ms']} ms |",
                f"| Stuck-Loop Rescue (`/stuck/check`) | {st['stuck_cases']} (+{st['negative_control_cases']} neg) | **{st['rescue_hit_rate']*100:.1f}%** loop rescue hit rate | **{st['negative_control_specificity']*100:.1f}%** non-stuck specificity | {st['latency']['p50_ms']} / {st['latency']['p95_ms']} ms |",
                f"| Supersession & Temporal Freshness | {su['cases']} | **{su['canonical_outranks_superseded_rate']*100:.1f}%** canonical outranks deprecated | **{su['stale_or_superseded_handled_rate']*100:.1f}%** flagged/replaced | — |",
                f"| Review-Queue Isolation & Abstention | {rg['pending_notes_tested']} pending / {rg['ood_queries_tested']} OOD | **{rg['pending_leak_rate']*100:.1f}%** pending leak rate ({rg['pending_leak_count']}/{rg['pending_notes_tested']}) | **{rg['honest_abstention_rate']*100:.1f}%** honest `no_match` abstention | — |",
                "",
            ]
        )

    scale = bundle.get("scale")
    if scale:
        ds = scale["dataset"]
        ep = scale["endpoints"]
        lines.extend(
            [
                "## 3. Scale & Tail-Latency Stress Test",
                "",
                f"- **Synthetic Graph:** `{ds['notes']:,}` notes, `{ds['edges_inserted']:,}` synaptic links, `{ds['pending_notes']}` pending review notes",
                f"- **Storage & Memory:** `{ds['db_size_mb']} MB` SQLite WAL file, `{ds['process_rss_mb']} MB` process RSS, `$0/mo` in external database fees for this local test. Hosting, electricity and model costs are excluded.",
                "",
                "| Endpoint | Queries | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) |",
                "|---|---:|---:|---:|---:|---:|",
                f"| `POST /search/v2` | {ep['search_v2']['count']} | {ep['search_v2']['p50_ms']} | {ep['search_v2']['p95_ms']} | {ep['search_v2']['p99_ms']} | {ep['search_v2']['mean_ms']} |",
                f"| `POST /brief` | {ep['brief']['count']} | {ep['brief']['p50_ms']} | {ep['brief']['p95_ms']} | {ep['brief']['p99_ms']} | {ep['brief']['mean_ms']} |",
                f"| `POST /stuck/check` | {ep['stuck_check']['count']} | {ep['stuck_check']['p50_ms']} | {ep['stuck_check']['p95_ms']} | {ep['stuck_check']['p99_ms']} | {ep['stuck_check']['mean_ms']} |",
                f"| `GET /review/queue?status=pending` | {ep['review_queue']['count']} | {ep['review_queue']['p50_ms']} | {ep['review_queue']['p95_ms']} | {ep['review_queue']['p99_ms']} | {ep['review_queue']['mean_ms']} |",
                "",
            ]
        )

    locomo = bundle.get("locomo")
    if locomo:
        ov = locomo["overall"]
        lines.extend(
            [
                "## 4. LoCoMo Multi-Session Conversational Memory (Categories 1–4, 1,024-Token Cap)",
                "",
                f"- **Dataset:** `snap-research/locomo` (`locomo10.json`, SHA-256 `{locomo['dataset']['sha256'][:16]}...`)",
                f"- **Evaluated:** `{ov['questions_evaluated']}` questions across `{ov['conversations_evaluated']}` conversations | Max context observed: `{ov['max_context_tokens_observed']}` / `{ov['token_budget']}` tokens (avg `{ov['avg_context_tokens']}`)",
                f"- **Evidence Recall@1024:** **`{ov['evidence_recall_pct']:.2f}%`** (any-evidence hit: `{ov['evidence_any_hit_pct']:.2f}%`) | Retrieval p50/p95: `{ov['retrieval_latency']['p50_ms']} / {ov['retrieval_latency']['p95_ms']} ms`",
                "",
            ]
        )
        if "llm_judge_accuracy_pct" in ov:
            em_label = (
                "Strict Exact Match"
                if ov.get("exact_match_mode") == "strict_normalized"
                else "Exact/Contains Match"
            )
            lines.extend(
                [
                    f"- **Reader / Judge Model:** `{ov.get('reader_model')}` / `{ov.get('judge_model')}`",
                    f"- **Overall LLM-Judge Accuracy:** **`{ov['llm_judge_accuracy_pct']:.2f}%`** | Token-F1: `{ov['token_f1_pct']:.2f}%` | {em_label}: `{ov['exact_match_pct']:.2f}%`",
                    "",
                    "| System | LoCoMo Cat 1–4 Overall | Evidence Budget | Deployment |",
                    "|---|---:|---:|---|",
                    f"| **Neural Vault (this run)** | **{ov['llm_judge_accuracy_pct']:.2f}%** | {ov['token_budget']} tokens | Self-hosted, with a separate reader and judge |",
                    "| Cognitum *Alexander* (unshipped experimental) | 66.3% | 1,024 tokens | Closed / experimental |",
                    "| Zep (published) | 64.5% | 1,024 tokens | Managed SaaS |",
                    "| Cognitum *Original Cognition* (shipped) | 50.3% | 1,024 tokens | Closed SaaS (`$9.99–$199/mo`) |",
                    "| Hindsight (published) | 15.5% | 1,024 tokens | Comparison baseline |",
                    "",
                ]
            )
        lines.extend(
            [
                "| LoCoMo Category | Questions | Evidence Recall@1024 | Any-Evidence Hit | Avg Context Tokens | Token F1 | LLM Judge Accuracy |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cat_key, cvals in locomo["by_category"].items():
            f1_s = f"{cvals['token_f1_pct']:.2f}%" if "token_f1_pct" in cvals else "—"
            jg_s = f"**{cvals['llm_judge_accuracy_pct']:.2f}%**" if "llm_judge_accuracy_pct" in cvals else "—"
            lines.append(
                f"| `{cat_key}` | {cvals['count']} | {cvals['evidence_recall_pct']:.2f}% | {cvals['evidence_any_hit_pct']:.2f}% | {cvals['avg_context_tokens']} | {f1_s} | {jg_s} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 4-part Neural Vault benchmark suite")
    parser.add_argument(
        "--only",
        default="skills,closed_loop,scale,locomo",
        help="Comma-separated list: skills,closed_loop,scale,locomo",
    )
    parser.add_argument("--embed-mode", default="onnx", choices=["onnx", "onnx-strict", "hash"])
    parser.add_argument("--scale-notes", type=int, default=50_000)
    parser.add_argument("--scale-edges", type=int, default=300_000)
    parser.add_argument("--scale-queries", type=int, default=50)
    parser.add_argument("--locomo-max-convs", type=int, default=None)
    parser.add_argument("--locomo-max-qs", type=int, default=None)
    parser.add_argument("--locomo-retrieval-only", action="store_true")
    parser.add_argument("--llm-base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:4000/v1"))
    parser.add_argument("--llm-api-key", default=os.environ.get("OPENAI_API_KEY", "local"))
    parser.add_argument("--reader-model", default="")
    parser.add_argument("--judge-model", default="")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--write-results-md", action="store_true")
    args = parser.parse_args()

    selected = {x.strip().lower() for x in args.only.split(",") if x.strip()}
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    latest_json = ARTIFACTS_DIR / "latest.json"

    # Preserve previously completed suites when running a subset
    bundle: Dict[str, Any] = {}
    if latest_json.exists():
        try:
            bundle = json.loads(latest_json.read_text(encoding="utf-8"))
        except Exception:
            bundle = {}

    bundle["env"] = env_metadata(embed_backend=args.embed_mode)

    if "skills" in selected:
        print("[1/4] Running Skill Selection Token Savings benchmark...")
        bundle["skills"] = bench_skills.run_benchmark(embed_mode=args.embed_mode)
        bundle["env"]["embed_backend"] = bundle["skills"]["env"]["embed_backend"]
        bundle["env"]["vector_backend"] = bundle["skills"]["env"]["vector_backend"]

    if "closed_loop" in selected:
        print("[2/4] Running Closed-Loop Reliability benchmark...")
        bundle["closed_loop"] = bench_closed_loop.run_benchmark(embed_mode=args.embed_mode)

    if "scale" in selected:
        print(f"[3/4] Running Scale & Tail-Latency benchmark ({args.scale_notes:,} notes / {args.scale_edges:,} edges)...")
        bundle["scale"] = bench_scale.run_benchmark(
            num_notes=args.scale_notes,
            num_edges=args.scale_edges,
            queries_per_endpoint=args.scale_queries,
        )

    if "locomo" in selected:
        print("[4/4] Running LoCoMo benchmark...")
        ckpt = ARTIFACTS_DIR / "locomo_checkpoint.jsonl"
        bundle["locomo"] = bench_locomo.run_benchmark(
            embed_mode=args.embed_mode,
            max_conversations=args.locomo_max_convs,
            max_questions=args.locomo_max_qs,
            llm_base_url=args.llm_base_url,
            llm_api_key=args.llm_api_key,
            reader_model=args.reader_model,
            judge_model=args.judge_model,
            concurrency=args.concurrency,
            retrieval_only=args.locomo_retrieval_only or not (args.reader_model and args.judge_model),
            checkpoint_path=ckpt,
        )

    bundle["updated_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    latest_json.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8", newline="\n")
    artifact_sha = sha256_file(latest_json)
    print(f"Wrote {latest_json} (sha256: {artifact_sha})")

    if args.write_results_md:
        md = render_results_markdown(bundle, artifact_sha)
        md_path = Path(__file__).resolve().parent / "RESULTS.md"
        md_path.write_text(md, encoding="utf-8", newline="\n")
        print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
