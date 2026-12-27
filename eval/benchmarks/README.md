# Neural Vault Evaluation & Benchmark Suite

Reproducible, isolated benchmarks that measure Neural Vault's live FastAPI routes, SQLite/FTS5/synaptic-graph storage, and ONNX `all-MiniLM-L6-v2` embeddings with exact `tiktoken` (`o200k_base`) token accounting and SHA-256 artifact receipts.

## Suites

1. **Skill Selection Token Savings (`eval/benchmarks/bench_skills.py`)**
   - **Parity Tier:** 12 skills, 12 realistic developer prompts.
   - **Real-Scale Tier:** 72 multi-domain skills, 50 prompts (45 in-domain + 5 out-of-domain negative controls).
   - Measures exact `o200k_base` baseline vs. selected tokens, token savings %, Recall@1, Recall@3, Precision@1, negative-control abstention rate, and p50/p95 ms latency.

2. **Closed-Loop Agent Memory Reliability (`eval/benchmarks/bench_closed_loop.py`)**
   - Cross-agent one-shot `problem -> solution` recall (`solution_to` edge attachment).
   - Stuck-loop rescue via `POST /stuck/check` (20 loop cases + 10 non-stuck negative controls).
   - Supersession and temporal freshness (`superseded_by` canonical promotion + expired `valid_until`).
   - Review-queue isolation (`0%` pending leak rate) and honest out-of-domain abstention (`no_match: true`).

3. **Scale & Tail-Latency Stress Test (`eval/benchmarks/bench_scale.py`)**
   - Synthesizes a 50,000-note / 300,000-edge SQLite WAL database (configurable via `--scale-notes` / `--scale-edges`).
   - Times warm queries against `POST /search/v2`, `POST /brief`, `POST /stuck/check`, and `GET /review/queue?status=pending`, plus DB size and process RSS. This test uses deterministic hash embeddings and disables vector lookup to isolate SQLite and graph work. The `$0/mo` entry covers only external database fees. Count your own server, energy and provider costs separately.

4. **LoCoMo Multi-Session Conversational Memory (`eval/benchmarks/bench_locomo.py`)**
   - Evaluates the public `snap-research/locomo` dataset (`locomo10.json`, 10 conversations, 1,540 answerable questions across Categories 1–4) under a strict `1,024`-token (`o200k_base`) evidence cap.
   - Ingests only raw dialog turns, speaker names, photo captions, and session timestamps (never gold summaries/observations), with deterministic ingest-time temporal grounding (`brain/utils/temporal_grounding.py`) and `precedes` synaptic edges.
   - Reports deterministic `Evidence Recall@1024`, `Token F1`, `Exact/Contains Match`, and `LLM-Judge Accuracy` by category.

## How to Reproduce

```bash
# Fast deterministic offline smoke tests (no ONNX model or LLM required)
pytest -q tests/test_eval_benchmarks.py

# Benchmarks 1-3 + LoCoMo 1,540-question retrieval pass (requires onnxruntime + tokenizers<1 + tiktoken)
python -m eval.benchmarks.run_all \
  --only skills,closed_loop,scale,locomo \
  --embed-mode onnx-strict \
  --locomo-retrieval-only \
  --write-results-md

# Optional. Set READER_MODEL and JUDGE_MODEL to names from your own local endpoint.
# Without both names the suite runs retrieval only.
python -m eval.benchmarks.run_all \
  --only locomo \
  --embed-mode onnx-strict \
  --llm-base-url http://127.0.0.1:4000/v1 \
  --reader-model "$READER_MODEL" \
  --judge-model "$JUDGE_MODEL" \
  --concurrency 3 \
  --write-results-md
```

Latest verified scorecard: [RESULTS.md](RESULTS.md) (backed by `eval/benchmarks/artifacts/latest.json`).
