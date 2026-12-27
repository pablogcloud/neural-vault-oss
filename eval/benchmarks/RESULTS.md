# Neural Vault — Reproducible Benchmark Scorecard

- **Generated (UTC):** `2026-12-27T06:11:45+00:00`
- **Scope** — Sections 1 and 2 use the revised public fixtures. Sections 3 and 4 are historical runs from the previous source export. The original internal model alias is withheld. See the timestamp in each artifact section.
- **Environment:** Python `3.12.3` on `Linux 6.18.33.2-microsoft-standard-WSL2` (32 CPUs)
- **Tokenizer:** `tiktoken:o200k_base`
- **Artifact SHA-256:** `5c19317e43e7aa586920add7b8349dd38ca5d93a772bd732f4980e09aa122c59` (`eval/benchmarks/artifacts/latest.json`)

Neural Vault measurements use isolated databases. The scale test exercises SQLite, full-text search and graph traversal with vector search disabled. Results from other systems are references and use their own test conditions.

## 1. Skill Selection Token Savings (`o200k_base`)

| Benchmark Tier | Catalog Size | Prompts | Baseline Tokens | Selected (Top-1 / Top-3) | Token Savings (Top-1 / Top-3) | Recall@1 | Recall@3 | Precision@1 | Neg-Control Abstention | p50 / p95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cognitum Published Ref (12 skills) | 12 | 12 | 2,640 | 465 | 82.4% | n/a | n/a | n/a | n/a | n/a |
| **Neural Vault — Parity Tier** | 12 | 12 | 1,514.0 | 126.2 / 394.6 | **91.67%** / 73.94% | 100.0% | 100.0% | 100.0% | — | 20.01 / 21.76 ms |
| **Neural Vault — Real Scale Tier** | 72 | 50 (5 neg) | 6,742.0 | 91.6 / 274.0 | **98.64%** / 95.94% | 100.0% | 100.0% | 100.0% | 100.0% | 20.77 / 23.11 ms |

## 2. Closed-Loop Agent Memory Reliability

| Capability | Cases | Primary Metric | Secondary / Negative Control | Latency (p50 / p95) |
|---|---:|---|---|---:|
| Cross-Agent 1-Shot `problem -> solution` Recall | 20 | **100.0%** exact solution delivered | 100.0% problem/solution in top-3 | 25.03 / 40.84 ms |
| Stuck-Loop Rescue (`/stuck/check`) | 20 (+10 neg) | **100.0%** loop rescue hit rate | **100.0%** non-stuck specificity | 5.64 / 10.02 ms |
| Supersession & Temporal Freshness | 15 | **100.0%** canonical outranks deprecated | **100.0%** flagged/replaced | — |
| Review-Queue Isolation & Abstention | 15 pending / 20 OOD | **0.0%** pending leak rate (0/15) | **85.0%** honest `no_match` abstention | — |

## 3. Scale & Tail-Latency Stress Test

- **Synthetic Graph:** `50,000` notes, `298,565` synaptic links, `100` pending review notes
- **Storage & Memory:** `163.07 MB` SQLite WAL file, `189.9 MB` process RSS, `$0/mo` in external database fees for this local test. Hosting, electricity and model costs are excluded.

| Endpoint | Queries | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|---:|
| `POST /search/v2` | 50 | 109.25 | 151.93 | 166.73 | 107.23 |
| `POST /brief` | 25 | 806.82 | 1192.2 | 1262.46 | 831.9 |
| `POST /stuck/check` | 25 | 49.02 | 63.43 | 63.94 | 49.53 |
| `GET /review/queue?status=pending` | 25 | 81.39 | 90.46 | 91.13 | 79.87 |

## 4. LoCoMo Multi-Session Conversational Memory (Categories 1–4, 1,024-Token Cap)

- **Dataset:** `snap-research/locomo` (`locomo10.json`, SHA-256 `79fa87e90f040813...`)
- **Evaluated:** `1540` questions across `10` conversations | Max context observed: `1024` / `1024` tokens (avg `1014.1`)
- **Evidence Recall@1024:** **`74.88%`** (any-evidence hit: `82.01%`) | Retrieval p50/p95: `31.85 / 45.57 ms`

- **Reader / Judge Model:** `local-model-alias-withheld` / `local-model-alias-withheld`
- **Overall LLM-Judge Accuracy:** **`61.69%`** | Token-F1: `48.91%` | Strict Exact Match: `21.62%`

| System | LoCoMo Cat 1–4 Overall | Evidence Budget | Deployment |
|---|---:|---:|---|
| **Neural Vault (this run)** | **61.69%** | 1024 tokens | Self-hosted, with a separate reader and judge |
| Cognitum *Alexander* (unshipped experimental) | 66.3% | 1,024 tokens | Closed / experimental |
| Zep (published) | 64.5% | 1,024 tokens | Managed SaaS |
| Cognitum *Original Cognition* (shipped) | 50.3% | 1,024 tokens | Closed SaaS (`$9.99–$199/mo`) |
| Hindsight (published) | 15.5% | 1,024 tokens | Comparison baseline |

| LoCoMo Category | Questions | Evidence Recall@1024 | Any-Evidence Hit | Avg Context Tokens | Token F1 | LLM Judge Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| `cat1_multi_hop` | 282 | 47.06% | 75.18% | 1014.7 | 28.49% | **31.56%** |
| `cat2_temporal` | 321 | 79.36% | 82.24% | 1014.5 | 57.29% | **54.52%** |
| `cat3_open_domain` | 96 | 46.66% | 58.33% | 1015.1 | 18.91% | **40.62%** |
| `cat4_single_hop` | 841 | 85.71% | 86.92% | 1013.7 | 55.98% | **76.93%** |
