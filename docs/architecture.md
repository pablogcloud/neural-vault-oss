# Neural Vault Architecture

Neural Vault is a self-hosted, single-database memory server for AI coding agents. It exposes both a FastAPI REST surface (`:8100`) and a Streamable HTTP MCP server (`:3334`) backed by one SQLite WAL database (`brain.db`), local ONNX embeddings, and an interactive Three.js 3D Dither Galaxy Viewer.

---

## System Topology

![With the viewer enabled, Caddy routes HTTPS requests to the MCP server, REST API and viewer. The API and background workers share one SQLite database.](assets/architecture.svg)

### Core Components

| Component | Entrypoint / File | Responsibility |
| --- | --- | --- |
| **Workstation router** | `bin/vault config`, `bin/vault_agents/` | Locally compares user-confirmed models, plan costs, active limits and discounts. The [router bridge](agent-router-bundle.md) can use the recommendation before calling the memory service. |
| **Brain REST API** | `brain/main.py`, `brain/api/*` | Hybrid search (`/search/v2`), compact briefs (`/brief`), stuck rescue (`/stuck/check`), review & provenance (`/review/*`), sessions, playbooks, outcomes, discovery (`/.well-known/mcp.json`), browser auth (`/login`, `/auth/*`). |
| **MCP Server** | `brain/mcp_server.py` | Streamable HTTP MCP (`:3334`, plain JSON responses) for Claude Code, Codex, Cursor, Gemini CLI, OpenCode, and custom clients. |
| **Background Workers** | `brain/workers/scheduler.py` | Runs in a sibling process (`entrypoint.sh`) so ONNX/spaCy work never blocks HTTP requests: `embed_worker`, `link_worker`, `tier_worker`, `lint_worker`, `cluster_worker`, `pattern_worker`. |
| **Storage Engine** | `brain/database.py`, `brain/schema.sql`, `brain/migrate.py` | Single SQLite WAL file (`brain.db`) storing notes, FTS5 chunks, `vec_chunks_v2` 384-dim embeddings, typed synaptic links, recall ledger, outcomes, playbooks, and review metadata. |
| **3D Dither Viewer** | `viewer/index.html` | Three.js WebGL galaxy of memories with `OutputPass` tone mapping + 4x4 ordered Bayer dithering `ShaderPass`, cross-agent provenance inspector, and slide-over review & activity drawer. |

---

## Closed-Loop Memory Lifecycle

![A new note enters search automatically or after approval. Rejected notes stay hidden. A recall receipt links feedback to the result so it can affect future ranking.](assets/closed-loop-lifecycle.svg)

```mermaid
sequenceDiagram
    participant A as Agent A (e.g. Codex)
    participant B as Brain API + SQLite
    participant H as Human Reviewer (/viewer/)
    participant C as Agent B (e.g. Cursor)

    A->>B: session_insight / ingest (problem + fix)
    B->>B: Dedupe + temporal grounding + ONNX embed
    alt VAULT_APPROVAL_MODE=review
        B-->>H: Appears in /review/queue (hidden from recall)
        H->>B: POST /review/{id}/approve (or promote-skill)
    end
    C->>B: POST /search/v2 or /stuck/check
    B-->>C: Ranked approved notes + recall_event_id
    C->>B: POST /outcomes/report (helped=true, tokens_saved_est)
    B->>B: Update plasticity rank, freshness confirmation & provenance
```

---

## Hybrid Retrieval & Ranking (`/search/v2`)

Every search blends lexical and semantic recall in one local SQLite query path with zero external services:

1. **Query Sanitization (`brain/api/search.py`):** Strips punctuation and English stopwords when content tokens exist, while preserving quoted single-character or initial lookups (`"R"`, `"J. D."`) and returning `empty_query` on bare noise.
2. **Pre-Pool Review & Visibility Filtering:** Retracted, pending, and rejected notes are excluded *before* filling the BM25 (`limit * 3`) and vector (`vec_knn` padded) candidate pools, guaranteeing `0.0%` pending leak rate without crowding out approved hits.
3. **Reciprocal Rank Fusion (RRF) + Multi-Signal Scoring:** Combines FTS5 BM25 rank, `all-MiniLM-L6-v2` (384-dim ONNX) cosine similarity, freshness decay (`valid_until`), supersession boost (`supersedes` edge demotes obsolete notes and promotes replacements), and receipt-gated `note_outcomes` plasticity.
4. **No-Match Thresholding:** Results must clear `SEARCH_MIN_VEC_SIM` or `SEARCH_MIN_BM25_SCORE`; otherwise the endpoint explicitly returns `no_match: true` so agents do not hallucinate from weak matches.

---

## Typed Knowledge Graph & Provenance

- **Typed Edges (`links` table):** `solution_to`, `supersedes`, `applies_to`, `contradicts`, `derives_from`, and `related_to`, each with `effective_strength`, `traversal_count`, and `provenance`.
- **Cross-Agent Provenance (`notes.provenance` + `recall_ledger` + `note_outcomes`):** Canonicalizes machine suffixes (`codex-laptop` -> `codex`) while keeping exact session source strings in `sessions.source`. Every recall logs `caller_source`, `matched_ids`, and `latency_ms`, powering `GET /review/notes/{id}/usage` and `GET /review/activity`.
- **Never Hard-Delete (`retracted_at`):** Rejection (`POST /review/{id}/reject`) and cold retirement set `retracted_at` and `review_status = 'rejected'` instead of deleting rows. Rejected notes stay excluded from ordinary recall (`GET /notes/{id}` returns 404) while remaining inspectable by reviewers via `GET /review/notes/{id}`.

---

## 3D Dither Galaxy Viewer Pipeline

The browser viewer ([viewer/index.html](../viewer/index.html)) renders the knowledge graph as an interactive 3D WebGL scene:

1. **Data Load:** Fetches static `graph.json` when available, or live on-demand `GET /review/graph` on fresh self-hosted installs (proxied via `selfhost/Caddyfile.viewer`).
2. **Post-Processing Pass Order:** `RenderPass` -> `UnrealBloomPass` -> `OutputPass` (Reinhard tone mapping + linear-to-sRGB) -> custom 4x4 `BayerDitherShader` `ShaderPass` (configurable intensity slider persisted in `localStorage`).
3. **Interactive Controls:** Search spotlighting, category filters, freshness chips (`expiring` / `expired`), orphan filter, timeline growth scrubber, Note Inspector with live cross-agent provenance + `Promote to skill`, and the slide-over Review Queue & 30-Day Agent Activity drawer.
