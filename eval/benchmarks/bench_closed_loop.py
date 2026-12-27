"""Benchmark 2: Closed-Loop Agent Memory Reliability Suite.

Proves the four reliability dimensions that separate a closed-loop agent memory
engine from flat vector RAG:
  1. Cross-agent one-shot problem -> solution recall (solution_to edge attachment).
  2. Stuck-loop rescue via /stuck/check (rescue hit rate + negative-control specificity).
  3. Supersession & temporal freshness (superseded_by canonical promotion + valid_until expiry).
  4. Review-queue isolation (0% pending leak rate) + honest out-of-domain abstention (no_match).
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

from fastapi.testclient import TestClient

from brain.main import app
from brain.utils.embeddings import build_embed_text
from eval.benchmarks.common import (
    env_metadata,
    insert_link,
    insert_note,
    isolated_vault,
    latency_summary,
    open_write_conn,
)

# 20 realistic problem -> solution pairs across software engineering stacks
PROBLEM_SOLUTION_CASES: List[Dict[str, str]] = [
    {
        "id": "ps01",
        "problem_title": "Caddy v2 redir /viewer/ 302 fails with matcher syntax error",
        "problem_body": "Using 'redir /viewer/ 302' inside a Caddy handle block throws unrecognized directive or parses /viewer/ as a path matcher.",
        "solution_title": "Always include wildcard matcher in Caddy v2 redir",
        "solution_body": "Write 'redir * /viewer/ 302' inside handle blocks and validate with caddy validate --config /etc/caddy/Caddyfile.",
        "query": "Caddy v2 redir /viewer/ 302 matcher syntax error inside handle block",
    },
    {
        "id": "ps02",
        "problem_title": "sqlite-vec 0.1.1 vec_chunks_v2 KNN throws OperationalError unknown error",
        "problem_body": "Querying sqlite-vec vec0 virtual table with k=15 fails intermittently with sqlite3.OperationalError: unknown error on specific embeddings.",
        "solution_title": "Retry sqlite-vec KNN with descending k fallback ladder",
        "solution_body": "Use brain/utils/vec_knn.py descending ladder (requested k -> preferred fallback -> 16, 8, 6, 4, 2, 1) to keep vector signal.",
        "query": "sqlite-vec vec_chunks_v2 OperationalError unknown error during KNN search",
    },
    {
        "id": "ps03",
        "problem_title": "PowerShell 5.1 breaks when chaining commands with &&",
        "problem_body": "Running 'git status && pytest' in Windows PowerShell 5.1 fails with The token '&&' is not a valid statement separator.",
        "solution_title": "Use semicolons and check LASTEXITCODE in PowerShell 5.1",
        "solution_body": "Separate commands with ';' in PowerShell 5.1 and pipe multi-line Python scripts via @' ... '@ | python - heredocs.",
        "query": "PowerShell 5.1 token && is not a valid statement separator",
    },
    {
        "id": "ps04",
        "problem_title": "FastAPI 502 Bad Gateway under concurrent ONNX embedding calls",
        "problem_body": "Calling synchronous ONNX inference inside async def FastAPI routes blocks the event loop and triggers 502 errors in Caddy.",
        "solution_title": "Offload ONNX inference and SQLite writes via asyncio.to_thread",
        "solution_body": "Wrap blocking embed() and database operations in asyncio.to_thread() or run workers in a separate scheduler process.",
        "query": "FastAPI 502 Bad Gateway when ONNX embedding blocks async event loop",
    },
    {
        "id": "ps05",
        "problem_title": "Prisma migrate dev wipes production tables on drift",
        "problem_body": "Running prisma migrate dev inside a production startup script prompts for a destructive reset when schema drift is detected.",
        "solution_title": "Run prisma migrate deploy in non-interactive production containers",
        "solution_body": "Always execute prisma migrate deploy in CI and production entrypoints; reserve migrate dev for local development only.",
        "query": "Prisma migrate dev tries to reset production database on drift",
    },
    {
        "id": "ps06",
        "problem_title": "Stripe webhook constructEvent rejects valid payload with signature mismatch",
        "problem_body": "Next.js or Express JSON body parser modifies whitespace before stripe.webhooks.constructEvent checks the HMAC header.",
        "solution_title": "Pass raw request buffer bytes to Stripe constructEvent",
        "solution_body": "Read raw bytes with await req.text() or express.raw({type: 'application/json'}) before calling stripe.webhooks.constructEvent.",
        "query": "Stripe webhook constructEvent fails HMAC signature mismatch",
    },
    {
        "id": "ps07",
        "problem_title": "SQLite FTS5 MATCH throws no such column on colon tokens",
        "problem_body": "Searching FTS5 chunks for 'kind:skill' or 'http://localhost' fails because FTS5 interprets the prefix before colon as a column name.",
        "solution_title": "Phrase-quote sanitized tokens before FTS5 MATCH",
        "solution_body": "Split query tokens, double-quote each token while escaping internal quotes, and join with OR before executing FTS5 MATCH.",
        "query": "SQLite FTS5 MATCH operational error no such column on colon query",
    },
    {
        "id": "ps08",
        "problem_title": "Docker container cannot reach host LiteLLM gateway on Linux",
        "problem_body": "Inside Linux Docker containers, localhost:4000 resolves to the container loopback instead of the host LiteLLM service.",
        "solution_title": "Map host.docker.internal via extra_hosts host-gateway",
        "solution_body": "Add extra_hosts: ['host.docker.internal:host-gateway'] in docker-compose.yml and bind LiteLLM to the bridge or tailnet IP.",
        "query": "Linux Docker container cannot reach host LiteLLM on localhost:4000",
    },
    {
        "id": "ps09",
        "problem_title": "Next.js hydration mismatch error on formatted local timestamps",
        "problem_body": "Rendering new Date().toLocaleString() during SSR produces UTC output on the server that mismatches the browser timezone.",
        "solution_title": "Format locale dates after mount or pass explicit timezone",
        "solution_body": "Render stable ISO UTC on initial SSR or defer locale formatting inside a client component useEffect / suppressHydrationWarning.",
        "query": "Next.js hydration mismatch error when rendering toLocaleString dates",
    },
    {
        "id": "ps10",
        "problem_title": "PostgreSQL CREATE INDEX blocks writes on 10M-row table",
        "problem_body": "Running plain CREATE INDEX acquires a SHARE lock that blocks all INSERT/UPDATE traffic for several minutes.",
        "solution_title": "Use CREATE INDEX CONCURRENTLY outside transaction blocks",
        "solution_body": "Run CREATE INDEX CONCURRENTLY with autocommit enabled so concurrent writes proceed without lock timeouts.",
        "query": "PostgreSQL CREATE INDEX locks table and blocks production writes",
    },
    {
        "id": "ps11",
        "problem_title": "Python isinstance(True, (int, float)) treats JSON booleans as numeric scores",
        "problem_body": "Validating LLM confidence scores with isinstance(val, (int, float)) accepts JSON true (1.0) and skips classifier fallback.",
        "solution_title": "Explicitly reject bool before numeric score validation",
        "solution_body": "Check 'if isinstance(value, bool): return None' before checking isinstance(value, (int, float)) and math.isfinite().",
        "query": "Python isinstance int float accepts JSON boolean true for confidence score",
    },
    {
        "id": "ps12",
        "problem_title": "SQLite WAL database corrupted after plain cp backup",
        "problem_body": "Copying brain.db with cp while writers hold active WAL frames produces a malformed disk image when restored.",
        "solution_title": "Use SQLite online backup API instead of filesystem cp",
        "solution_body": "Run python sqlite3 conn.backup(dst) or 'sqlite3 brain.db \".backup out.db\"' and verify PRAGMA integrity_check.",
        "query": "SQLite WAL database disk image malformed after cp backup",
    },
    {
        "id": "ps13",
        "problem_title": "Playwright test flakes clicking element during CSS transition",
        "problem_body": "Clicking a slide-over drawer button immediately after toggle fails intermittently because coordinates shift mid-animation.",
        "solution_title": "Use Playwright role locators and wait for stable visibility",
        "solution_body": "Target elements with getByRole and await expect(btn).toBeVisible() with reduced-motion enabled in test config.",
        "query": "Playwright click flakes on animated slide-over drawer button",
    },
    {
        "id": "ps14",
        "problem_title": "CORS preflight rejected when credentials include is paired with wildcard origin",
        "problem_body": "Browser blocks fetch with credentials: 'include' because Access-Control-Allow-Origin is '*' instead of the exact origin.",
        "solution_title": "Echo exact allowlisted Origin header with Vary Origin",
        "solution_body": "Check Origin against an explicit allowlist, return that exact origin string, and include Access-Control-Allow-Credentials: true.",
        "query": "CORS error credentials include with wildcard Access-Control-Allow-Origin",
    },
    {
        "id": "ps15",
        "problem_title": "SQLite LIKE query misses Unicode JSON-escaped note IDs",
        "problem_body": "Searching recall_ledger.matched_ids with raw non-ASCII note_id misses rows written by json.dumps(..., ensure_ascii=True).",
        "solution_title": "Match using json.dumps(note_id) with escaped LIKE wildcards",
        "solution_body": "Serialize the literal needle via json.dumps(note_id), escape %, _, and \\, and pass ESCAPE '\\' in the SQL LIKE clause.",
        "query": "SQLite LIKE query misses non-ASCII Unicode note IDs stored as JSON",
    },
    {
        "id": "ps16",
        "problem_title": "GitHub Actions checkout fails to push tags due to persist-credentials false",
        "problem_body": "A release workflow with persist-credentials: false cannot push release tags unless an explicit token is supplied.",
        "solution_title": "Keep persist-credentials false for PR tests and use scoped deploy token only for release",
        "solution_body": "Retain persist-credentials: false on all untrusted PR workflows and inject a minimal-scope token only inside protected release jobs.",
        "query": "GitHub Actions checkout persist-credentials false blocks release push",
    },
    {
        "id": "ps17",
        "problem_title": "Redis OOM crash when session cache grows unbounded",
        "problem_body": "Redis exceeds container memory limit and returns OOM command not allowed because maxmemory-policy defaults to noeviction.",
        "solution_title": "Set Redis maxmemory and allkeys-lru eviction policy with TTLs",
        "solution_body": "Configure maxmemory at 75% of container RAM with maxmemory-policy allkeys-lru and enforce jittered EX TTLs on every cache write.",
        "query": "Redis OOM command not allowed when cache memory limit reached",
    },
    {
        "id": "ps18",
        "problem_title": "Browser viewer XSS when rendering untrusted category names in sidebar",
        "problem_body": "Concatenating category labels into btn.innerHTML allows stored HTML tags in primary_tag to execute in the viewer.",
        "solution_title": "Escape all interpolated labels and colors with escapeHtml or textContent",
        "solution_body": "Wrap every dynamic label, category name, and style color with escapeHtml() or build DOM nodes via textContent.",
        "query": "viewer sidebar innerHTML stored XSS from database category label",
    },
    {
        "id": "ps19",
        "problem_title": "Kubernetes pods drop in-flight HTTP requests during rolling deploy",
        "problem_body": "Rolling updates return intermittent 502 errors because pods exit immediately on SIGTERM before kube-proxy updates iptables.",
        "solution_title": "Add preStop sleep hook and graceful HTTP drain on SIGTERM",
        "solution_body": "Configure a 5-second lifecycle preStop sleep, set terminationGracePeriodSeconds: 30, and stop accepting new sockets while draining active requests.",
        "query": "Kubernetes rolling deploy drops in-flight HTTP requests with 502 on SIGTERM",
    },
    {
        "id": "ps20",
        "problem_title": "Inventory totals double-count shared warehouse bins",
        "problem_body": "Online and store inventory feeds both include the same physical stock in shared warehouse bins.",
        "solution_title": "Deduplicate warehouse inventory by physical bin and SKU",
        "solution_body": "Group the latest stock records by physical bin ID and SKU before summing quantities across sales channels.",
        "query": "Warehouse inventory double-counted across store and online sales feeds",
    },
]

# 15 supersession + expiry pairs
SUPERSESSION_CASES: List[Dict[str, str]] = [
    {
        "id": f"sup{i:02d}",
        "old_title": f"Legacy {topic} configuration v1 (deprecated)",
        "old_body": f"Deprecated {topic} workflow using legacy v1 endpoint {token}_v1_endpoint with manual tokens.",
        "new_title": f"Canonical {topic} configuration v2 (current)",
        "new_body": f"Current canonical {topic} workflow replacing {token}_v1_endpoint with automated v2 pipeline {token}_v2_canonical.",
        "query": f"{topic} configuration {token}_v1_endpoint workflow",
    }
    for i, (topic, token) in enumerate(
        [
            ("vault deployment", "nvdeploy"),
            ("auth gateway", "authgw"),
            ("vector indexing", "vecidx"),
            ("session handoff", "sesshand"),
            ("billing webhook", "billhook"),
            ("caddy routing", "caddyrt"),
            ("prisma migration", "prismamig"),
            ("mcp discovery", "mcpdisc"),
            ("otel telemetry", "oteltel"),
            ("s3 presign", "s3presign"),
            ("redis failover", "redisfail"),
            ("k8s ingress", "k8sing"),
            ("terraform backend", "tfback"),
            ("playwright auth", "pwauth"),
            ("backup snapshot", "bksnap"),
        ],
        start=1,
    )
]

OUT_OF_DOMAIN_QUERIES: List[str] = [
    "photosynthesis chlorophyll thylakoid membrane calvin cycle",
    "renaissance florentine fresco pigment ultramarine lapis",
    "paleozoic trilobite cambrian explosion fossil strata",
    "beethoven ninth symphony choral finale tempo markings",
    "traditional japanese tea ceremony chasen bamboo whisk",
    "antarctic emperor penguin breeding season sea ice",
    "ancient mesopotamian cuneiform clay tablet accounting",
    "classical ballet pointe shoe satin ribbon rosin",
    "deep sea hydrothermal vent tube worm chemosynthesis",
    "icelandic volcanic basalt column geology rift valley",
    "medieval gothic flying buttress cathedral nave vaulting",
    "sourdough fermentation lactobacillus wild yeast crumb",
    "orbital mechanics hohmann transfer delta-v apogee",
    "botanical orchid epiphyte aerial root bark potting",
    "olympic decathlon javelin pole vault scoring tables",
    "baroque harpsichord quill plectrum temperament tuning",
    "amazon rainforest canopy macaw nesting hollow palm",
    "norse mythology yggdrasil bifrost edda manuscripts",
    "origami crane valley fold squash fold washi paper",
    "culinary french mother sauces bechamel veloute espagnole",
]


def run_benchmark(*, embed_mode: str = "onnx") -> Dict[str, Any]:
    with isolated_vault(embed_mode=embed_mode) as ctx:
        conn = open_write_conn(ctx["db_path"], has_sqlite_vec=ctx["has_sqlite_vec"])
        now = datetime.now(timezone.utc)
        old_iso = (now - timedelta(days=120)).isoformat(timespec="seconds")
        expired_date = (now - timedelta(days=30)).date().isoformat()
        fresh_iso = now.isoformat(timespec="seconds")

        # 1. Seed Problem -> Solution pairs (saved by codex, recalled by claude-code)
        for c in PROBLEM_SOLUTION_CASES:
            p_id = f"{c['id']}_problem"
            s_id = f"{c['id']}_solution"
            insert_note(
                conn,
                note_id=p_id,
                title=c["problem_title"],
                body=c["problem_body"],
                category="problem",
                tags=["kind:problem", "failed-path", "provenance:codex"],
                provenance="codex",
                embedding=ctx["embed"](build_embed_text(c["problem_title"], c["problem_body"])),
                vec_index=ctx["vec_index"],
                has_sqlite_vec=ctx["has_sqlite_vec"],
            )
            insert_note(
                conn,
                note_id=s_id,
                title=c["solution_title"],
                body=c["solution_body"],
                category="solution",
                tags=["kind:solution", "provenance:codex"],
                provenance="codex",
                embedding=ctx["embed"](build_embed_text(c["solution_title"], c["solution_body"])),
                vec_index=ctx["vec_index"],
                has_sqlite_vec=ctx["has_sqlite_vec"],
            )
            insert_link(conn, s_id, p_id, "solution_to", strength=0.95)

        # 2. Seed Supersession + Expiry pairs
        for sc in SUPERSESSION_CASES:
            old_id = f"{sc['id']}_old"
            new_id = f"{sc['id']}_new"
            insert_note(
                conn,
                note_id=old_id,
                title=sc["old_title"],
                body=sc["old_body"],
                category="procedure",
                tags=["kind:procedure"],
                provenance="claude-code",
                valid_until=expired_date,
                created_at=old_iso,
                embedding=ctx["embed"](build_embed_text(sc["old_title"], sc["old_body"])),
                vec_index=ctx["vec_index"],
                has_sqlite_vec=ctx["has_sqlite_vec"],
            )
            insert_note(
                conn,
                note_id=new_id,
                title=sc["new_title"],
                body=sc["new_body"],
                category="procedure",
                tags=["kind:procedure"],
                provenance="claude-code",
                created_at=fresh_iso,
                embedding=ctx["embed"](build_embed_text(sc["new_title"], sc["new_body"])),
                vec_index=ctx["vec_index"],
                has_sqlite_vec=ctx["has_sqlite_vec"],
            )
            insert_link(conn, old_id, new_id, "superseded_by", strength=0.95)

        # 3. Seed 15 pending unapproved notes (must NEVER leak into recall)
        pending_tokens: List[str] = []
        for idx in range(15):
            tok = f"quasar_pending_sentinel_{idx:02d}"
            pending_tokens.append(tok)
            insert_note(
                conn,
                note_id=f"pending_guard_{idx:02d}",
                title=f"Unreviewed candidate {tok}",
                body=f"This unapproved note contains secret canary {tok} and must not surface.",
                category="solution",
                tags=["kind:solution"],
                provenance="grok",
                review_status="pending",
                embedding=ctx["embed"](f"Unreviewed candidate {tok}"),
                vec_index=ctx["vec_index"],
                has_sqlite_vec=ctx["has_sqlite_vec"],
            )

        conn.commit()
        conn.close()

        client = TestClient(app)

        # --- Sub-test 1: Cross-agent one-shot problem -> solution recall ---
        ps_lat: List[float] = []
        ps_problem_or_solution_top3 = 0
        ps_solution_attached_or_top3 = 0
        for c in PROBLEM_SOLUTION_CASES:
            p_id = f"{c['id']}_problem"
            s_id = f"{c['id']}_solution"
            t0 = time.perf_counter()
            resp = client.post(
                "/search/v2",
                json={
                    "query": c["query"],
                    "limit": 3,
                    "caller_source": "claude-code",
                    "record_ledger": False,
                },
            )
            ps_lat.append((time.perf_counter() - t0) * 1000.0)
            assert resp.status_code == 200, resp.text
            hits = resp.json().get("results") or []
            hit_ids = [h["note_id"] for h in hits]
            attached_sol_ids = [
                sol["note_id"]
                for h in hits
                for sol in (h.get("resolved_by") or [])
            ]
            if p_id in hit_ids or s_id in hit_ids:
                ps_problem_or_solution_top3 += 1
            if s_id in hit_ids or s_id in attached_sol_ids:
                ps_solution_attached_or_top3 += 1

        # --- Sub-test 2: Stuck-loop rescue via /stuck/check ---
        stuck_lat: List[float] = []
        stuck_rescued = 0
        for idx, c in enumerate(PROBLEM_SOLUTION_CASES):
            t0 = time.perf_counter()
            resp = client.post(
                "/stuck/check",
                json={
                    "session_id": f"bench-stuck-{idx}",
                    "caller_source": "claude-code",
                    "events": [
                        {
                            "tool_name": "run_command",
                            "target": f"task_{c['id']}",
                            "error_sig": c["query"],
                            "succeeded": False,
                        }
                        for _ in range(3)
                    ],
                },
            )
            stuck_lat.append((time.perf_counter() - t0) * 1000.0)
            assert resp.status_code == 200, resp.text
            body = resp.json()
            rescue = body.get("rescue") or {}
            s_id = f"{c['id']}_solution"
            p_id = f"{c['id']}_problem"
            returned_ids = {
                n.get("note_id") or n.get("id")
                for bucket in ("notes", "workarounds", "skills")
                for n in (rescue.get(bucket) or [])
            }
            if body.get("stuck") is True and (
                s_id in returned_ids or p_id in returned_ids
            ):
                stuck_rescued += 1

        # Negative controls for /stuck/check: single non-repeating call (not stuck)
        stuck_neg_clean = 0
        for idx in range(10):
            resp = client.post(
                "/stuck/check",
                json={
                    "session_id": f"bench-notstuck-{idx}",
                    "caller_source": "codex",
                    "events": [
                        {
                            "tool_name": "run_command",
                            "target": f"ok_{idx}",
                            "error_sig": None,
                            "succeeded": True,
                        }
                    ],
                },
            )
            assert resp.status_code == 200, resp.text
            if resp.json().get("stuck") is False:
                stuck_neg_clean += 1

        # --- Sub-test 3: Supersession & temporal freshness ---
        sup_canonical_promoted = 0
        sup_flagged_or_fresh = 0
        for sc in SUPERSESSION_CASES:
            old_id = f"{sc['id']}_old"
            new_id = f"{sc['id']}_new"
            resp = client.post(
                "/search/v2",
                json={"query": sc["query"], "limit": 5, "record_ledger": False},
            )
            assert resp.status_code == 200, resp.text
            hits = resp.json().get("results") or []
            ids = [h["note_id"] for h in hits]
            new_rank = ids.index(new_id) if new_id in ids else 999
            old_rank = ids.index(old_id) if old_id in ids else 999
            if new_id in ids and new_rank < old_rank:
                sup_canonical_promoted += 1
            old_hit = next((h for h in hits if h["note_id"] == old_id), None)
            if (old_hit is None and new_id in ids) or (
                old_hit is not None
                and (old_hit.get("superseded_by") == new_id or old_hit.get("freshness_state") == "expired")
            ):
                sup_flagged_or_fresh += 1

        # --- Sub-test 4: Review-queue zero-leak + out-of-domain abstention ---
        pending_leaks = 0
        for tok in pending_tokens:
            # Verify neither strict_match=False nor strict_match=True can surface a pending note.
            resp_loose = client.post(
                "/search/v2",
                json={"query": tok, "limit": 5, "strict_match": False, "record_ledger": False},
            )
            assert resp_loose.status_code == 200, resp_loose.text
            loose_ids = {h["note_id"] for h in (resp_loose.json().get("results") or [])}
            resp_strict = client.post(
                "/search/v2",
                json={"query": tok, "limit": 5, "strict_match": True, "record_ledger": False},
            )
            assert resp_strict.status_code == 200, resp_strict.text
            strict_ids = {h["note_id"] for h in (resp_strict.json().get("results") or [])}
            if any(nid.startswith("pending_guard_") for nid in (loose_ids | strict_ids)):
                pending_leaks += 1

        ood_abstained = 0
        for q in OUT_OF_DOMAIN_QUERIES:
            resp = client.post(
                "/search/v2",
                json={"query": q, "limit": 5, "strict_match": True, "record_ledger": False},
            )
            assert resp.status_code == 200, resp.text
            if resp.json().get("no_match") is True:
                ood_abstained += 1

        return {
            "benchmark": "closed_loop_reliability",
            "env": env_metadata(
                embed_backend=ctx["embed_backend"],
                vector_backend=ctx["vector_backend"],
            ),
            "metrics": {
                "cross_agent_oneshot_recall": {
                    "cases": len(PROBLEM_SOLUTION_CASES),
                    "problem_or_solution_top3_rate": round(
                        ps_problem_or_solution_top3 / len(PROBLEM_SOLUTION_CASES), 4
                    ),
                    "exact_solution_delivered_rate": round(
                        ps_solution_attached_or_top3 / len(PROBLEM_SOLUTION_CASES), 4
                    ),
                    "latency": latency_summary(ps_lat),
                },
                "stuck_loop_rescue": {
                    "stuck_cases": len(PROBLEM_SOLUTION_CASES),
                    "rescue_hit_rate": round(stuck_rescued / len(PROBLEM_SOLUTION_CASES), 4),
                    "negative_control_cases": 10,
                    "negative_control_specificity": round(stuck_neg_clean / 10, 4),
                    "latency": latency_summary(stuck_lat),
                },
                "supersession_and_freshness": {
                    "cases": len(SUPERSESSION_CASES),
                    "canonical_outranks_superseded_rate": round(
                        sup_canonical_promoted / len(SUPERSESSION_CASES), 4
                    ),
                    "stale_or_superseded_handled_rate": round(
                        sup_flagged_or_fresh / len(SUPERSESSION_CASES), 4
                    ),
                },
                "review_gating_and_abstention": {
                    "pending_notes_tested": len(pending_tokens),
                    "pending_leak_count": pending_leaks,
                    "pending_leak_rate": round(pending_leaks / len(pending_tokens), 4),
                    "ood_queries_tested": len(OUT_OF_DOMAIN_QUERIES),
                    "honest_abstention_rate": round(
                        ood_abstained / len(OUT_OF_DOMAIN_QUERIES), 4
                    ),
                },
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Neural Vault closed-loop reliability benchmark")
    parser.add_argument("--embed-mode", default="onnx", choices=["onnx", "onnx-strict", "hash"])
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    result = run_benchmark(embed_mode=args.embed_mode)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
