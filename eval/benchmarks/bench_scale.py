"""Benchmark 3: Large-Scale SQLite Stress & Tail-Latency Benchmark.

Synthesizes a 50,000-note / 300,000-synaptic-edge Vault database (configurable
via --notes / --edges for fast CI smoke runs), switches to production WAL mode,
runs ANALYZE, and times real FastAPI calls across:
  - POST /search/v2 (hybrid BM25 + synaptic reranking + typed edges + freshness)
  - POST /brief     (session brief assembly)
  - POST /stuck/check (loop rescue)
  - GET  /review/queue (partial-index pending queue scan over 50k total notes)

Reports p50/p95/p99 latency (ms), DB size (MB), process RSS (MB), and assumed external database fees.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

from fastapi.testclient import TestClient

from brain.main import app
from eval.benchmarks.common import (
    env_metadata,
    isolated_vault,
    latency_summary,
)

DOMAINS = [
    ("postgres", "migration index deadlock vacuum wal checkpoint replication query plan"),
    ("nextjs", "router server action hydration suspense revalidate cache middleware cookie"),
    ("fastapi", "uvicorn asyncio event loop pydantic threadpool dependency middleware timeout"),
    ("docker", "compose healthcheck bridge network volume non-root capability log rotation"),
    ("caddy", "reverse proxy forward_auth acme tls wildcard redir upstream header"),
    ("sqlite", "fts5 bm25 wal pragma busy_timeout backup integrity_check partial index"),
    ("stripe", "webhook hmac signature constructEvent idempotency invoice subscription"),
    ("redis", "cache stampede jitter ttl eviction allkeys-lru mutex lease pipeline"),
    ("kubernetes", "readiness liveness probe sigterm prestop pdb ingress pod rollout"),
    ("playwright", "locator viewport console error mobile overflow storageState assertion"),
    ("security", "scrypt password session token csrf origin samesite xss sanitization"),
    ("onnx", "minilm embedding tokenizer cosine similarity quantization normalization"),
]

CATEGORIES = [
    "solution",
    "problem",
    "procedure",
    "lesson",
    "decision",
    "reference",
    "finding",
    "preference",
    "skill",
    "implementation",
]

RELATIONS = [
    "related_to",
    "cites",
    "supports",
    "refines",
    "solution_to",
    "applies_to",
    "co_occurs",
]


def _process_rss_mb() -> float:
    try:
        import psutil  # type: ignore

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_PMC),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            hproc = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024 * 1024), 1)
        except Exception:
            pass
    try:
        import resource  # type: ignore

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KB, macOS reports bytes
        return round(rss / (1024 * 1024) if rss > 10_000_000 else rss / 1024.0, 1)
    except Exception:
        return 0.0


def run_benchmark(
    *,
    num_notes: int = 50_000,
    num_edges: int = 300_000,
    queries_per_endpoint: int = 50,
    pending_notes: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    t_build_start = time.perf_counter()

    # Use hash embedder + disabled vector brute-force for pure SQLite/FTS5/graph stress
    # so 50k setup finishes in seconds while exercising the full SQL/FastAPI stack.
    with isolated_vault(embed_mode="hash", use_vector_index=False) as ctx:
        db_path = ctx["db_path"]
        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA cache_size=-65536")

        now = datetime.now(timezone.utc)
        note_rows: List[tuple] = []
        chunk_rows: List[tuple] = []
        actual_pending = min(pending_notes, max(1, num_notes // 10))

        for i in range(num_notes):
            dom_name, dom_words = DOMAINS[i % len(DOMAINS)]
            cat = CATEGORIES[i % len(CATEGORIES)]
            nid = f"scale_{i:06d}"
            created = (now - timedelta(hours=i % 4320)).isoformat(timespec="seconds")
            rev_status = "pending" if i < actual_pending else "approved"
            tags = [f"kind:{cat}", f"domain:{dom_name}", f"provenance:agent_{i % 4}"]
            words = dom_words.split()
            title = f"{dom_name.title()} {cat} #{i}: {words[i % len(words)]} guide"
            body = (
                f"Operational {cat} note {i} for {dom_name} subsystem covering {dom_words}. "
                f"Verified build artifact ref_{i % 997} and rollback check step_{i % 31}."
            )
            note_rows.append(
                (
                    nid,
                    title,
                    cat,
                    body,
                    json.dumps(tags),
                    round(3.0 + (i % 7) * 0.5, 1),
                    created,
                    created,
                    f"agent_{i % 4}",
                    rev_status,
                )
            )
            chunk_rows.append((nid, title, body, " ".join(tags)))
            if len(note_rows) >= 5000:
                conn.executemany(
                    """INSERT INTO notes
                         (id, title, category, body, tags, strength, created_at, updated_at,
                          provenance, review_status)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    note_rows,
                )
                conn.executemany(
                    "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
                    chunk_rows,
                )
                note_rows.clear()
                chunk_rows.clear()

        if note_rows:
            conn.executemany(
                """INSERT INTO notes
                     (id, title, category, body, tags, strength, created_at, updated_at,
                      provenance, review_status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                note_rows,
            )
            conn.executemany(
                "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
                chunk_rows,
            )

        # Bulk-insert realistic power-law + cluster synaptic edges
        edge_rows: List[tuple] = []
        now_iso = now.isoformat(timespec="seconds")
        for e in range(num_edges):
            src_i = rng.randrange(num_notes)
            # 60% local cluster edges, 40% cross-domain edges
            if e % 5 < 3:
                dst_i = (src_i + rng.randint(1, 32)) % num_notes
            else:
                dst_i = rng.randrange(num_notes)
            if src_i == dst_i:
                dst_i = (dst_i + 1) % num_notes
            rel = RELATIONS[e % len(RELATIONS)]
            strength = round(0.4 + (e % 6) * 0.1, 2)
            edge_rows.append(
                (
                    f"scale_{src_i:06d}",
                    f"scale_{dst_i:06d}",
                    rel,
                    strength,
                    strength,
                    now_iso,
                )
            )
            if len(edge_rows) >= 20_000:
                conn.executemany(
                    """INSERT OR IGNORE INTO links
                         (source_id, target_id, relation, base_strength, reinforcement,
                          effective_strength, decay_factor, traversal_count, created_at,
                          provenance, evidence_json)
                       VALUES (?, ?, ?, ?, 0.0, ?, 1.0, 0, ?, 'embedding', '{}')""",
                    edge_rows,
                )
                edge_rows.clear()
        if edge_rows:
            conn.executemany(
                """INSERT OR IGNORE INTO links
                     (source_id, target_id, relation, base_strength, reinforcement,
                      effective_strength, decay_factor, traversal_count, created_at,
                      provenance, evidence_json)
                   VALUES (?, ?, ?, ?, 0.0, ?, 1.0, 0, ?, 'embedding', '{}')""",
                edge_rows,
            )

        actual_edges = conn.execute("SELECT COUNT(*) FROM links").fetchone()[0]
        conn.commit()
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("ANALYZE")
        conn.commit()
        conn.close()

        build_seconds = round(time.perf_counter() - t_build_start, 2)
        db_size_mb = round(db_path.stat().st_size / (1024 * 1024), 2)

        client = TestClient(app)

        # Warm up SQLite page cache
        for dom_name, dom_words in DOMAINS[:3]:
            client.post(
                "/search/v2",
                json={"query": f"{dom_name} {dom_words.split()[0]}", "limit": 5, "record_ledger": False},
            )

        # 1. /search/v2 latency
        search_lat: List[float] = []
        search_hits_nonempty = 0
        for i in range(queries_per_endpoint):
            dom_name, dom_words = DOMAINS[i % len(DOMAINS)]
            words = dom_words.split()
            q = f"{dom_name} {words[i % len(words)]} {words[(i + 2) % len(words)]}"
            t0 = time.perf_counter()
            r = client.post(
                "/search/v2",
                json={"query": q, "limit": 5, "record_ledger": False},
            )
            search_lat.append((time.perf_counter() - t0) * 1000.0)
            assert r.status_code == 200, r.text
            if r.json().get("results"):
                search_hits_nonempty += 1

        # 2. /brief latency
        brief_lat: List[float] = []
        for i in range(min(queries_per_endpoint, 25)):
            dom_name, _ = DOMAINS[i % len(DOMAINS)]
            t0 = time.perf_counter()
            r = client.post("/brief", json={"scope": dom_name, "limit": 10})
            brief_lat.append((time.perf_counter() - t0) * 1000.0)
            assert r.status_code == 200, r.text

        # 3. /stuck/check latency
        stuck_lat: List[float] = []
        for i in range(min(queries_per_endpoint, 25)):
            dom_name, dom_words = DOMAINS[i % len(DOMAINS)]
            t0 = time.perf_counter()
            r = client.post(
                "/stuck/check",
                json={
                    "session_id": f"scale-stuck-{i}",
                    "caller_source": "benchmark",
                    "events": [
                        {
                            "tool_name": "run_command",
                            "target": f"{dom_name}.py",
                            "error_sig": f"{dom_name} {dom_words.split()[0]} error",
                            "succeeded": False,
                        }
                        for _ in range(3)
                    ],
                },
            )
            stuck_lat.append((time.perf_counter() - t0) * 1000.0)
            assert r.status_code == 200, r.text

        # 4. /review/queue latency (uses idx_notes_review_pending partial index)
        review_lat: List[float] = []
        for _ in range(min(queries_per_endpoint, 25)):
            t0 = time.perf_counter()
            r = client.get("/review/queue?status=pending&limit=50")
            review_lat.append((time.perf_counter() - t0) * 1000.0)
            assert r.status_code == 200, r.text
            assert len(r.json().get("items") or []) == min(50, actual_pending)

        return {
            "benchmark": "scale_and_latency",
            "env": env_metadata(
                embed_backend=ctx["embed_backend"],
                vector_backend="bm25+synaptic-graph (sqlite-wal)",
            ),
            "dataset": {
                "notes": num_notes,
                "edges_requested": num_edges,
                "edges_inserted": actual_edges,
                "pending_notes": actual_pending,
                "build_seconds": build_seconds,
                "db_size_mb": db_size_mb,
                "process_rss_mb": _process_rss_mb(),
                "marginal_monthly_cost_usd": 0.0,
            },
            "endpoints": {
                "search_v2": {
                    **latency_summary(search_lat),
                    "hit_rate": round(search_hits_nonempty / max(1, queries_per_endpoint), 4),
                },
                "brief": latency_summary(brief_lat),
                "stuck_check": latency_summary(stuck_lat),
                "review_queue": latency_summary(review_lat),
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Neural Vault scale & tail-latency benchmark")
    parser.add_argument("--notes", type=int, default=50_000)
    parser.add_argument("--edges", type=int, default=300_000)
    parser.add_argument("--queries", type=int, default=50)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    result = run_benchmark(
        num_notes=args.notes,
        num_edges=args.edges,
        queries_per_endpoint=args.queries,
    )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    print(json.dumps({"dataset": result["dataset"], "endpoints": result["endpoints"]}, indent=2))


if __name__ == "__main__":
    main()
