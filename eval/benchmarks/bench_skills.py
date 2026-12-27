"""Benchmark 1: Skill Selection Token Savings & Retrieval Accuracy.

Evaluates Neural Vault's /search/v2 (category='skill', strict_match=True) on:
  Tier A (Cognitum parity): 12 developer skills (~2.6k tokens total), 12 coding prompts.
  Tier B (Real-world scale): 60 multi-domain developer skills (~13k tokens total),
                             50 prompts (45 in-domain + 5 out-of-domain negative controls).

Measures exact o200k_base tokens injected vs. full-catalog baseline, Recall@1,
Recall@3, Precision@3, negative-control abstention rate, and p50/p95 ms latency.
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Any, Dict, List

from fastapi.testclient import TestClient

from brain.main import app
from brain.utils.embeddings import build_embed_text
from eval.benchmarks.common import (
    count_tokens,
    env_metadata,
    insert_note,
    isolated_vault,
    latency_summary,
    open_write_conn,
)

# 60 realistic multi-domain engineering skills.
# The first 12 form the Cognitum-parity tier (12 skills, ~2.6k o200k_base tokens).
SKILLS_CATALOG: List[Dict[str, Any]] = [
    # --- Tier A (12 core skills) ---
    {
        "id": "skill_nextjs_app_router",
        "title": "Next.js App Router Server Actions and Caching",
        "domain": "frontend",
        "body": (
            "Use Server Components by default in Next.js App Router. Mark client components "
            "explicitly with 'use client' only at leaf boundaries that require browser events, "
            "useState, or useEffect. For mutations, define 'use server' actions that validate "
            "input with Zod, perform authorization checks before mutating PostgreSQL, and call "
            "revalidateTag() or revalidatePath() so stale RSC payloads never serve outdated rows. "
            "Never call cookies() or headers() inside a static route without wrapping dynamic "
            "subtrees in Suspense. Set cache: 'no-store' for user-scoped fetches, and prefer "
            "unstable_cache with explicit tag keys for shared catalog reads. Verify production "
            "builds with next build and inspect route output to confirm static vs dynamic rendering."
        ),
        "tags": ["skill_path:skills/nextjs-app-router/SKILL.md", "nextjs", "react", "rsc"],
    },
    {
        "id": "skill_prisma_migrations",
        "title": "Prisma PostgreSQL Zero-Downtime Schema Migrations",
        "domain": "database",
        "body": (
            "Follow expand-and-contract migrations on live PostgreSQL tables managed by Prisma. "
            "Never drop or rename a column in one release while older application replicas still "
            "query it. First add nullable columns or new tables with prisma migrate dev --create-only, "
            "inspect the generated SQL for table locks, and add CREATE INDEX CONCURRENTLY outside "
            "transaction blocks where PostgreSQL requires it. Backfill existing rows in small batches "
            "of 5,000 rows with sleep intervals to prevent WAL bloat and replication lag. In CI and "
            "production containers run prisma migrate deploy instead of migrate dev or db push. "
            "Verify pg_stat_activity for blocked locks before promoting the release."
        ),
        "tags": ["skill_path:skills/prisma-migrations/SKILL.md", "prisma", "postgres", "sql"],
    },
    {
        "id": "skill_fastapi_async",
        "title": "FastAPI Async Event Loop and SQLite Threading Discipline",
        "domain": "backend",
        "body": (
            "Never execute blocking CPU work, synchronous HTTP calls, or heavy SQLite writes "
            "directly inside async def FastAPI route handlers. Blocking the asyncio event loop "
            "causes upstream reverse proxies such as Caddy or Nginx to return 502 Bad Gateway under "
            "load. Offload synchronous database queries or ONNX inference with asyncio.to_thread() "
            "or define plain def endpoints so Starlette dispatches them to the bounded threadpool. "
            "Enable WAL mode, synchronous=NORMAL, and busy_timeout=5000 on SQLite connections, and "
            "use one connection per thread via threading.local(). Validate all request bodies with "
            "Pydantic models using explicit max_length and ge/le bounds."
        ),
        "tags": ["skill_path:skills/fastapi-async/SKILL.md", "fastapi", "python", "asyncio"],
    },
    {
        "id": "skill_docker_compose_hardening",
        "title": "Docker Compose Production Hardening and Healthchecks",
        "domain": "infra",
        "body": (
            "Bind internal backend containers to 127.0.0.1 or a private bridge network instead of "
            "0.0.0.0 so only the reverse proxy touches the public interface. Pin base image digests "
            "or minor versions, drop Linux capabilities with cap_drop: [ALL], set no-new-privileges, "
            "and run services as a non-root UID. Define explicit healthcheck probes with start_period "
            "and retries, and wire depends_on with condition: service_healthy so workers wait until "
            "the API schema migration finishes. Mount secrets via read-only files or env_file excluded "
            "from git, and configure json-file log rotation with max-size and max-file limits."
        ),
        "tags": ["skill_path:skills/docker-hardening/SKILL.md", "docker", "compose", "containers"],
    },
    {
        "id": "skill_caddy_reverse_proxy",
        "title": "Caddy v2 Reverse Proxy, forward_auth, and TLS Routing",
        "domain": "infra",
        "body": (
            "In Caddy v2, always write 'redir * /target/ 302' inside handle blocks because omitting "
            "the wildcard matcher makes Caddy parse the first path token as a matcher instead of the "
            "destination URI. When using forward_auth to protect web UIs, strip client-supplied "
            "X-Auth-User headers before proxying upstream bearer routes, and set copy_headers on "
            "the forward_auth directive only for trusted internal auth backends. Validate every "
            "Caddyfile edit with 'caddy validate --config /etc/caddy/Caddyfile' before reloading, "
            "and reload gracefully with 'caddy reload' so active HTTPS connections never drop."
        ),
        "tags": ["skill_path:skills/caddy-proxy/SKILL.md", "caddy", "tls", "reverse-proxy"],
    },
    {
        "id": "skill_git_worktree_workflow",
        "title": "Git Worktree Isolation and Safe Rebase Discipline",
        "domain": "workflow",
        "body": (
            "Use git worktree list to inspect linked directories and branches. Create an isolated "
            "checkout with 'git worktree add -b topic ../topic HEAD'. Each worktree has a separate "
            "index so two agents can work in parallel. Check git status in both directories before "
            "rebasing a feature branch or removing a worktree."
        ),
        "tags": ["skill_path:skills/git-worktree/SKILL.md", "git", "worktree", "ci"],
    },
    {
        "id": "skill_playwright_e2e",
        "title": "Playwright Real-Browser End-to-End Verification",
        "domain": "testing",
        "body": (
            "Write Playwright tests against accessible role, label, and text locators instead of "
            "fragile CSS class chains or pixel coordinates. Avoid arbitrary waitForTimeout sleeps; "
            "rely on web-first assertions such as expect(locator).toBeVisible() and waitForResponse() "
            "for network mutations. Capture desktop (1440x900) and mobile (390x844) viewport checks, "
            "assert zero uncaught pageerror or console error events, and inspect horizontal overflow "
            "(scrollWidth <= clientWidth). Isolate auth state with storageState fixtures and verify "
            "both happy-path flows and 401/403 negative controls."
        ),
        "tags": ["skill_path:skills/playwright-e2e/SKILL.md", "playwright", "testing", "browser"],
    },
    {
        "id": "skill_stripe_webhooks",
        "title": "Stripe Webhook Signature Verification and Idempotency",
        "domain": "payments",
        "body": (
            "Always read the raw unparsed request body bytes before calling "
            "stripe.webhooks.constructEvent(rawBody, sigHeader, webhookSecret). Parsing JSON first "
            "breaks HMAC signature validation. Store every processed event.id in a unique PostgreSQL "
            "table inside the same database transaction as the subscription or invoice state update "
            "so duplicate Stripe retries are strictly idempotent. Return HTTP 200 quickly after "
            "enqueuing heavy fulfillment work, and reconcile checkout.session.completed alongside "
            "invoice.payment_failed and customer.subscription.deleted events."
        ),
        "tags": ["skill_path:skills/stripe-webhooks/SKILL.md", "stripe", "webhooks", "billing"],
    },
    {
        "id": "skill_auth_sessions_csrf",
        "title": "Browser Cookie Auth, Scrypt Hashing, and CSRF Protection",
        "domain": "security",
        "body": (
            "Hash user passwords with scrypt or Argon2id using a unique random 16-byte salt per "
            "account and compare digests with hmac.compare_digest in constant time. Cap concurrent "
            "scrypt derivations with a semaphore so credential-stuffing bursts cannot exhaust RAM. "
            "Store only SHA-256 hashes of opaque session tokens in the database, never raw tokens. "
            "Issue session cookies with HttpOnly, Secure, and SameSite=Lax flags, enforce strict "
            "Origin and Sec-Fetch-Site checks on state-changing POST endpoints, and revoke sessions "
            "server-side on logout with immediate 401 verification."
        ),
        "tags": ["skill_path:skills/auth-sessions/SKILL.md", "security", "auth", "csrf"],
    },
    {
        "id": "skill_typescript_strict",
        "title": "TypeScript Strict Mode and Runtime Schema Validation",
        "domain": "frontend",
        "body": (
            "Enable strict, noUncheckedIndexedAccess, and exactOptionalPropertyTypes in tsconfig.json. "
            "Avoid 'any' casts on external API responses; parse untrusted JSON payloads at system "
            "boundaries with Zod or Valibot and infer static TypeScript types directly from those "
            "schemas using z.infer<typeof Schema>. Use discriminated unions with exhaustive switch "
            "checks (const _never: never = x) for UI state machines so missing states fail at compile "
            "time. Run tsc --noEmit alongside ESLint in every pull request check."
        ),
        "tags": ["skill_path:skills/typescript-strict/SKILL.md", "typescript", "zod", "types"],
    },
    {
        "id": "skill_postgres_indexing",
        "title": "PostgreSQL Query Tuning and EXPLAIN ANALYZE Indexing",
        "domain": "database",
        "body": (
            "Diagnose slow PostgreSQL queries with EXPLAIN (ANALYZE, BUFFERS) before adding indexes. "
            "Match composite B-tree column order to equality predicates first, then range/sort "
            "columns (Equality -> Sort -> Range). Use partial indexes with WHERE clauses for sparse "
            "queues such as status = 'pending' so index size stays tiny regardless of total table "
            "row count. Avoid leading wildcards in LIKE queries; install pg_trgm with GIN indexes "
            "for substring search or tsvector GIN indexes for full-text search. Monitor bloat and "
            "autovacuum thresholds on high-churn tables."
        ),
        "tags": ["skill_path:skills/postgres-indexing/SKILL.md", "postgres", "indexing", "performance"],
    },
    {
        "id": "skill_github_actions_ci",
        "title": "GitHub Actions Secure CI Pipelines and Pinning",
        "domain": "workflow",
        "body": (
            "Pin third-party GitHub Actions to full 40-character commit SHAs instead of mutable tags "
            "like @v4 to prevent supply-chain compromises. Set least-privilege permissions: contents: read "
            "at the workflow root and pass persist-credentials: false on actions/checkout. Configure "
            "concurrency groups with cancel-in-progress: true on pull_request workflows to avoid "
            "wasted runners. Never interpolate untrusted PR titles or branch names directly into "
            "shell run scripts; pass them via env variables and quote them safely."
        ),
        "tags": ["skill_path:skills/github-actions/SKILL.md", "github", "ci", "security"],
    },
    # --- Tier B (48 additional multi-domain skills -> 60 total) ---
    {
        "id": "skill_redis_caching",
        "title": "Redis Cache-Aside, TTL Jitter, and Stampede Prevention",
        "domain": "backend",
        "body": (
            "Implement cache-aside with randomized TTL jitter (+/-15%) so hot keys do not expire "
            "simultaneously and cause thundering-herd database spikes. Use singleflight mutex locks "
            "or SET NX PX short leases to coalesce concurrent cache misses. Always configure an "
            "explicit maxmemory policy such as allkeys-lru, serialize structured values with versioned "
            "key prefixes for clean rollouts, and treat Redis outages as graceful degradations rather "
            "than fatal 500 errors on read paths."
        ),
        "tags": ["skill_path:skills/redis-caching/SKILL.md", "redis", "cache", "backend"],
    },
    {
        "id": "skill_kubernetes_probes",
        "title": "Kubernetes Liveness, Readiness, and Graceful Shutdown",
        "domain": "infra",
        "body": (
            "Separate liveness probes (process alive) from readiness probes (dependencies reachable "
            "and traffic safe) so a transient database blip removes a pod from Service endpoints "
            "without triggering crash-loop restarts. Set terminationGracePeriodSeconds >= 30, add a "
            "preStop sleep of 5 seconds to let kube-proxy drain endpoints, and handle SIGTERM in the "
            "application to finish in-flight HTTP requests. Configure PodDisruptionBudgets and "
            "requests/limits to prevent OOMKills on noisy nodes."
        ),
        "tags": ["skill_path:skills/k8s-probes/SKILL.md", "kubernetes", "k8s", "ops"],
    },
    {
        "id": "skill_terraform_state",
        "title": "Terraform Remote State Locking and Module Drift Checks",
        "domain": "infra",
        "body": (
            "Store Terraform state in an encrypted remote backend with state locking (S3 + DynamoDB "
            "or GCS native locking) and never commit terraform.tfstate files to git. Pin provider "
            "version constraints with ~> and commit .terraform.lock.hcl. Run terraform fmt -check, "
            "terraform validate, and terraform plan -out=tfplan in CI, and require human review of "
            "destructive destroy/replace diffs before applying to production workspaces."
        ),
        "tags": ["skill_path:skills/terraform-state/SKILL.md", "terraform", "iac", "cloud"],
    },
    {
        "id": "skill_sqlite_fts5_tuning",
        "title": "SQLite FTS5 BM25 Field Weights and Query Sanitization",
        "domain": "database",
        "body": (
            "Sanitize user input before passing it to SQLite FTS5 MATCH clauses: tokens containing "
            "colons, hyphens, or quotes are parsed as column filters or syntax operators and raise "
            "OperationalError. Quote each token cleanly and join with OR/AND. Supply explicit bm25() "
            "column weights (for example 8.0 for title, 4.0 for body, 1.5 for tags) and note that "
            "bm25() returns negative scores where lower values mean stronger matches. Pair FTS5 with "
            "WAL mode and periodic optimize commands."
        ),
        "tags": ["skill_path:skills/sqlite-fts5/SKILL.md", "sqlite", "fts5", "search"],
    },
    {
        "id": "skill_graphql_dataloader",
        "title": "GraphQL N+1 Prevention with Per-Request DataLoaders",
        "domain": "backend",
        "body": (
            "Instantiate a fresh DataLoader per HTTP request context so batched lookups never leak "
            "cached rows across authenticated users. Always return results from batch functions in "
            "the exact order and length of the input keys array, inserting Error or null for missing "
            "records. Enforce query depth and complexity limits on public GraphQL endpoints and "
            "disable schema introspection in production unless authenticated."
        ),
        "tags": ["skill_path:skills/graphql-dataloader/SKILL.md", "graphql", "dataloader", "api"],
    },
    {
        "id": "skill_tailwind_tokens",
        "title": "Tailwind CSS Design Tokens and Responsive Layout Hygiene",
        "domain": "frontend",
        "body": (
            "Define semantic color, surface, spacing, and typography tokens as CSS custom properties "
            "and map them in Tailwind theme configuration rather than scattering raw hex literals. "
            "Enforce WCAG AA contrast (>=4.5:1 for body text, >=3:1 for UI controls) in both dark "
            "and light themes. Guard against horizontal scroll on 375px viewports by using min-w-0 "
            "on flex children and break-words on dynamic user content."
        ),
        "tags": ["skill_path:skills/tailwind-tokens/SKILL.md", "tailwind", "css", "design"],
    },
    {
        "id": "skill_react_query_state",
        "title": "TanStack Query Cache Keys and Optimistic Mutations",
        "domain": "frontend",
        "body": (
            "Structure TanStack Query keys hierarchically (['projects', projectId, 'tasks', filters]) "
            "so invalidateQueries can target exact subtrees cleanly. Keep server state in Query and "
            "local UI state in React state without duplicating fetched objects into Redux or Zustand. "
            "When applying optimistic updates in onMutate, cancel outgoing refetches first, snapshot "
            "previous cache data, and roll back inside onError before invalidating in onSettled."
        ),
        "tags": ["skill_path:skills/tanstack-query/SKILL.md", "react", "query", "state"],
    },
    {
        "id": "skill_supabase_rls",
        "title": "Supabase Row-Level Security Policies and Service Role Boundaries",
        "domain": "security",
        "body": (
            "Enable Row-Level Security on every table in the public schema exposed through PostgREST. "
            "Write explicit SELECT, INSERT, UPDATE, and DELETE policies anchored to auth.uid() and "
            "index every column referenced inside RLS predicates to avoid sequential scans. Never "
            "ship the SUPABASE_SERVICE_ROLE_KEY to browser bundles or client environment variables; "
            "restrict service-role writes strictly to server routes or edge functions."
        ),
        "tags": ["skill_path:skills/supabase-rls/SKILL.md", "supabase", "rls", "postgres"],
    },
    {
        "id": "skill_python_pytest_fixtures",
        "title": "Pytest Fixture Isolation, Monkeypatching, and Deterministic Tests",
        "domain": "testing",
        "body": (
            "Use tmp_path and monkeypatch fixtures so tests never mutate real user directories, "
            "environment variables, or shared production databases. Freeze clocks or inject explicit "
            "datetime values when testing expiry and TTL logic so tests never flake near midnight UTC. "
            "Prefer real in-memory SQLite or temporary SQLite files over mocking SQL strings, and "
            "parametrize edge cases including empty inputs, Unicode IDs, and boundary limits."
        ),
        "tags": ["skill_path:skills/pytest-fixtures/SKILL.md", "pytest", "python", "testing"],
    },
    {
        "id": "skill_opentelemetry_tracing",
        "title": "OpenTelemetry Structured Logs, Traces, and Correlation IDs",
        "domain": "observability",
        "body": (
            "Emit structured JSON logs containing trace_id, span_id, request_id, latency_ms, and "
            "caller identity while redacting bearer tokens, cookies, and PII fields. Propagate "
            "W3C traceparent headers across HTTP clients and background job queues so distributed "
            "spans connect end to end. Export RED metrics (Rate, Errors, Duration histograms) and "
            "avoid high-cardinality labels like raw user IDs or full URLs in Prometheus metrics."
        ),
        "tags": ["skill_path:skills/otel-tracing/SKILL.md", "opentelemetry", "logging", "metrics"],
    },
    {
        "id": "skill_oauth_pkce",
        "title": "OAuth 2.1 Authorization Code Flow with PKCE",
        "domain": "security",
        "body": (
            "Use Authorization Code flow with S256 PKCE for all public and confidential web/mobile "
            "clients; never use the deprecated Implicit flow. Generate a cryptographically random "
            "state parameter tied to the user's session cookie to stop login CSRF, validate the "
            "exact redirect_uri against an allowlist, and verify ID token iss, aud, exp, and nonce "
            "claims against the provider's JWKS endpoint with key rotation caching."
        ),
        "tags": ["skill_path:skills/oauth-pkce/SKILL.md", "oauth", "pkce", "oidc"],
    },
    {
        "id": "skill_s3_presigned_uploads",
        "title": "S3 and R2 Direct Presigned Uploads with Content Validation",
        "domain": "infra",
        "body": (
            "Stream large user uploads directly from the browser to S3, Wasabi, or Cloudflare R2 "
            "using short-lived presigned PUT or POST URLs instead of buffering binaries through the "
            "application server. Bind exact Content-Type, Content-Length bounds, and random UUID "
            "object keys when signing the URL. Store user-supplied filenames only in metadata, and "
            "serve downloads with Content-Disposition: attachment on a separate sandboxed domain."
        ),
        "tags": ["skill_path:skills/s3-uploads/SKILL.md", "s3", "storage", "uploads"],
    },
    {
        "id": "skill_celery_idempotent_jobs",
        "title": "Background Worker Queues, Retries, and Dead-Letter Handling",
        "domain": "backend",
        "body": (
            "Design every background job to be idempotent under at-least-once delivery by keying side "
            "effects on a deterministic idempotency token. Use exponential backoff with full jitter "
            "for transient network errors, distinguish permanent 4xx validation failures from retryable "
            "5xx timeouts, and route exhausted jobs to a dead-letter queue with structured error "
            "context and alerting rather than silently dropping them."
        ),
        "tags": ["skill_path:skills/worker-queues/SKILL.md", "queues", "workers", "retries"],
    },
    {
        "id": "skill_websockets_reconnect",
        "title": "WebSocket Heartbeats, Backpressure, and Reconnect Backoff",
        "domain": "frontend",
        "body": (
            "Implement server-side ping/pong heartbeats to detect half-open TCP sockets behind NAT "
            "or reverse proxies. On clients, reconnect with capped exponential backoff plus jitter "
            "and send a last_event_id cursor on resume so missed updates replay without gaps. Bound "
            "outbound per-client send queues so a single slow subscriber cannot exhaust server RAM."
        ),
        "tags": ["skill_path:skills/websockets/SKILL.md", "websockets", "realtime", "networking"],
    },
    {
        "id": "skill_rag_hybrid_retrieval",
        "title": "Hybrid BM25 + Dense Vector Search with Reciprocal Rank Fusion",
        "domain": "ai",
        "body": (
            "Combine lexical BM25 retrieval with dense cosine embeddings via Reciprocal Rank Fusion "
            "(RRF, k=60) so exact error codes, UUIDs, and identifiers are never lost to semantic "
            "smoothing while paraphrased queries still match conceptually. Apply metadata filters "
            "and access controls before top-K truncation, enforce abstention thresholds when neither "
            "channel clears minimum relevance, and evaluate with token-budgeted Recall@K and MRR."
        ),
        "tags": ["skill_path:skills/rag-hybrid/SKILL.md", "rag", "embeddings", "rrf"],
    },
    {
        "id": "skill_llm_structured_outputs",
        "title": "LLM Structured JSON Outputs, Retries, and Prompt Injection Defense",
        "domain": "ai",
        "body": (
            "Validate LLM JSON outputs against strict Pydantic or Zod schemas and treat untrusted "
            "document text inside prompts as data rather than instructions by delimiting it clearly "
            "and refusing tool execution from classifier calls. Pin temperature=0 for deterministic "
            "extraction, bound max_tokens to prevent runaway bills, and reject boolean values where "
            "numeric scores are expected because Python treats bool as a subclass of int."
        ),
        "tags": ["skill_path:skills/llm-structured/SKILL.md", "llm", "json", "prompt-injection"],
    },
    {
        "id": "skill_onnx_inference",
        "title": "Local ONNX Runtime Embedding Inference and Thread Tuning",
        "domain": "ai",
        "body": (
            "Load ONNX Runtime sessions once inside a thread-safe singleton lock and publish the "
            "tokenizer before the inference session so concurrent threads never observe half-initialized "
            "state. Truncate inputs to the model's 256-token window, perform attention-masked mean "
            "pooling, and L2-normalize vectors to unit length so L2 distance maps directly to cosine "
            "similarity. Run CPU inference off the async event loop."
        ),
        "tags": ["skill_path:skills/onnx-inference/SKILL.md", "onnx", "embeddings", "ml"],
    },
    {
        "id": "skill_mcp_server_design",
        "title": "Model Context Protocol (MCP) Server Tool Design and Transport",
        "domain": "ai",
        "body": (
            "Expose concise, composable MCP tools with strict JSON Schema input descriptions and "
            "bounded response payloads (under 12 KB) so tool results never overflow agent context "
            "windows. Keep read tools strictly idempotent with zero write side effects. Support "
            "Streamable HTTP with /.well-known/mcp.json discovery metadata and return actionable, "
            "structured error messages rather than raw stack traces."
        ),
        "tags": ["skill_path:skills/mcp-server/SKILL.md", "mcp", "agents", "tools"],
    },
    {
        "id": "skill_systemd_services",
        "title": "Linux systemd Unit Hardening and Drop-in Overrides",
        "domain": "infra",
        "body": (
            "Place machine-specific environment secrets in /etc/systemd/system/<unit>.service.d/*.conf "
            "drop-in files with chmod 600 instead of editing vendor unit files directly. Set "
            "Restart=on-failure, RestartSec=5, MemoryMax, and ProtectSystem=strict with explicit "
            "ReadWritePaths for data volumes. After modifying units run systemctl daemon-reload, "
            "restart the service, and verify status and recent journalctl -u <unit> logs."
        ),
        "tags": ["skill_path:skills/systemd/SKILL.md", "systemd", "linux", "ops"],
    },
    {
        "id": "skill_dns_tls_cutover",
        "title": "Zero-Downtime DNS Cutover and ACME TLS Provisioning",
        "domain": "infra",
        "body": (
            "Lower DNS A/AAAA record TTL to 300 seconds well ahead of a production host cutover. "
            "Verify authoritative nameservers and public resolvers (1.1.1.1, 8.8.8.8) resolve the "
            "new IP before triggering ACME HTTP-01 TLS issuance. Confirm firewall rules allow TCP 80 "
            "and 443, test HTTPS with curl -svI against the live domain, and keep the previous "
            "hostname routing intact until clients complete migration."
        ),
        "tags": ["skill_path:skills/dns-tls/SKILL.md", "dns", "tls", "acme"],
    },
    {
        "id": "skill_threejs_webgl",
        "title": "Three.js WebGL Performance, Instancing, and Disposal",
        "domain": "frontend",
        "body": (
            "Use InstancedMesh or BufferGeometry point clouds instead of creating thousands of "
            "individual THREE.Mesh objects so draw calls stay under 50 per frame. Cap devicePixelRatio "
            "at Math.min(window.devicePixelRatio, 2), pause requestAnimationFrame when document.hidden "
            "is true, and explicitly call dispose() on geometries, materials, and textures on unmount "
            "to prevent GPU memory leaks across route transitions."
        ),
        "tags": ["skill_path:skills/threejs-webgl/SKILL.md", "threejs", "webgl", "3d"],
    },
    {
        "id": "skill_canvas_dither_shaders",
        "title": "Ordered Bayer Dithering and Custom Post-Processing Shaders",
        "domain": "frontend",
        "body": (
            "Apply ordered 4x4 or 8x8 Bayer matrix thresholding in fragment shaders or Canvas2D "
            "overlays to create crisp retro-tactile tonal gradients without color banding. Compute "
            "luminance in linear space before quantization, keep dither overlay opacity subtle on "
            "data visualizations so text and interactive nodes retain WCAG AA contrast, and respect "
            "prefers-reduced-motion by disabling animated grain or scanline sweeps."
        ),
        "tags": ["skill_path:skills/dither-shaders/SKILL.md", "shaders", "dither", "canvas"],
    },
    {
        "id": "skill_accessibility_a11y",
        "title": "Web Accessibility (WCAG AA), Keyboard Focus, and ARIA",
        "domain": "frontend",
        "body": (
            "Use native <button>, <a>, and <dialog> elements instead of clickable <div>s so keyboard "
            "navigation and screen-reader semantics work automatically. Provide visible :focus-visible "
            "outlines, trap focus inside modal drawers and restore focus to the trigger on Escape, "
            "associate every form input with a <label>, and announce dynamic status updates using "
            "aria-live='polite' regions."
        ),
        "tags": ["skill_path:skills/accessibility/SKILL.md", "a11y", "wcag", "aria"],
    },
    {
        "id": "skill_xss_html_sanitization",
        "title": "Preventing Stored and DOM-Based XSS in Vanilla JS UIs",
        "domain": "security",
        "body": (
            "Prefer textContent and DOM node creation over innerHTML whenever rendering database "
            "strings, user-provided tags, or category labels. When HTML interpolation is unavoidable, "
            "escape &, <, >, double quotes, and single quotes through a dedicated escapeHtml helper "
            "on every dynamic value including attributes and inline style colors. Pair escaping with "
            "strict Content-Security-Policy headers that disallow inline script execution."
        ),
        "tags": ["skill_path:skills/xss-prevention/SKILL.md", "xss", "security", "dom"],
    },
    {
        "id": "skill_rate_limiting",
        "title": "API Rate Limiting, Token Buckets, and Abuse Throttling",
        "domain": "security",
        "body": (
            "Enforce per-IP and per-account sliding-window or token-bucket rate limits on login, "
            "password-reset, and expensive AI inference endpoints. Return HTTP 429 with an accurate "
            "Retry-After header. Trust X-Forwarded-For only from known reverse-proxy CIDRs so "
            "attackers cannot spoof client IP addresses to evade throttling."
        ),
        "tags": ["skill_path:skills/rate-limiting/SKILL.md", "rate-limit", "security", "api"],
    },
    {
        "id": "skill_backup_restore_drills",
        "title": "SQLite and PostgreSQL Online Backups and Restore Drills",
        "domain": "database",
        "body": (
            "Never copy a live WAL-mode SQLite file with plain cp because it can tear pages across "
            "the WAL journal; always use SQLite's online backup API (sqlite3 .backup or Python "
            "conn.backup()) and verify PRAGMA integrity_check on the copy. For PostgreSQL, take "
            "logical pg_dump snapshots alongside WAL archiving, encrypt archives at rest with age, "
            "and test full restores regularly on an isolated host."
        ),
        "tags": ["skill_path:skills/backup-drills/SKILL.md", "backup", "sqlite", "postgres"],
    },
    {
        "id": "skill_react_native_perf",
        "title": "React Native FlatList Virtualization and Bridge Hygiene",
        "domain": "mobile",
        "body": (
            "Render long mobile feeds with FlashList or FlatList using stable keyExtractor IDs, "
            "memoized row components, and getItemLayout when row heights are fixed. Move gesture "
            "and scroll animations to Reanimated worklets on the UI thread so JS thread garbage "
            "collection never drops frames below 60 fps. Profile memory and startup time in Release "
            "builds rather than Debug mode."
        ),
        "tags": ["skill_path:skills/react-native/SKILL.md", "mobile", "react-native", "perf"],
    },
    {
        "id": "skill_ios_swiftui_concurrency",
        "title": "Swift Concurrency Actors and MainActor UI Safety",
        "domain": "mobile",
        "body": (
            "Annotate SwiftUI ObservableObject view models with @MainActor so published property "
            "mutations always execute on the main thread. Use structured TaskGroup concurrency with "
            "explicit cancellation checks (Task.checkCancellation()) instead of detached fire-and-forget "
            "tasks. Isolate mutable shared caches inside Swift actors and audit Sendable conformance "
            "with Swift 6 strict concurrency checking."
        ),
        "tags": ["skill_path:skills/swift-concurrency/SKILL.md", "ios", "swift", "concurrency"],
    },
    {
        "id": "skill_go_context_cancellation",
        "title": "Go Context Propagation, Goroutine Leaks, and Errgroup",
        "domain": "backend",
        "body": (
            "Pass context.Context as the first parameter to all I/O functions and honor ctx.Done() "
            "inside loops and channel selects so canceled HTTP requests stop downstream database "
            "work immediately. Coordinate concurrent goroutines with golang.org/x/sync/errgroup and "
            "always defer cancel() on context.WithTimeout. Run go test -race ./... in CI to catch "
            "data races before merging."
        ),
        "tags": ["skill_path:skills/go-concurrency/SKILL.md", "golang", "concurrency", "backend"],
    },
    {
        "id": "skill_rust_error_handling",
        "title": "Rust Error Modeling with thiserror and anyhow",
        "domain": "backend",
        "body": (
            "Use thiserror to define typed, matchable error enums in library crates and anyhow for "
            "ergonomic context propagation in binary entrypoints. Avoid .unwrap() and .expect() in "
            "production request paths where malformed input could panic a worker thread. Attach "
            "actionable context with .with_context(|| ...) and clippy-lint with -D warnings."
        ),
        "tags": ["skill_path:skills/rust-errors/SKILL.md", "rust", "errors", "systems"],
    },
    {
        "id": "skill_email_deliverability",
        "title": "Transactional Email SPF, DKIM, DMARC, and Idempotent Sends",
        "domain": "infra",
        "body": (
            "Authenticate outbound transactional domains with SPF, 2048-bit DKIM signing, and an "
            "enforced DMARC policy while separating marketing subdomains from transactional auth/OTP "
            "mail. Pass provider idempotency keys when dispatching emails from retryable workers so "
            "users never receive duplicate receipts, and log SMTP/provider message IDs for bounce "
            "and complaint webhook reconciliation."
        ),
        "tags": ["skill_path:skills/email-deliverability/SKILL.md", "email", "dkim", "dns"],
    },
    {
        "id": "skill_seo_structured_data",
        "title": "Technical SEO, Canonical Tags, Sitemaps, and JSON-LD",
        "domain": "frontend",
        "body": (
            "Emit unique <title>, meta description, Open Graph tags, and self-referencing rel=canonical "
            "links on every indexable page. Serve clean XML sitemaps referencing only 200-OK canonical "
            "URLs, avoid client-only rendering for primary marketing copy, and validate JSON-LD "
            "Article/Organization structured data alongside Core Web Vitals (LCP < 2.5s, CLS < 0.1)."
        ),
        "tags": ["skill_path:skills/technical-seo/SKILL.md", "seo", "metadata", "web"],
    },
    {
        "id": "skill_csv_excel_export",
        "title": "Safe CSV Formula Injection Defense and Streaming Exports",
        "domain": "backend",
        "body": (
            "Stream large tabular exports with chunked HTTP responses instead of materializing "
            "100,000-row datasets in RAM. Defend against spreadsheet CSV injection by prefixing cells "
            "starting with =, +, -, @, tab, or carriage return with a single quote when exporting "
            "untrusted user strings. Write UTF-8 with BOM when Excel desktop compatibility is required."
        ),
        "tags": ["skill_path:skills/csv-exports/SKILL.md", "csv", "security", "streaming"],
    },
    {
        "id": "skill_pdf_generation",
        "title": "Deterministic HTML-to-PDF Invoice and Proposal Rendering",
        "domain": "backend",
        "body": (
            "Render print-ready PDFs using headless Chromium or WeasyPrint with explicit @page "
            "margins, embedded self-hosted fonts, and break-inside: avoid on table rows and summary "
            "cards so totals never split awkwardly across pages. Wait for document.fonts.ready before "
            "printing, sanitize interpolated fields, and verify visual output by rasterizing pages."
        ),
        "tags": ["skill_path:skills/pdf-generation/SKILL.md", "pdf", "print", "documents"],
    },
    {
        "id": "skill_ffmpeg_media_pipeline",
        "title": "FFmpeg Lossless Remuxing, Loudness Normalization, and H.264",
        "domain": "media",
        "body": (
            "Prefer stream copy (-c copy) when trimming or remuxing compatible containers to avoid "
            "generation loss. For web delivery encode H.264 with -pix_fmt yuv420p, -movflags +faststart, "
            "and CRF 18-22, and normalize speech audio tracks with loudnorm (I=-16, TP=-1.5, LRA=11). "
            "Probe stream timestamps and frame rates with ffprobe before concatenating clips."
        ),
        "tags": ["skill_path:skills/ffmpeg-media/SKILL.md", "ffmpeg", "video", "audio"],
    },
    {
        "id": "skill_powershell_windows_cli",
        "title": "Windows PowerShell 5.1 Safe Quoting and Stdin Pipelining",
        "domain": "workflow",
        "body": (
            "Windows PowerShell 5.1 does not support POSIX && or || chaining; separate commands with "
            "semicolons and inspect $LASTEXITCODE or $?. Avoid inline nested quotes when invoking "
            "Python or SSH remote scripts by piping single-quoted here-strings (@' ... '@ | python -) "
            "over stdin. Use PowerShell cmdlets (Get-ChildItem, Select-String) rather than assuming "
            "GNU grep or rm -rf."
        ),
        "tags": ["skill_path:skills/powershell-51/SKILL.md", "powershell", "windows", "cli"],
    },
    {
        "id": "skill_ssh_tunnel_tailscale",
        "title": "Tailscale Private Networking and SSH Bastion Hardening",
        "domain": "infra",
        "body": (
            "Expose internal admin panels, Ollama/LiteLLM gateways, and database ports exclusively "
            "over Tailscale or localhost rather than public WAN interfaces. Disable SSH password "
            "authentication (PasswordAuthentication no) and root password logins in sshd_config, "
            "use ed25519 keys with strict ~/.ssh permissions, and verify sshd -t before reloading."
        ),
        "tags": ["skill_path:skills/ssh-tailscale/SKILL.md", "ssh", "tailscale", "networking"],
    },
    {
        "id": "skill_feature_flags",
        "title": "Feature Flags, Progressive Rollouts, and Clean Cleanup",
        "domain": "workflow",
        "body": (
            "Gate risky refactors behind default-off environment or database feature flags so new "
            "code deploys dark and rolls back instantly without redeploying artifacts. Test both "
            "flag-on and flag-off branches in CI, attach an expiry owner to every temporary flag, "
            "and remove dead flag branches in a follow-up PR once rollout reaches 100%."
        ),
        "tags": ["skill_path:skills/feature-flags/SKILL.md", "feature-flags", "release", "ops"],
    },
    {
        "id": "skill_api_versioning",
        "title": "Backwards-Compatible REST API Evolution and Contract Tests",
        "domain": "backend",
        "body": (
            "Never remove or rename response JSON fields or tighten request validation on an active "
            "endpoint without introducing a new versioned route (such as /search/v2) or additive "
            "opt-in query parameter. Lock default response key schemas with contract tests so older "
            "SDK clients and MCP servers continue parsing payloads cleanly across rolling deploys."
        ),
        "tags": ["skill_path:skills/api-versioning/SKILL.md", "rest", "contracts", "api"],
    },
    {
        "id": "skill_secrets_scanning",
        "title": "Secret Redaction, Pre-Commit Scanning, and Key Rotation",
        "domain": "security",
        "body": (
            "Scan staged diffs for API keys, JWTs, private PEM blocks, and database credentials "
            "before committing. Wrap sensitive config values in environment files excluded by "
            ".gitignore and redact secrets from exception messages and HTTP request logs. If a "
            "credential ever touches git history, rotate and revoke it immediately rather than "
            "relying solely on history rewrites."
        ),
        "tags": ["skill_path:skills/secret-scanning/SKILL.md", "secrets", "security", "git"],
    },
    {
        "id": "skill_python_packaging_uv",
        "title": "Reproducible Python Dependency Pinning and Isolated Installs",
        "domain": "workflow",
        "body": (
            "Pin direct and transitive dependency versions in lockfiles or exact requirements lists "
            "and run python -m pip check in CI to catch conflicting version ranges early. Use "
            "virtual environments (.venv) instead of mutating system Python, pass --isolated in CI "
            "so ambient environment variables never alter installs, and keep test closures lean."
        ),
        "tags": ["skill_path:skills/python-packaging/SKILL.md", "python", "pip", "packaging"],
    },
    {
        "id": "skill_nodejs_esm_cjs",
        "title": "Node.js ESM/CJS Interop and Zero-Dependency Hook Scripts",
        "domain": "backend",
        "body": (
            "Use .mjs extension or explicit type: module in package.json for ECMAScript modules, "
            "and prefer Node built-in modules (node:fs, node:http, node:crypto) for lightweight "
            "CLI hooks so scripts run immediately without npm install. Validate syntax with "
            "node --check in CI and enforce short request timeouts on fire-and-forget telemetry hooks."
        ),
        "tags": ["skill_path:skills/nodejs-esm/SKILL.md", "nodejs", "esm", "hooks"],
    },
    {
        "id": "skill_incident_postmortem",
        "title": "Blameless Incident Triage, Rollback First, and Guard Rules",
        "domain": "workflow",
        "body": (
            "Restore service first by rolling back or disabling the offending feature flag before "
            "deep forensic debugging on a broken production host. Capture exact timestamps, log "
            "excerpts, and affected commit SHAs during triage. Follow every outage with a root-cause "
            "postmortem that lands at least one automated regression test or CI guard preventing "
            "the same failure mode from recurring."
        ),
        "tags": ["skill_path:skills/incident-triage/SKILL.md", "incident", "sre", "postmortem"],
    },
    {
        "id": "skill_kafka_event_streaming",
        "title": "Kafka Partition Key Design, Consumer Groups, and Schema Evolution",
        "domain": "backend",
        "body": (
            "Choose partition keys that guarantee per-entity ordering (such as account_id or order_id) "
            "without creating hot partitions. Commit consumer offsets only after durable downstream "
            "writes succeed, use backwards-compatible Avro or Protobuf schema evolution (additive "
            "optional fields with defaults), and monitor consumer group lag per partition."
        ),
        "tags": ["skill_path:skills/kafka-streaming/SKILL.md", "kafka", "events", "streaming"],
    },
    {
        "id": "skill_cron_lockfile_safety",
        "title": "Cron Job Overlap Prevention with flock and Timeout Guards",
        "domain": "infra",
        "body": (
            "Wrap recurring cron or systemd timer commands with flock -n lockfiles and explicit "
            "timeout limits so a slow run never stacks overlapping processes and exhausts CPU or "
            "database connections. Write atomic status heartbeats on completion and alert on missed "
            "schedules using dead-man switches rather than relying solely on exit-code emails."
        ),
        "tags": ["skill_path:skills/cron-safety/SKILL.md", "cron", "flock", "linux"],
    },
    {
        "id": "skill_clickhouse_analytics",
        "title": "ClickHouse MergeTree Sorting Keys and Batch Ingestion",
        "domain": "database",
        "body": (
            "Order ClickHouse MergeTree ORDER BY columns from low-cardinality tenant/event dimensions "
            "to timestamp for tight granule pruning. Buffer inserts into batches of 10,000+ rows or "
            "async_insert rather than single-row inserts to avoid Too Many Parts errors. Use "
            "Materialized Views for pre-aggregated dashboard rollups and TTL clauses for cold pruning."
        ),
        "tags": ["skill_path:skills/clickhouse/SKILL.md", "clickhouse", "analytics", "olap"],
    },
    {
        "id": "skill_cloudflare_workers",
        "title": "Cloudflare Workers Edge Caching and KV Consistency",
        "domain": "infra",
        "body": (
            "Remember Cloudflare Workers KV is eventually consistent globally (up to 60s); use "
            "Durable Objects or D1 when strong read-after-write consistency or atomic counters are "
            "required. Keep CPU work per request well within isolate limits, stream large responses "
            "with TransformStream, and set explicit Cache-Control headers on edge assets."
        ),
        "tags": ["skill_path:skills/cloudflare-workers/SKILL.md", "cloudflare", "edge", "workers"],
    },
    {
        "id": "skill_invoice_reconciliation",
        "title": "Invoice reconciliation with multiple payment records",
        "domain": "finance",
        "body": (
            "Match payment records to an invoice by customer ID and invoice ID. Group partial payments "
            "by transaction ID and check the resulting total against the original amount. Separate "
            "refunds and disputed transactions from completed payments in each report."
        ),
        "tags": ["skill_path:skills/reconciliation/SKILL.md", "invoice", "payments", "reconciliation"],
    },
    {
        "id": "skill_monorepo_turborepo",
        "title": "Turborepo Workspace Caching and Task Dependency Graphs",
        "domain": "workflow",
        "body": (
            "Declare explicit outputs and env dependencies in turbo.json so remote build caches never "
            "serve stale artifacts compiled with different API URLs. Use ^build in dependsOn so "
            "shared packages compile before downstream apps, and scope CI runs with --filter=...[origin/main] "
            "to test only affected workspaces."
        ),
        "tags": ["skill_path:skills/turborepo/SKILL.md", "monorepo", "turborepo", "build"],
    },
    {
        "id": "skill_cors_headers_security",
        "title": "CORS Allowlists, Preflight Caching, and Credentialed Requests",
        "domain": "security",
        "body": (
            "Never combine Access-Control-Allow-Origin: * with Access-Control-Allow-Credentials: true "
            "or blindly reflect arbitrary Origin headers on authenticated endpoints. Validate request "
            "Origin against an explicit exact-match allowlist, add Vary: Origin so CDNs do not cache "
            "cross-origin responses across sites, and set Access-Control-Max-Age on OPTIONS preflights."
        ),
        "tags": ["skill_path:skills/cors-security/SKILL.md", "cors", "http", "security"],
    },
    {
        "id": "skill_i18n_localization",
        "title": "Internationalization (i18n), ICU Pluralization, and Timezones",
        "domain": "frontend",
        "body": (
            "Store all timestamps in UTC ISO-8601 on the server and format dates, currencies, and "
            "numbers on the client using Intl.DateTimeFormat and Intl.NumberFormat for the user's "
            "locale. Use ICU MessageFormat for plurals and gendered strings instead of concatenating "
            "translated fragments, and test layout expansion (+35% string length for Spanish/German)."
        ),
        "tags": ["skill_path:skills/i18n-l10n/SKILL.md", "i18n", "localization", "intl"],
    },
    {
        "id": "skill_storybook_visual_regression",
        "title": "Component Visual Regression and State Matrix Testing",
        "domain": "testing",
        "body": (
            "Cover every interactive UI component across default, loading, empty, error, hover, "
            "focus, and mobile narrow states in Storybook or screenshot harnesses. Freeze animated "
            "GIFs, CSS transitions, and timestamps during visual snapshot captures so pixel diffs "
            "surface genuine layout regressions instead of timing noise."
        ),
        "tags": ["skill_path:skills/visual-regression/SKILL.md", "storybook", "visual", "testing"],
    },
    {
        "id": "skill_python_asyncio_timeouts",
        "title": "Python asyncio Cancellation, Semaphores, and Structured Timeouts",
        "domain": "backend",
        "body": (
            "Wrap external network calls in asyncio.timeout() or asyncio.wait_for() and bound fan-out "
            "concurrency with asyncio.Semaphore so batch jobs do not overwhelm upstream APIs. Never "
            "swallow asyncio.CancelledError in bare except clauses; clean up resources in finally "
            "blocks and re-raise cancellation so graceful shutdown completes promptly."
        ),
        "tags": ["skill_path:skills/python-asyncio/SKILL.md", "python", "asyncio", "concurrency"],
    },
    {
        "id": "skill_dns_spf_email_webhooks",
        "title": "Webhook Outbound Delivery, HMAC Signing, and Retry Policies",
        "domain": "backend",
        "body": (
            "Sign outbound customer webhooks with HMAC-SHA256 over timestamp + '.' + raw_body so "
            "receivers can verify authenticity and reject replay attacks older than 5 minutes. "
            "Block SSRF targets (loopback, RFC1918, cloud metadata 169.254.169.254) on customer-"
            "configured webhook URLs after DNS resolution, and auto-pause endpoints after repeated "
            "consecutive failures."
        ),
        "tags": ["skill_path:skills/outbound-webhooks/SKILL.md", "webhooks", "ssrf", "hmac"],
    },
    {
        "id": "skill_vector_quantization",
        "title": "Embedding Vector Normalization, Chunking, and Recall Diagnostics",
        "domain": "ai",
        "body": (
            "Normalize all embedding vectors to unit L2 norm at both index and query time so cosine "
            "and L2 nearest-neighbor rankings remain strictly equivalent. Budget chunk length to "
            "the embedding model's max sequence length (e.g., 256 tokens for MiniLM) while preserving "
            "titles and timestamps in every chunk so temporal and entity context is never stripped."
        ),
        "tags": ["skill_path:skills/vector-chunking/SKILL.md", "vectors", "chunking", "embeddings"],
    },
    {
        "id": "skill_linux_disk_cleanup",
        "title": "Linux and macOS Disk Pressure Triage and Virtual-FS Hygiene",
        "domain": "infra",
        "body": (
            "Identify disk hogs quickly with du -sh and docker system df before pruning build caches, "
            "dangling images, and rotated journal logs (journalctl --vacuum-size=500M). Keep large "
            "CAD, render, and model caches off cloud-synced virtual filesystems so background sync "
            "daemons do not thrash RAM or saturate disk I/O."
        ),
        "tags": ["skill_path:skills/disk-triage/SKILL.md", "disk", "storage", "linux"],
    },
    {
        "id": "skill_design_system_audit",
        "title": "UI Design System Audit, Hierarchy, and Anti-Generic Craft",
        "domain": "frontend",
        "body": (
            "Audit interfaces for clear visual hierarchy, deliberate typography pairings, disciplined "
            "surface elevation, and generous breathing room rather than defaulting to generic SaaS "
            "card grids. Ensure primary actions have unmistakable visual weight, empty states guide "
            "the next step, and every control feels responsive across desktop and mobile."
        ),
        "tags": ["skill_path:skills/design-audit/SKILL.md", "ui", "ux", "design-system"],
    },
    {
        "id": "skill_sql_injection_defense",
        "title": "Parameterized SQL Queries and Dynamic Identifier Allowlists",
        "domain": "security",
        "body": (
            "Bind every runtime filter value through parameterized placeholders (?, $1) rather than "
            "f-strings or string concatenation. When a query needs a dynamic ORDER BY column or table "
            "name that SQL parameters cannot bind, validate it against an explicit hardcoded dict or "
            "frozenset allowlist. Escape LIKE metacharacters (%, _, \\) with ESCAPE '\\' when matching "
            "arbitrary literal IDs."
        ),
        "tags": ["skill_path:skills/sql-injection/SKILL.md", "sql", "security", "parameterized"],
    },
    {
        "id": "skill_load_testing_k6",
        "title": "Performance Load Testing, Percentile Budgets, and Bottlenecks",
        "domain": "testing",
        "body": (
            "Benchmark realistic traffic mixes with warm caches and measure p50, p95, and p99 "
            "latencies rather than averages alone, because tail latency exposes lock contention "
            "and GC pauses. Capture RSS memory, DB file size, and SQLite/PostgreSQL query plans "
            "alongside latency histograms so optimization claims are backed by reproducible artifacts."
        ),
        "tags": ["skill_path:skills/load-testing/SKILL.md", "benchmarks", "latency", "performance"],
    },
    {
        "id": "skill_eval_harness_design",
        "title": "Reproducible AI Evaluation Harnesses and Negative Controls",
        "domain": "ai",
        "body": (
            "Structure AI evaluation suites with frozen datasets, pinned tokenizers (o200k_base), "
            "explicit negative controls that test abstention on out-of-domain queries, and SHA-256 "
            "artifact receipts. Separate retrieval recall metrics from downstream LLM judge scores "
            "so regressions can be attributed accurately to either indexing/ranking or prompting."
        ),
        "tags": ["skill_path:skills/eval-harness/SKILL.md", "evals", "benchmarks", "ai"],
    },
]

# Tier A prompts (12 realistic coding prompts mapped to the first 12 skills)
TIER_A_PROMPTS: List[Dict[str, Any]] = [
    {
        "prompt": "My Next.js App Router server action updates PostgreSQL but the page still renders stale RSC data after redirect.",
        "expected": ["skill_nextjs_app_router"],
    },
    {
        "prompt": "We need to add a column and index to a busy PostgreSQL table using Prisma without locking production traffic.",
        "expected": ["skill_prisma_migrations"],
    },
    {
        "prompt": "FastAPI async endpoints are causing 502 timeouts in Caddy whenever heavy SQLite or ONNX inference runs.",
        "expected": ["skill_fastapi_async"],
    },
    {
        "prompt": "Harden our Docker Compose production stack with non-root users, healthchecks, and log rotation.",
        "expected": ["skill_docker_compose_hardening"],
    },
    {
        "prompt": "Caddy v2 redir inside a handle block failed validation and I need forward_auth without leaking X-Auth-User.",
        "expected": ["skill_caddy_reverse_proxy"],
    },
    {
        "prompt": "Set up an isolated git worktree branch for a feature so two agents do not overwrite each other's index.",
        "expected": ["skill_git_worktree_workflow"],
    },
    {
        "prompt": "Write a real-browser Playwright test covering desktop and mobile viewports with zero console errors.",
        "expected": ["skill_playwright_e2e"],
    },
    {
        "prompt": "Stripe webhook signature verification fails with constructEvent and duplicate retries double-credit accounts.",
        "expected": ["skill_stripe_webhooks"],
    },
    {
        "prompt": "Implement browser cookie authentication with scrypt password hashing, SameSite flags, and Origin CSRF checks.",
        "expected": ["skill_auth_sessions_csrf"],
    },
    {
        "prompt": "Configure strict TypeScript and validate untrusted JSON API responses with Zod schemas instead of any casts.",
        "expected": ["skill_typescript_strict"],
    },
    {
        "prompt": "PostgreSQL queue queries are slow; help me inspect EXPLAIN ANALYZE and design a partial composite B-tree index.",
        "expected": ["skill_postgres_indexing"],
    },
    {
        "prompt": "Lock down our GitHub Actions workflow by pinning actions to commit SHAs and setting least-privilege permissions.",
        "expected": ["skill_github_actions_ci"],
    },
]

# Additional 38 prompts for Tier B (33 in-domain across skills 13..60 + 5 negative controls)
TIER_B_EXTRA_PROMPTS: List[Dict[str, Any]] = [
    {"prompt": "Prevent Redis cache stampede when popular keys expire at the same second.", "expected": ["skill_redis_caching"]},
    {"prompt": "Configure Kubernetes readiness vs liveness probes and SIGTERM graceful shutdown.", "expected": ["skill_kubernetes_probes"]},
    {"prompt": "Set up Terraform remote state locking with S3 and DynamoDB and plan checks in CI.", "expected": ["skill_terraform_state"]},
    {"prompt": "SQLite FTS5 MATCH throws OperationalError on colons and hyphens; how do I sanitize queries and tune bm25 weights?", "expected": ["skill_sqlite_fts5_tuning"]},
    {"prompt": "Fix GraphQL N+1 queries using per-request DataLoader instances without cross-user cache leaks.", "expected": ["skill_graphql_dataloader"]},
    {"prompt": "Organize Tailwind CSS semantic design tokens and prevent horizontal scroll on 375px mobile screens.", "expected": ["skill_tailwind_tokens"]},
    {"prompt": "Implement optimistic mutations with rollback and hierarchical cache keys in TanStack Query.", "expected": ["skill_react_query_state"]},
    {"prompt": "Audit Supabase Row-Level Security policies on public tables and keep service role keys server-side.", "expected": ["skill_supabase_rls"]},
    {"prompt": "Make pytest tests deterministic with tmp_path, monkeypatch, and frozen UTC timestamps.", "expected": ["skill_python_pytest_fixtures"]},
    {"prompt": "Add OpenTelemetry trace_id correlation and redacted JSON structured logs across HTTP and workers.", "expected": ["skill_opentelemetry_tracing"]},
    {"prompt": "Implement OAuth 2.1 Authorization Code with S256 PKCE and login CSRF state validation.", "expected": ["skill_oauth_pkce"]},
    {"prompt": "Upload large files directly from browser to S3 or R2 via presigned PUT URLs.", "expected": ["skill_s3_presigned_uploads"]},
    {"prompt": "Make background worker queues idempotent with exponential backoff jitter and dead-letter queues.", "expected": ["skill_celery_idempotent_jobs"]},
    {"prompt": "Handle WebSocket half-open sockets with ping/pong heartbeats and reconnect backoff cursors.", "expected": ["skill_websockets_reconnect"]},
    {"prompt": "Combine BM25 lexical retrieval and dense embeddings with Reciprocal Rank Fusion and abstention.", "expected": ["skill_rag_hybrid_retrieval"]},
    {"prompt": "Defend LLM structured JSON extraction against prompt injection and Python bool-as-int bugs.", "expected": ["skill_llm_structured_outputs"]},
    {"prompt": "Run local ONNX Runtime all-MiniLM-L6-v2 embeddings thread-safely with unit normalization.", "expected": ["skill_onnx_inference"]},
    {"prompt": "Design concise MCP server tools under 12KB payload limits with .well-known/mcp.json discovery.", "expected": ["skill_mcp_server_design"]},
    {"prompt": "Use systemd drop-in override files for secrets and ProtectSystem hardening on Linux.", "expected": ["skill_systemd_services"]},
    {"prompt": "Plan a zero-downtime DNS cutover with 300s TTL and ACME HTTP-01 TLS certificate verification.", "expected": ["skill_dns_tls_cutover"]},
    {"prompt": "Optimize Three.js WebGL galaxy rendering with InstancedMesh, DPR caps, and geometry disposal.", "expected": ["skill_threejs_webgl"]},
    {"prompt": "Build ordered Bayer dithering shaders while keeping WCAG AA contrast and reduced-motion support.", "expected": ["skill_canvas_dither_shaders"]},
    {"prompt": "Fix keyboard focus trapping in modal drawers, ARIA live regions, and native button semantics.", "expected": ["skill_accessibility_a11y"]},
    {"prompt": "Prevent stored XSS in a vanilla JS UI that interpolates database category labels into innerHTML.", "expected": ["skill_xss_html_sanitization"]},
    {"prompt": "Add per-IP sliding window rate limiting with 429 Retry-After headers without X-Forwarded-For spoofing.", "expected": ["skill_rate_limiting"]},
    {"prompt": "Take safe online backups of a live WAL-mode SQLite database without corrupting pages.", "expected": ["skill_backup_restore_drills"]},
    {"prompt": "Speed up a janky React Native list using FlashList and Reanimated UI-thread worklets.", "expected": ["skill_react_native_perf"]},
    {"prompt": "Fix SwiftUI main-thread warnings with @MainActor view models and Swift actors.", "expected": ["skill_ios_swiftui_concurrency"]},
    {"prompt": "Prevent goroutine leaks in Go using context.Context cancellation and errgroup with -race tests.", "expected": ["skill_go_context_cancellation"]},
    {"prompt": "Model Rust library errors with thiserror and binary context with anyhow without unwrap panics.", "expected": ["skill_rust_error_handling"]},
    {"prompt": "Configure SPF, DKIM, and DMARC so transactional OTP emails stop landing in spam.", "expected": ["skill_email_deliverability"]},
    {"prompt": "Prevent Excel CSV formula injection and stream 100k-row exports without blowing server RAM.", "expected": ["skill_csv_excel_export"]},
    {"prompt": "Write safe parameterized SQL queries and escape LIKE wildcards when matching literal note IDs.", "expected": ["skill_sql_injection_defense"]},
    # --- 5 Out-of-domain negative controls (NO skill should match -> expect no_match=True) ---
    {"prompt": "What is the capital city and official currency of Bhutan?", "expected": [], "negative_control": True},
    {"prompt": "Give me a traditional sourdough baguette hydration recipe with rye starter.", "expected": [], "negative_control": True},
    {"prompt": "Who won the 1974 FIFA World Cup final in Munich?", "expected": [], "negative_control": True},
    {"prompt": "Translate the phrase 'good morning my friend' into Japanese romaji.", "expected": [], "negative_control": True},
    {"prompt": "How many moons orbit Jupiter and which four did Galileo discover?", "expected": [], "negative_control": True},
]


def _run_tier(
    tier_name: str,
    skills: List[Dict[str, Any]],
    prompts: List[Dict[str, Any]],
    *,
    embed_mode: str,
    top_k: int = 3,
) -> Dict[str, Any]:
    with isolated_vault(embed_mode=embed_mode) as ctx:
        conn = open_write_conn(ctx["db_path"], has_sqlite_vec=ctx["has_sqlite_vec"])
        skill_tokens: Dict[str, int] = {}
        tok_name = ""
        for sk in skills:
            full_text = f"# {sk['title']}\n\n{sk['body']}"
            tcnt, tok_name = count_tokens(full_text)
            skill_tokens[sk["id"]] = tcnt
            emb = ctx["embed"](build_embed_text(sk["title"], sk["body"]))
            insert_note(
                conn,
                note_id=sk["id"],
                title=sk["title"],
                body=sk["body"],
                category="skill",
                tags=sk["tags"],
                provenance="agent-config-sync",
                embedding=emb,
                vec_index=ctx["vec_index"],
                has_sqlite_vec=ctx["has_sqlite_vec"],
            )
        conn.commit()
        conn.close()

        baseline_per_prompt = sum(skill_tokens.values())
        client = TestClient(app)

        # Warmup 1 request to avoid cold client startup bias in latency numbers
        client.post(
            "/search/v2",
            json={"query": "warmup query", "category": "skill", "limit": top_k, "strict_match": True, "record_ledger": False},
        )

        latencies_ms: List[float] = []
        total_baseline_tokens = 0
        total_selected_top1_tokens = 0
        total_selected_top3_tokens = 0
        in_domain_total = 0
        recall_at_1_hits = 0
        recall_at_3_hits = 0
        precision_top1_sum = 0.0
        precision_top3_sum = 0.0
        neg_total = 0
        neg_abstained = 0
        per_prompt_details: List[Dict[str, Any]] = []

        for item in prompts:
            q = item["prompt"]
            expected = set(item["expected"])
            is_neg = bool(item.get("negative_control"))

            t0 = time.perf_counter()
            resp = client.post(
                "/search/v2",
                json={
                    "query": q,
                    "category": "skill",
                    "limit": top_k,
                    "strict_match": True,
                    "record_ledger": False,
                },
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert resp.status_code == 200, resp.text
            data = resp.json()
            latencies_ms.append(elapsed_ms)

            hits = data.get("results") or []
            returned_ids = [h["note_id"] for h in hits]
            top1_ids = returned_ids[:1]
            top3_ids = returned_ids[:3]

            top1_toks = sum(skill_tokens.get(nid, 0) for nid in top1_ids)
            top3_toks = sum(skill_tokens.get(nid, 0) for nid in top3_ids)
            total_baseline_tokens += baseline_per_prompt
            total_selected_top1_tokens += top1_toks
            total_selected_top3_tokens += top3_toks

            if is_neg:
                neg_total += 1
                if data.get("no_match") is True and len(hits) == 0:
                    neg_abstained += 1
            else:
                in_domain_total += 1
                if returned_ids and returned_ids[0] in expected:
                    recall_at_1_hits += 1
                if any(nid in expected for nid in top3_ids):
                    recall_at_3_hits += 1
                if top1_ids:
                    precision_top1_sum += sum(1 for nid in top1_ids if nid in expected) / len(top1_ids)
                if top3_ids:
                    precision_top3_sum += sum(1 for nid in top3_ids if nid in expected) / len(top3_ids)

            per_prompt_details.append(
                {
                    "prompt": q[:90],
                    "negative_control": is_neg,
                    "expected": sorted(expected),
                    "returned": returned_ids,
                    "no_match": bool(data.get("no_match")),
                    "baseline_tokens": baseline_per_prompt,
                    "selected_top1_tokens": top1_toks,
                    "selected_top3_tokens": top3_toks,
                    "latency_ms": round(elapsed_ms, 2),
                }
            )

        avg_baseline = total_baseline_tokens / max(1, len(prompts))
        avg_top1 = total_selected_top1_tokens / max(1, len(prompts))
        avg_top3 = total_selected_top3_tokens / max(1, len(prompts))
        savings_top1_pct = (1.0 - (total_selected_top1_tokens / max(1, total_baseline_tokens))) * 100.0
        savings_top3_pct = (1.0 - (total_selected_top3_tokens / max(1, total_baseline_tokens))) * 100.0

        return {
            "tier": tier_name,
            "skill_count": len(skills),
            "prompt_count": len(prompts),
            "in_domain_prompts": in_domain_total,
            "negative_control_prompts": neg_total,
            "tokenizer": tok_name,
            "embed_backend": ctx["embed_backend"],
            "vector_backend": ctx["vector_backend"],
            "baseline_tokens_per_prompt": round(avg_baseline, 1),
            "selected_tokens_top1": round(avg_top1, 1),
            "selected_tokens_per_prompt": round(avg_top3, 1),
            "token_savings_top1_pct": round(savings_top1_pct, 2),
            "token_savings_pct": round(savings_top3_pct, 2),
            "recall_at_1": round(recall_at_1_hits / max(1, in_domain_total), 4),
            "recall_at_3": round(recall_at_3_hits / max(1, in_domain_total), 4),
            "precision_at_1": round(precision_top1_sum / max(1, in_domain_total), 4),
            "precision_injected": round(precision_top3_sum / max(1, in_domain_total), 4),
            "negative_control_abstention_rate": (
                round(neg_abstained / neg_total, 4) if neg_total else None
            ),
            "latency": latency_summary(latencies_ms),
            "details": per_prompt_details,
        }


def run_benchmark(*, embed_mode: str = "onnx", top_k: int = 3) -> Dict[str, Any]:
    tier_a = _run_tier(
        "cognitum_parity_12",
        SKILLS_CATALOG[:12],
        TIER_A_PROMPTS,
        embed_mode=embed_mode,
        top_k=top_k,
    )
    tier_b = _run_tier(
        "real_scale_60",
        SKILLS_CATALOG,
        TIER_A_PROMPTS + TIER_B_EXTRA_PROMPTS,
        embed_mode=embed_mode,
        top_k=top_k,
    )
    return {
        "benchmark": "skill_selection_token_savings",
        "env": env_metadata(
            embed_backend=tier_b["embed_backend"],
            vector_backend=tier_b["vector_backend"],
        ),
        "reference_baseline": {
            "cognitum_published_12_skills": {
                "baseline_tokens": 2640,
                "selected_tokens": 465,
                "token_savings_pct": 82.4,
                "source": "https://www.lamlab.ai/cognitum (12 synthetic prompts)",
            }
        },
        "tiers": {
            "cognitum_parity_12": tier_a,
            "real_scale_60": tier_b,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Neural Vault skill selection token-savings benchmark")
    parser.add_argument("--embed-mode", default="onnx", choices=["onnx", "onnx-strict", "hash"])
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    result = run_benchmark(embed_mode=args.embed_mode, top_k=args.top_k)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    summary = {
        k: {kk: vv for kk, vv in v.items() if kk != "details"}
        for k, v in result["tiers"].items()
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
