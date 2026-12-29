-- brain/schema.sql

-- Core knowledge nodes (migrated from existing).
-- P4 (2026-05-01): is_cluster flags auto-aggregated topic-summary notes.
-- These have kitchen-sink vocabulary that fuzzy-matches everything, so
-- the link_worker MUST exclude them as auto-link endpoints. Search and
-- the graph viewer can still surface them; only edge-creation is gated.
CREATE TABLE IF NOT EXISTS notes (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'general',
    body TEXT NOT NULL,
    tags TEXT DEFAULT '[]',       -- JSON array
    strength REAL DEFAULT 4.0,
    is_cluster INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    -- Agent-contribution metadata (2026-07-05). Previously accepted by
    -- /ingest/classified but dropped; the AGENTS.md tag/body workarounds
    -- (provenance:X / valid_until:X in tags, "Source:" in body) remain
    -- read-compatible. Nullable so historical rows stay valid.
    provenance TEXT,              -- codex | claude | local-agents | cron | human
    source_url TEXT,              -- origin of a claim-bearing note
    valid_until TEXT,             -- ISO date; perishable-knowledge expiry
    retracted_at TEXT,            -- ISO time; tombstone hides the note from reads
    retract_reason TEXT,          -- admin reason; profile keys cannot set this
    -- Portal identity. Set at ingest. Reclassify, retag, and edit must not
    -- change these. Tags may still carry source_ref: for old readers.
    portal_source_ref TEXT,       -- pm-knowledge:<uuid>
    portal_generation INTEGER,    -- publicationGeneration, >= 1
    -- Employee read rule (company vault). Defaults hide a native note.
    sensitivity TEXT NOT NULL DEFAULT 'unknown'
        CHECK (sensitivity IN ('unknown','public','internal','restricted','confidential')),
    publication_state TEXT NOT NULL DEFAULT 'quarantine'
        CHECK (publication_state IN (
            'quarantine','pending_veto','published','vetoed','superseded','archived'
        )),
    project_ids TEXT NOT NULL DEFAULT '[]',
    division TEXT,
    reader_grants TEXT NOT NULL DEFAULT '[]',
    -- NULL means unset. Reads omit it. Do not default a label: the portal
    -- treats a missing value as citation-only, and a backfill fills NULL only.
    rights TEXT
        CHECK (rights IN ('staff_work','licensed_citation','supplier_internal','unknown')),
    owner TEXT,
    approved_by TEXT,
    approval_digest TEXT,
    superseded_by TEXT,
    -- Two-axis freshness tracking (additive, nullable/defaulted for live DBs).
    last_confirmed_at TEXT,
    stale_after_days INTEGER,
    watched_paths TEXT DEFAULT '[]',
    refresh_required INTEGER NOT NULL DEFAULT 0,
    -- Optional human-in-the-loop review status (defaults to approved for compatibility).
    review_status TEXT NOT NULL DEFAULT 'approved'
        CHECK (review_status IN ('approved','pending','rejected')),
    reviewed_at TEXT,
    reviewed_by TEXT
);
CREATE INDEX IF NOT EXISTS idx_notes_is_cluster ON notes(is_cluster) WHERE is_cluster = 1;
CREATE INDEX IF NOT EXISTS idx_notes_portal_source ON notes(portal_source_ref);
CREATE INDEX IF NOT EXISTS idx_notes_failed_path_updated
    ON notes(updated_at DESC)
    WHERE category = 'failed-path' OR tags LIKE '%failed-path%';

-- Audit row for POST /admin/notes/redact. The value itself is not stored.
CREATE TABLE IF NOT EXISTS note_redactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    note_id TEXT NOT NULL,
    rule TEXT NOT NULL,
    value_sha256 TEXT NOT NULL,
    reason TEXT NOT NULL,
    redacted_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_note_redactions_note ON note_redactions(note_id);

-- Durable veto ledger. Upserts keep the MAX revoked_through_generation.
-- A generation <= that value cannot be read or written for the source_ref.
CREATE TABLE IF NOT EXISTS portal_revocations (
    portal_source_ref TEXT PRIMARY KEY,
    revoked_through_generation INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);

-- Full-text search. P5 (2026-05-01): fielded layout so BM25 can weight
-- title hits above body hits above tag hits. Old single-`content` column
-- was migrated by scripts/migrate_fts_fielded.py.
CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
    note_id UNINDEXED,
    title,
    body,
    tags,
    tokenize='unicode61 remove_diacritics 2'
);

-- Vector embeddings created separately (sqlite-vec syntax varies by version)

-- Store typed links, their provenance and the run that created them.
-- Older databases may contain free-text relations.
CREATE TABLE IF NOT EXISTS links (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    relation TEXT NOT NULL DEFAULT 'related_to'
        CHECK (relation IN (
            'related_to', 'cites', 'derives_from', 'contradicts',
            'supports', 'refines', 'precedes', 'similar_to',
            'co_occurs', 'personality_link',
            'solution_to', 'superseded_by', 'applies_to', 'anchors', 'references'
        )),
    base_strength REAL NOT NULL DEFAULT 0.5,
    reinforcement REAL NOT NULL DEFAULT 0.0,
    effective_strength REAL NOT NULL DEFAULT 0.5,
    decay_factor REAL NOT NULL DEFAULT 1.0,
    traversal_count INTEGER NOT NULL DEFAULT 0,
    last_traversed TEXT,
    created_at TEXT NOT NULL,
    -- Where the link came from. Lets tier_worker downweight noisy
    -- provenances (e.g., legacy_pre_p3) and lets eval distinguish
    -- model-derived edges from rule-derived ones.
    provenance TEXT NOT NULL DEFAULT 'unknown'
        CHECK (provenance IN (
            'manual', 'embedding', 'hebbian', 'lint',
            'co_occurrence', 'personality', 'domain_cohesion',
            'wikilink', 'legacy_pre_p3', 'unknown', 'orphan_guard',
            'solution_to_mining', 'solution_to_audit', 'dedup_audit'
        )),
    -- Free-form JSON describing why this link exists (shared nouns,
    -- cosine score, source paragraph offset, etc.). Schema-less by design.
    evidence_json TEXT NOT NULL DEFAULT '{}',
    -- Worker run that created this row. Lets us bulk-revert a bad batch.
    created_by_run_id TEXT,
    UNIQUE(source_id, target_id, relation)
);
CREATE INDEX IF NOT EXISTS idx_links_source ON links(source_id);
CREATE INDEX IF NOT EXISTS idx_links_target ON links(target_id);
CREATE INDEX IF NOT EXISTS idx_links_effective ON links(effective_strength DESC);
-- Composite indexes match hot-path queries: ordered link expansion + prune scan.
CREATE INDEX IF NOT EXISTS idx_links_source_strength ON links(source_id, effective_strength DESC);
CREATE INDEX IF NOT EXISTS idx_links_target_strength ON links(target_id, effective_strength DESC);
CREATE INDEX IF NOT EXISTS idx_links_relation ON links(relation, source_id, target_id);
CREATE INDEX IF NOT EXISTS idx_links_prune ON links(effective_strength, traversal_count, created_at);
-- P14: provenance.created_by_run_id is the rollback key for a bad batch
-- (`DELETE FROM links WHERE created_by_run_id = ?`). Without an index that
-- DELETE is a full table scan.
CREATE INDEX IF NOT EXISTS idx_links_run_id ON links(created_by_run_id) WHERE created_by_run_id IS NOT NULL;

-- P6 (2026-05-01): cold-tier archive. Mirrors `links` schema 1:1 plus
-- archive_reason / archived_at. Edges land here when tier_worker decides
-- they're stale; if /links/reinforce/{id} is later called with their id
-- they're promoted back to `links`. The vault never loses knowledge —
-- it just keeps the hot graph small enough to be useful.
CREATE TABLE IF NOT EXISTS links_archive (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    relation TEXT NOT NULL DEFAULT 'related_to'
        CHECK (relation IN (
            'related_to', 'cites', 'derives_from', 'contradicts',
            'supports', 'refines', 'precedes', 'similar_to',
            'co_occurs', 'personality_link',
            'solution_to', 'superseded_by', 'applies_to', 'anchors', 'references'
        )),
    base_strength REAL NOT NULL DEFAULT 0.5,
    reinforcement REAL NOT NULL DEFAULT 0.0,
    effective_strength REAL NOT NULL DEFAULT 0.5,
    decay_factor REAL NOT NULL DEFAULT 1.0,
    traversal_count INTEGER NOT NULL DEFAULT 0,
    last_traversed TEXT,
    created_at TEXT NOT NULL,
    provenance TEXT NOT NULL DEFAULT 'unknown'
        CHECK (provenance IN (
            'manual', 'embedding', 'hebbian', 'lint',
            'co_occurrence', 'personality', 'domain_cohesion',
            'wikilink', 'legacy_pre_p3', 'unknown', 'orphan_guard',
            'solution_to_mining', 'solution_to_audit', 'dedup_audit'
        )),
    evidence_json TEXT NOT NULL DEFAULT '{}',
    created_by_run_id TEXT,
    archived_at TEXT NOT NULL,
    archive_reason TEXT NOT NULL,
    UNIQUE(source_id, target_id, relation)
);
CREATE INDEX IF NOT EXISTS idx_archive_source ON links_archive(source_id);
CREATE INDEX IF NOT EXISTS idx_archive_target ON links_archive(target_id);
CREATE INDEX IF NOT EXISTS idx_archive_reason ON links_archive(archive_reason);

-- Audit trail for every tier transition. Lets us measure churn,
-- spot bad demote rules, and reconstruct the link's career.
CREATE TABLE IF NOT EXISTS demote_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    link_pair_key TEXT NOT NULL,           -- "{source}|{target}|{relation}"
    direction TEXT NOT NULL CHECK (direction IN ('demote', 'promote')),
    reason TEXT NOT NULL,
    effective_strength_at_event REAL,
    traversal_count_at_event INTEGER,
    event_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_demote_log_event ON demote_log(event_at DESC);
CREATE INDEX IF NOT EXISTS idx_demote_log_pair ON demote_log(link_pair_key);

-- Personality graph
CREATE TABLE IF NOT EXISTS personality (
    id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.5,
    evidence_count INTEGER NOT NULL DEFAULT 1,
    first_seen TEXT NOT NULL,
    last_reinforced TEXT NOT NULL,
    source_sessions TEXT DEFAULT '[]',
    UNIQUE(domain, key)
);
CREATE INDEX IF NOT EXISTS idx_personality_domain ON personality(domain);

-- Toolbox (procedural memory)
CREATE TABLE IF NOT EXISTS toolbox (
    id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    name TEXT NOT NULL,
    description TEXT,
    usage_pattern TEXT,
    dependencies TEXT DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'active',
    success_rate REAL DEFAULT 1.0,
    last_used TEXT,
    use_count INTEGER NOT NULL DEFAULT 0,
    failure_modes TEXT DEFAULT '[]',
    workarounds TEXT DEFAULT '[]',
    notes TEXT,
    -- Pack metadata (additive, nullable). Existing rows stay NULL.
    pack TEXT,
    repos TEXT,
    when_task TEXT
);
CREATE INDEX IF NOT EXISTS idx_toolbox_category ON toolbox(category);
CREATE INDEX IF NOT EXISTS idx_toolbox_status ON toolbox(status);

-- Sessions
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    topics TEXT DEFAULT '[]',
    summary TEXT,
    personality_updates TEXT DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_source_ended ON sessions(source, ended_at);
CREATE INDEX IF NOT EXISTS idx_notes_provenance ON notes(provenance);

-- Company vault profile keys. Personal mode leaves the table empty.
CREATE TABLE IF NOT EXISTS agent_profiles (
    id TEXT PRIMARY KEY,
    slug TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    employee_email TEXT,
    surface TEXT NOT NULL,
    api_key_hash TEXT NOT NULL UNIQUE,
    key_prefix TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    service INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_profiles_hash ON agent_profiles(api_key_hash);
CREATE INDEX IF NOT EXISTS idx_agent_profiles_active ON agent_profiles(active);

-- Continuation access audit (metadata-only; never store returned content).
-- Consulted by GET/POST /sessions/continuation/*; not enqueued for ingest.
CREATE TABLE IF NOT EXISTS continuation_access_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    accessed_at TEXT NOT NULL,
    operation TEXT NOT NULL CHECK (operation IN ('status', 'query')),
    caller_source TEXT NOT NULL,
    requested_limit INTEGER,
    returned_count INTEGER,
    health TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_continuation_access_at
    ON continuation_access_log(accessed_at DESC);

-- Session artifacts
CREATE TABLE IF NOT EXISTS session_artifacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    type TEXT NOT NULL,
    content TEXT NOT NULL,
    source_url TEXT,
    metadata TEXT DEFAULT '{}',
    ingested INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_artifacts_session ON session_artifacts(session_id);
CREATE INDEX IF NOT EXISTS idx_artifacts_ingested ON session_artifacts(ingested);
-- P14: pattern_worker.detect_knowledge_gaps filters by (type, created_at).
-- Without this index a full table scan + sort is the only plan SQLite has.
CREATE INDEX IF NOT EXISTS idx_artifacts_type_created ON session_artifacts(type, created_at DESC);

-- Patterns. Identity is (type, description) — no synthetic id. The previous
-- schema used hash(description) % 10000 which was process-randomized AND
-- collision-prone (P2.3 migration 2026-05-01).
CREATE TABLE IF NOT EXISTS patterns (
    type TEXT NOT NULL,
    description TEXT NOT NULL,
    evidence TEXT DEFAULT '[]',
    confidence REAL NOT NULL DEFAULT 0.5,
    times_surfaced INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    PRIMARY KEY (type, description)
);
CREATE INDEX IF NOT EXISTS idx_patterns_type ON patterns(type);
CREATE INDEX IF NOT EXISTS idx_patterns_confidence ON patterns(confidence DESC);
CREATE INDEX IF NOT EXISTS idx_patterns_type_last_seen ON patterns(type, last_seen DESC);

-- Notes lookups by category + recency (worker queries, viewer aggregations).
CREATE INDEX IF NOT EXISTS idx_notes_category_updated ON notes(category, updated_at DESC);

-- Worker state: persistent watermarks so restarts don't refire scheduled jobs.
CREATE TABLE IF NOT EXISTS worker_state (
    worker_name TEXT PRIMARY KEY,
    last_success_at TEXT NOT NULL,
    last_success_payload TEXT,
    notes TEXT
);

-- Ingest queue
CREATE TABLE IF NOT EXISTS ingest_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    artifact_id INTEGER REFERENCES session_artifacts(id),
    status TEXT NOT NULL DEFAULT 'pending',
    priority INTEGER NOT NULL DEFAULT 3,
    created_at TEXT NOT NULL,
    processed_at TEXT,
    error TEXT,
    -- Event timestamps (2026-08-06). created_at is the ENQUEUE time, so it
    -- cannot date a state transition: a replayed artifact carries its original
    -- created_at (often months old), which made a row claimed seconds ago by a
    -- healthy worker read as "stuck for 1973h", and made a failure that
    -- happened today invisible to a recent-failures window.
    processing_started_at TEXT,  -- set when the worker claims the row
    failed_at TEXT               -- set when the row transitions to 'failed'
);
CREATE INDEX IF NOT EXISTS idx_ingest_status ON ingest_queue(status, priority);

-- Async note categorization. Notes are committed before the remote decision so
-- reads/searches never wait on a provider. A job is versioned by the note's
-- content hash; attempts are retained so provider responses and failure
-- evidence are not overwritten by retries.
-- Job statuses: pending, processing, completed, failed, superseded, kept_legacy.
-- Attempt statuses: processing, completed, failed, superseded, kept_legacy.
CREATE TABLE IF NOT EXISTS categorization_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    note_id TEXT NOT NULL REFERENCES notes(id),
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN (
            'pending', 'processing', 'completed', 'failed', 'superseded', 'kept_legacy'
        )),
    primary_tag TEXT,
    category TEXT,
    secondary_tags TEXT DEFAULT '[]',
    confidence REAL,
    provider TEXT,
    raw_response TEXT,
    error TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    processing_started_at TEXT,
    completed_at TEXT,
    next_eligible_at TEXT,
    last_attempt_no INTEGER NOT NULL DEFAULT 0,
    baseline_category TEXT NOT NULL DEFAULT 'unsorted',
    UNIQUE(note_id, content_hash)
);
CREATE INDEX IF NOT EXISTS idx_categorization_status
    ON categorization_jobs(status, created_at);
CREATE INDEX IF NOT EXISTS idx_categorization_note
    ON categorization_jobs(note_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS categorization_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES categorization_jobs(id),
    attempt_no INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('processing', 'completed', 'failed', 'superseded', 'kept_legacy')
    ),
    provider TEXT,
    raw_response TEXT,
    error TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    UNIQUE(job_id, attempt_no)
);
CREATE INDEX IF NOT EXISTS idx_categorization_attempt_job
    ON categorization_attempts(job_id, attempt_no DESC);

-- Provider-wide throttling survives worker restarts. `not_before` is the
-- earliest UTC instant at which another job may be claimed for the provider.
CREATE TABLE IF NOT EXISTS categorization_provider_state (
    provider TEXT PRIMARY KEY,
    not_before TEXT,
    updated_at TEXT NOT NULL
);

-- Context paths
CREATE TABLE IF NOT EXISTS paths (
    name TEXT PRIMARY KEY,
    note_ids TEXT NOT NULL DEFAULT '[]',
    search_query TEXT,
    recall_count INTEGER NOT NULL DEFAULT 0,
    auto_expire_days INTEGER DEFAULT 30,
    created_at TEXT NOT NULL,
    last_recalled TEXT
);

-- 2026-05-15 Phase 1 Batch C: taxonomy_proposals
-- Surfaces candidate taxonomy.yaml edits proposed from sessions for human review.
CREATE TABLE IF NOT EXISTS taxonomy_proposals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    proposer_session_id TEXT,
    current_value TEXT,
    proposed_value TEXT NOT NULL,
    evidence_note_ids TEXT,
    confidence REAL DEFAULT 0.5,
    status TEXT DEFAULT 'pending' CHECK (status IN ('pending', 'accepted', 'rejected')),
    created_at TEXT NOT NULL,
    decided_at TEXT,
    decided_by TEXT
);
CREATE INDEX IF NOT EXISTS idx_taxonomy_proposals_status ON taxonomy_proposals(status);

-- Archive and restore audit. publication_state on an archive row is the
-- state to restore. Unarchive reads that, not the cold-store plaintext.
CREATE TABLE IF NOT EXISTS note_archive_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    note_id TEXT NOT NULL,
    op TEXT NOT NULL,
    publication_state TEXT,
    decision_sha256 TEXT NOT NULL,
    actor TEXT NOT NULL,
    reason TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_note_archive_events_note
    ON note_archive_events(note_id, id);

-- Closed-loop outcome ledger for notes, lessons, playbooks, and toolbox items.
CREATE TABLE IF NOT EXISTS note_outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_type TEXT NOT NULL DEFAULT 'note'
        CHECK (item_type IN ('note', 'lesson', 'playbook', 'toolbox')),
    item_id TEXT NOT NULL,
    session_id TEXT,
    recall_event_id INTEGER,
    agent_id TEXT NOT NULL DEFAULT 'unknown',
    helped INTEGER NOT NULL CHECK (helped IN (0, 1)),
    reason TEXT,
    tokens_saved_est INTEGER DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_outcomes_item
    ON note_outcomes(item_type, item_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_outcomes_session
    ON note_outcomes(session_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_outcomes_agent
    ON note_outcomes(item_type, item_id, agent_id);

-- Per-session recall attribution ledger (includes honest no-match records).
CREATE TABLE IF NOT EXISTS recall_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    caller_source TEXT NOT NULL DEFAULT 'unknown',
    trigger_kind TEXT NOT NULL DEFAULT 'search'
        CHECK (trigger_kind IN (
            'search', 'search_v2', 'playbook_match', 'stuck_rescue',
            'session_start', 'context_resolve'
        )),
    query TEXT NOT NULL,
    matched_ids TEXT NOT NULL DEFAULT '[]',
    result_count INTEGER NOT NULL DEFAULT 0,
    no_match INTEGER NOT NULL DEFAULT 0 CHECK (no_match IN (0, 1)),
    no_match_reason TEXT,
    top_raw_vec_sim REAL,
    top_raw_bm25 REAL,
    latency_ms REAL DEFAULT 0.0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_recall_ledger_session
    ON recall_ledger(session_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_recall_ledger_created
    ON recall_ledger(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_recall_ledger_no_match
    ON recall_ledger(no_match, created_at DESC);

-- Structured executable playbooks (trigger, ordered steps, checks, reasoning).
CREATE TABLE IF NOT EXISTS playbooks (
    slug TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    domain TEXT NOT NULL DEFAULT 'general',
    trigger_keywords TEXT NOT NULL DEFAULT '[]',
    trigger_globs TEXT NOT NULL DEFAULT '[]',
    trigger_regex TEXT,
    steps_json TEXT NOT NULL DEFAULT '[]',
    checks_json TEXT NOT NULL DEFAULT '[]',
    reasoning TEXT NOT NULL DEFAULT '',
    watched_paths TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'draft'
        CHECK (status IN ('draft', 'approved', 'deprecated')),
    author TEXT NOT NULL DEFAULT 'unknown',
    approved_by TEXT,
    approved_at TEXT,
    stale_after_days INTEGER NOT NULL DEFAULT 90,
    last_confirmed_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_playbooks_status ON playbooks(status, domain);

-- Rolling stuck-detection audit log for rescue tracking.
CREATE TABLE IF NOT EXISTS stuck_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    caller_source TEXT NOT NULL DEFAULT 'unknown',
    signature TEXT NOT NULL,
    reason TEXT NOT NULL,
    matched_playbook_slugs TEXT NOT NULL DEFAULT '[]',
    matched_note_ids TEXT NOT NULL DEFAULT '[]',
    rescued INTEGER NOT NULL DEFAULT 0 CHECK (rescued IN (0, 1)),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_stuck_events_session
    ON stuck_events(session_id, created_at DESC);

-- Deferred lesson_rule patterns held while their note awaits review approval.
CREATE TABLE IF NOT EXISTS pending_lesson_rules (
    note_id TEXT PRIMARY KEY REFERENCES notes(id),
    description TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT '[]',
    confidence REAL NOT NULL DEFAULT 0.7,
    origin TEXT NOT NULL DEFAULT 'lesson_rule_user',
    created_at TEXT NOT NULL
);

-- Evidence lives in the original artifact. Audits keep classifications, not transcripts.
CREATE TABLE IF NOT EXISTS learning_lessons (
    rule_id TEXT PRIMARY KEY,
    artifact_id INTEGER NOT NULL UNIQUE REFERENCES session_artifacts(id),
    note_id TEXT UNIQUE REFERENCES notes(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS learning_audits (
    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    fingerprint TEXT,
    finding TEXT NOT NULL,
    feedback TEXT NOT NULL,
    decision TEXT NOT NULL,
    rule_id TEXT REFERENCES learning_lessons(rule_id)
);
CREATE INDEX IF NOT EXISTS idx_learning_decisions ON learning_audits(decision, session_id);
CREATE TABLE IF NOT EXISTS learning_votes (
    session_id TEXT NOT NULL REFERENCES learning_audits(session_id) ON DELETE CASCADE,
    rule_id TEXT NOT NULL REFERENCES learning_lessons(rule_id),
    helped INTEGER NOT NULL CHECK(helped IN (0,1)),
    PRIMARY KEY (session_id, rule_id)
);
CREATE TABLE IF NOT EXISTS learning_clock (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    owner TEXT,
    lease_until INTEGER,
    hourly_at INTEGER,
    completed_at INTEGER
);
