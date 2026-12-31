# brain/models.py
from __future__ import annotations

import re
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_serializer
from typing import Annotated, Any, Optional, List, Dict, Literal


# --- Notes ---
class Note(BaseModel):
    id: str
    title: str
    category: str = "general"
    body: str
    tags: List[str] = []
    strength: float = 4.0
    created_at: str
    updated_at: str


class NotePreview(BaseModel):
    id: str
    title: str
    category: str
    score: float = 0.0
    snippet: str = ""


# --- Synaptic Links ---
class SynapticLink(BaseModel):
    id: int
    source_id: str
    target_id: str
    relation: str = "related_to"
    base_strength: float
    reinforcement: float
    effective_strength: float
    decay_factor: float
    traversal_count: int
    last_traversed: Optional[str] = None


# --- Personality ---
class PersonalityFacet(BaseModel):
    id: str
    domain: str
    key: str
    value: str
    confidence: float = 0.5
    evidence_count: int = 1
    first_seen: str
    last_reinforced: str


class PersonalityUpdate(BaseModel):
    domain: str
    key: str
    value: str
    session_id: Optional[str] = None


# --- Toolbox ---
class ToolboxEntry(BaseModel):
    id: str
    category: str
    name: str
    description: Optional[str] = None
    usage_pattern: Optional[str] = None
    dependencies: List[str] = []
    status: str = "active"
    success_rate: float = 1.0
    last_used: Optional[str] = None
    use_count: int = 0
    failure_modes: List[Dict] = []
    workarounds: List[str] = []
    notes: Optional[str] = None


# --- Sessions ---
class SessionStart(BaseModel):
    # Declared agent identity, e.g. codex-laptop or cron-<job>. Defaults to
    # "" (instead of 422-ing on a missing field) so an undeclared caller still
    # registers and gets the anonymous-source identity_warning — warn-only by
    # explicit owner decision, never reject. Bare "cli"/"mcp" are anonymous too.
    source: str = ""
    # Company mode only. Must match the profile employee_email when set.
    confirm_email: Optional[str] = None
    # Optional scope for additive scoped_index context bundle.
    scope: Optional[str] = None


class SessionArtifact(BaseModel):
    type: str  # url, document, image, code, transcript, insight
    content: str
    source_url: Optional[str] = None
    metadata: Dict = {}


class SessionEnd(BaseModel):
    summary: Optional[str] = None
    topics: List[str] = []


class Session(BaseModel):
    id: str
    source: str
    started_at: str
    ended_at: Optional[str] = None
    topics: List[str] = []
    summary: Optional[str] = None


# --- Content-free session capture status (capture-status.v1) ---
CAPTURE_STATUS_SCHEMA_VERSION = "capture-status.v1"
CaptureLifecycleStatus = Literal["open", "closed"]


class CaptureStatusResponse(BaseModel):
    """Bounded semantic-capture signal; never includes captured content."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["capture-status.v1"] = CAPTURE_STATUS_SCHEMA_VERSION
    session_id: str
    lifecycle_status: CaptureLifecycleStatus
    insight_count: int = Field(..., ge=0)
    artifact_count: int = Field(..., ge=0)
    capture_count: int = Field(..., ge=0)
    capture_ready: bool


# --- Bounded continuation (continuation.v1) ---
CONTINUATION_SCHEMA_VERSION = "continuation.v1"
ContinuationHealth = Literal["ready", "gaps_present", "empty"]
ContinuationCompleteness = Literal["complete", "incomplete"]

# Closed caller_source contract for continuation access auditing.
# Full-match only: never strip or truncate into validity.
CALLER_SOURCE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
CALLER_SOURCE_UNKNOWN = "unknown"

# Response field bounds — keep eight worst-case items under the query byte cap.
CONTINUATION_ID_MAX_LEN = 64
CONTINUATION_SOURCE_MAX_LEN = 64  # matches CALLER_SOURCE_RE
CONTINUATION_TIMESTAMP_MAX_LEN = 64
CONTINUATION_SUMMARY_MAX_LEN = 1500
CONTINUATION_TOPIC_MAX_LEN = 64
CONTINUATION_TOPICS_MAX = 8
CONTINUATION_UNKNOWN_FIELD_MAX_LEN = 64
CONTINUATION_UNKNOWN_FIELDS_MAX = 8
CONTINUATION_ITEMS_MAX = 8
CONTINUATION_WARNINGS_MAX = 5
CONTINUATION_WARNING_MAX_LEN = 120
# Final continuation_query JSON envelope (MCP json.dumps, no indent).
CONTINUATION_QUERY_SERIALIZED_CAP = 24_000


def normalize_caller_source(raw: Optional[str]) -> str:
    """Return raw unchanged when it fully matches CALLER_SOURCE_RE, else unknown."""
    if isinstance(raw, str) and CALLER_SOURCE_RE.fullmatch(raw):
        return raw
    return CALLER_SOURCE_UNKNOWN


class ContinuationStrictModel(BaseModel):
    """Base for continuation.v1 wire models — unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")


class ContinuationQueryRequest(ContinuationStrictModel):
    schema_version: Literal["continuation.v1"] = CONTINUATION_SCHEMA_VERSION
    caller_source: str
    limit: int = Field(default=5, ge=1, le=8)


class ContinuationCounts(ContinuationStrictModel):
    closed: int = Field(..., ge=0, le=CONTINUATION_ITEMS_MAX)
    gaps: int = Field(default=0, ge=0, le=CONTINUATION_ITEMS_MAX)


ContinuationWarningStr = Annotated[
    str, StringConstraints(max_length=CONTINUATION_WARNING_MAX_LEN)
]
ContinuationTopicStr = Annotated[
    str, StringConstraints(max_length=CONTINUATION_TOPIC_MAX_LEN)
]
ContinuationUnknownFieldStr = Annotated[
    str, StringConstraints(max_length=CONTINUATION_UNKNOWN_FIELD_MAX_LEN)
]


class ContinuationStatusResponse(ContinuationStrictModel):
    schema_version: Literal["continuation.v1"] = CONTINUATION_SCHEMA_VERSION
    health: ContinuationHealth
    counts: ContinuationCounts
    latest_closed_at: Optional[str] = Field(
        default=None, max_length=CONTINUATION_TIMESTAMP_MAX_LEN
    )
    warnings: List[ContinuationWarningStr] = Field(
        default_factory=list, max_length=CONTINUATION_WARNINGS_MAX
    )


class ContinuationSessionItem(ContinuationStrictModel):
    id: str = Field(..., max_length=CONTINUATION_ID_MAX_LEN)
    source: str = Field(..., max_length=CONTINUATION_SOURCE_MAX_LEN)
    started_at: str = Field(..., max_length=CONTINUATION_TIMESTAMP_MAX_LEN)
    ended_at: str = Field(..., max_length=CONTINUATION_TIMESTAMP_MAX_LEN)
    summary: Optional[str] = Field(default=None, max_length=CONTINUATION_SUMMARY_MAX_LEN)
    topics: List[ContinuationTopicStr] = Field(
        default_factory=list, max_length=CONTINUATION_TOPICS_MAX
    )
    artifact_count: int = 0
    completeness: ContinuationCompleteness
    unknown_fields: List[ContinuationUnknownFieldStr] = Field(
        default_factory=list, max_length=CONTINUATION_UNKNOWN_FIELDS_MAX
    )


class ContinuationQueryResponse(ContinuationStrictModel):
    schema_version: Literal["continuation.v1"] = CONTINUATION_SCHEMA_VERSION
    health: ContinuationHealth
    items: List[ContinuationSessionItem] = Field(
        default_factory=list, max_length=CONTINUATION_ITEMS_MAX
    )
    warnings: List[ContinuationWarningStr] = Field(
        default_factory=list, max_length=CONTINUATION_WARNINGS_MAX
    )


# --- Patterns ---
class Pattern(BaseModel):
    id: str
    type: str
    description: str
    evidence: List[Dict] = []
    confidence: float
    times_surfaced: int = 0
    created_at: str
    last_seen: str


# --- Ingest ---
class IngestJob(BaseModel):
    id: int
    artifact_id: Optional[int] = None
    status: str = "pending"
    priority: int = 3


# --- Paths ---
class ContextPath(BaseModel):
    name: str
    note_ids: List[str] = []
    search_query: Optional[str] = None
    recall_count: int = 0


# --- Search ---
class SearchRequest(BaseModel):
    query: str
    limit: int = 10
    domain: Optional[str] = None
    category: Optional[str] = None
    session_context: Optional[str] = None
    session_id: Optional[str] = None
    caller_source: Optional[str] = None
    record_ledger: bool = True
    strict_match: bool = True
    min_vec_sim: Optional[float] = Field(default=None, allow_inf_nan=False)
    min_bm25_score: Optional[float] = Field(default=None, allow_inf_nan=False)
    jev_rerank: bool = False
    jev_timeout_ms: int = Field(default=750, ge=100, le=1500)


class SearchResult(BaseModel):
    note_id: str
    title: str
    category: str
    score: float
    synaptic_score: float = 0.0
    snippet: str = ""
    categorization_status: str = "completed"
    categorization_confidence: Optional[float] = None
    # Portal identity. source_ref is the column portal_source_ref
    # ("pm-knowledge:<uuid>"), or null. generation is portal_generation, or null.
    # tags is the note's tag list. Tags are not authoritative for identity.
    source_ref: Optional[str] = None
    generation: Optional[int] = None
    tags: List[str] = []
    # Contract v3. The portal copy of the search fixture must match these.
    sensitivity: Optional[str] = None
    project_ids: List[str] = []
    division: Optional[str] = None
    reader_grants: List[str] = []
    publication_state: Optional[str] = None
    valid_until: Optional[str] = None
    owner: Optional[str] = None
    updated_at: Optional[str] = None
    source_url: Optional[str] = None
    # Present only when the note has a label. NULL is omitted, not defaulted.
    rights: Optional[str] = None
    freshness_band: Optional[Literal["fresh", "aging", "stale", "expired"]] = None
    refresh_required: bool = False
    last_confirmed_at: Optional[str] = None
    outcome_score: float = 0.0
    distinct_agent_confirmations: int = 0
    resolved_by: Optional[List[Dict[str, Any]]] = None
    superseded_by: Optional[str] = None
    contradicts: Optional[List[str]] = None
    applicable_skills: Optional[List[Dict[str, Any]]] = None
    _contract_v3: bool = False

    @model_serializer(mode="wrap")
    def _serialize_hit(self, handler, _info):
        data = handler(self)
        if data.get("rights") is None:
            data.pop("rights", None)
        # Omit optional typed-edge enrichments when absent so existing
        # personal and contract-v3 search payloads keep exact schema keys.
        for key in ("resolved_by", "superseded_by", "contradicts", "applicable_skills"):
            if data.get(key) is None:
                data.pop(key, None)
        # Contract v3 (company portal POST /search/): preserve exact schema keys
        # regardless of note age or freshness signals.
        if self._contract_v3:
            for key in ("freshness_band", "refresh_required", "last_confirmed_at",
                        "outcome_score", "distinct_agent_confirmations",
                        "resolved_by", "superseded_by", "contradicts",
                        "applicable_skills"):
                data.pop(key, None)
        return data


# --- Project brief (cross-agent compact context) ---
class BriefRequest(BaseModel):
    scope: str
    limit: int = 5
    mode: Literal["default", "plan", "review"] = "default"


class BriefResponse(BaseModel):
    scope: str
    preferences_and_rules: List[Dict[str, Any]] = []
    procedures_and_playbooks: List[Dict[str, Any]] = []
    active_handoffs: List[Dict[str, Any]] = []
    solved_problems: List[Dict[str, Any]] = []
    applicable_skills: List[Dict[str, Any]] = []
    mode: Optional[Literal["default", "plan", "review"]] = None
    principles: List[Dict[str, Any]] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _serialize_brief(self, handler, _info):
        data = handler(self)
        is_default_mode = data.get("mode") in (None, "default")
        if is_default_mode:
            data.pop("mode", None)
        if not data.get("principles") and is_default_mode:
            data.pop("principles", None)
        return data


class SearchResponseV2(BaseModel):
    results: List[SearchResult]
    no_match: bool
    no_match_reason: Optional[str] = None
    recall_event_id: Optional[int] = None
    top_raw_vec_sim: Optional[float] = None
    top_raw_bm25: Optional[float] = None


# --- Working Memory ---
class WorkingMemory(BaseModel):
    personality_summary: Dict = {}
    active_paths: List[ContextPath] = []
    recent_topics: List[str] = []
    hub_nodes: List[NotePreview] = []
    toolbox_summary: Dict = {}
    flagged_issues: List[str] = []


# --- Health ---
class VaultHealth(BaseModel):
    score: float  # 0-100
    total_notes: int
    eligible_notes: int = 0  # non-cluster, non-retracted, non-rejected primary notes
    total_links: int
    cold_links: int = 0  # links_archive count (P6 hot/cold tier)
    embedding_count: int = 0  # vec_chunks_v2 row count (P11)
    eligible_embedding_count: int = 0  # distinct eligible notes in vec_chunks_v2
    missing_embedding_count: int = 0  # eligible notes lacking a vec_chunks_v2 vector
    embedding_coverage: float = 0.0  # 0.0-1.0, eligible_embedding_count / eligible_notes
    orphan_count: int = 0
    stale_count: int = 0
    contradiction_count: int = 0
    last_lint: Optional[str] = None
    # Vector-search health (2026-07-05). vec_search_ok is False once a KNN
    # query exhausts the retry ladder (semantic search hard-down); degraded
    # events count retries that served a smaller-than-requested k.
    vec_search_ok: bool = True
    vec_degraded_events: int = 0
    # Tombstoned index rows: vectors/FTS whose note was deleted (report-only).
    # These steal KNN candidate slots and waste scan time; lint surfaces them
    # so recurrence is visible. No auto-delete from /health.
    tombstoned_vector_count: int = 0
    tombstoned_chunk_count: int = 0
    # A running process can still have a stalled queue. Report the last
    # successful write and the age of the oldest pending item separately.
    last_note_at: Optional[str] = None
    oldest_pending_hours: float = 0.0
    ingest_stalled: bool = False
    issues: List[str] = []
