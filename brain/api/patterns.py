# brain/api/patterns.py
"""Cross-session pattern recognition.

Schema invariants (post P2.3 migration 2026-05-01):
- Patterns are uniquely identified by (type, description) — no synthetic id.
- Read endpoints are idempotent. times_surfaced is only mutated by
  /patterns/{type}/{description}/surface (explicit signal of exposure).
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional
from urllib.parse import unquote

from fastapi import APIRouter
from pydantic import BaseModel, Field

from brain.database import read_query, write_query

router = APIRouter(prefix="/patterns", tags=["patterns"])

# Keep the response within the MCP result limit. Rows are sorted by
# descending confidence, so trimming keeps the strongest patterns.
_PATTERNS_CHAR_CAP = 12000

# Schema/field-name tokens that leaked into the patterns table as single-word
# "strategy" descriptions at confidence 1.00 (the session judge was emitting
# JSON keys like conf/hits/rule/session/tags as if they were reusable strategies).
# A real pattern description is a phrase that names a topic/file/query with a
# count; a bare single token that is one of these carries no signal.
_PATTERN_SCHEMA_FIELDS = frozenset({
    "conf", "hits", "rule", "rules", "session", "sessions", "tag", "tags",
    "type", "kind", "desc", "description", "evidence", "confidence",
    "count", "counts", "origin", "status", "outcome", "summary", "topic",
    "topics", "what", "worked", "failed", "applies", "applies_to", "id",
    "name", "value", "key", "keys", "meta", "metadata", "note", "notes",
    "query", "queries", "url", "urls", "path", "paths", "file", "files",
    "keyword", "keywords", "reason", "chars", "truncated", "null", "true",
    "false", "none",
})


# Distinctive schema/JudgeResult field names. The session judge emitted
# near-duplicate "strategy" and "lesson_rule" texts that enumerate these as if
# they were domain concepts — sometimes parenthesized
#   "…core concepts (conf, hits, rule, session) and covering them…"
# and sometimes quoted
#   "…the summary only covered 'conf, hits, rule, session'…".
# A comma-separated run of >=3 of them is the unambiguous tell; legitimate
# strategy prose never lists three of these fields in a row.
_JUDGE_FIELD_TOKENS = frozenset({
    "conf", "hits", "rule", "session", "tags", "evidence", "confidence",
    "origin", "status", "outcome", "kind", "applies_to", "times_surfaced",
    "what_worked", "what_failed",
})
_JUDGE_ALT = "|".join(sorted((re.escape(w) for w in _JUDGE_FIELD_TOKENS),
                             key=len, reverse=True))
_SCHEMA_RUN_RE = re.compile(
    rf"\b(?:{_JUDGE_ALT})\b(?:\s*,\s*['\"`]?\b(?:{_JUDGE_ALT})\b['\"`]?){{2,}}"
)


# recurring_topic rows carry descriptions of the exact shape
#   "Topic '<token>' appeared in <N> recent sessions"
# (brain/workers/pattern_worker.py). The <token> is noise, not a distinguishing
# cross-session topic, when it is:
#   - a Claude-Code transcript / tool-call / schema plumbing token
#     -> _STRUCTURAL_TOPIC_TOKENS (below);
#   - a specific compound-telemetry field or foreign stopword that leaked as a
#     bare topic -> _RESIDUAL_NOISE_TOPIC_TOKENS;
#   - a schema/JudgeResult field name (conf, hits, rule, session, chars, ...)
#     -> reuses _PATTERN_SCHEMA_FIELDS, the same set the single-token rule uses;
#   - a UUID/hex identifier fragment (bd0f, efe02, a9af2ba6-2ce4)
#     -> _topic_is_identifier.
# These patterns can all reach 1.0 confidence. Preserve ambiguous words
# and valid topic names. The hook handles new rows and this filter handles
# records already in the database.
#
# SYNC: _STRUCTURAL_TOPIC_TOKENS is a verbatim port of the session-stop hook's
# JSON_KEY_DENYLIST in hooks/vault-session-stop.js — one definition of
# "structural noise", two languages. Update BOTH sides together.
_STRUCTURAL_TOPIC_TOKENS = frozenset({
    "tool_use", "tool_result", "session_id", "sessionid", "assistant", "user",
    "message", "content", "payload", "type", "text", "blocks", "block", "name",
    "input", "output", "stdout", "stderr", "args", "arguments", "params", "param",
    "response", "request", "result", "status", "code", "error", "message_id",
    "turn", "event", "events", "timestamp", "ts", "created_at", "updated_at",
    "pid", "ppid", "etime", "cwd", "env", "exec", "run", "running", "exit", "exited",
    "conf", "hits", "rule", "rules", "src", "dst", "log", "logs", "desc", "description",
    "apps", "desktop", "command", "commands", "title", "tags", "tag", "meta", "metadata",
    "data", "field", "fields", "key", "keys", "value", "values", "prop", "props",
    "files", "file", "path", "paths", "dir", "dirs", "folder", "folders",
    "users", "projects", "owner",
})
# Specific compound-telemetry field names and foreign stopwords that leaked as
# bare recurring-topic tokens and are not covered above. Explicit, bounded
# (approved) list — deliberately NOT a heuristic, so legitimate snake_case
# topics (assistant_style, vault_health, project_alpha, billing_worker) are
# never caught. 'worker', 'bash', 'git', 'app', 'service' are intentionally
# excluded as borderline-legit.
_RESIDUAL_NOISE_TOPIC_TOKENS = frozenset({
    "args_size", "duration_s", "file_path", "rule_id", "rule_injected", "head_500",
    "con", "para", "que",
})
_RECURRING_TOPIC_RE = re.compile(
    r"^topic ['\"`](.+?)['\"`] appeared in \d+ (?:recent )?sessions?$"
)
# A token that is a UUID/hex fragment: >=4 hex chars, optionally hyphen-joined,
# and containing at least one digit. Matches 'bd0f', 'efe02', 'a9af2ba6-2ce4';
# the digit requirement spares all-letter hex words ('face', 'cafe', 'dead')
# that are plausibly real. Mirrors the session-stop hook's identifier filter.
_HEX_IDENTIFIER_RE = re.compile(r"^(?=[0-9a-f-]*[0-9])[0-9a-f]{4,}(?:-[0-9a-f]+)*$")


def _topic_is_identifier(token: str) -> bool:
    return bool(_HEX_IDENTIFIER_RE.match(token))


def _is_degenerate_pattern(description: Optional[str]) -> bool:
    """True if a pattern is schema-field noise rather than a real pattern.

    Rejects two shapes, precisely:
      1. a bare single-token description that is a known schema/field name or too
         short to mean anything; and
      2. any description containing a comma-separated run of >=3 distinctive
         schema field names (the session judge "judging" its own fields).
    Legitimate phrases (every extractor emits sentences like "Topic 'x' appeared
    in N sessions") and distinctive single words (a real skill name) are kept.
    """
    core = (description or "").strip().strip("`'\"").strip()
    if not core:
        return True

    if " " not in core:
        token = core.lower()
        return len(token) < 4 or token in _PATTERN_SCHEMA_FIELDS

    m = _RECURRING_TOPIC_RE.match(core.lower())
    if m:
        topic = m.group(1)
        if (topic in _STRUCTURAL_TOPIC_TOKENS
                or topic in _RESIDUAL_NOISE_TOPIC_TOKENS
                or topic in _PATTERN_SCHEMA_FIELDS
                or _topic_is_identifier(topic)):
            return True

    return bool(_SCHEMA_RUN_RE.search(core.lower()))


def _cap_patterns(rows: List[dict], cap: int = _PATTERNS_CHAR_CAP,
                  max_rows: int = 200) -> List[dict]:
    """Trim the (confidence-DESC) row list so its serialized form stays under cap.

    Keeps the highest-confidence rows that fit; mirrors the session_start guard's
    intent (bound the response so the MCP tool-result cap can't be exceeded).
    Measures the actual serialized list (not a per-row estimate) so nested
    indentation is accounted for. Always keeps at least one row. `max_rows` bounds
    the work when every row is tiny (the cap usually trips well before it).
    """
    out: List[dict] = []
    for r in rows[:max_rows]:
        out.append(r)
        if len(json.dumps(out, ensure_ascii=False, indent=2)) > cap:
            if len(out) > 1:
                out.pop()
            break
    return out


@router.get("/")
async def get_patterns(
    type: Optional[str] = None,
    min_confidence: float = 0.3,
) -> List[dict]:
    """Get discovered patterns, optionally filtered by type. Pure read.

    Excludes quarantined rows (the write path parks degenerate-looking patterns
    there instead of dropping them) and applies the schema-field filter as a
    belt-and-suspenders for any legacy pollution predating the quarantine flag.
    The response is size-capped so it can never blow the MCP tool-result limit.
    """
    if type:
        rows = read_query(
            """SELECT * FROM patterns
               WHERE type = ? AND confidence >= ?
                 AND COALESCE(status, 'active') != 'quarantined'
               ORDER BY confidence DESC""",
            (type, min_confidence),
        )
    else:
        rows = read_query(
            """SELECT * FROM patterns
               WHERE confidence >= ?
                 AND COALESCE(status, 'active') != 'quarantined'
               ORDER BY confidence DESC""",
            (min_confidence,),
        )
    clean = [dict(r) for r in rows if not _is_degenerate_pattern(r["description"])]
    return _cap_patterns(clean)


@router.get("/quarantined")
async def get_quarantined_patterns(limit: int = 100) -> List[dict]:
    """Reviewable list of quarantined patterns.

    The write path parks anything that looks like schema-field noise here rather
    than discarding it, so false positives — e.g. a legitimate lesson that
    happens to discuss the fields conf/hits/rule/session — remain recoverable
    for a human/curator to rescue. These are excluded from get_patterns.
    """
    rows = read_query(
        """SELECT * FROM patterns WHERE status = 'quarantined'
           ORDER BY last_seen DESC LIMIT ?""",
        (limit,),
    )
    return [dict(r) for r in rows]


@router.post("/{type}/{description}/surface")
async def mark_surfaced(type: str, description: str) -> Dict[str, int]:
    """Increment times_surfaced for one pattern. Explicit-action endpoint.

    Split out of GET so reads don't mutate state. Caller is responsible for
    deciding when a surface event actually occurred (e.g., UI render that
    showed the pattern to the user, not every API poll).
    """
    write_query(
        """UPDATE patterns SET times_surfaced = times_surfaced + 1
           WHERE type = ? AND description = ?""",
        (type, unquote(description)),
    )
    rows = read_query(
        "SELECT times_surfaced FROM patterns WHERE type = ? AND description = ?",
        (type, unquote(description)),
    )
    return {"times_surfaced": rows[0]["times_surfaced"] if rows else 0}


class RecordPatternRequest(BaseModel):
    """JSON body. description must not travel in the query string."""

    type: str
    description: str
    evidence: List[Dict] = Field(default_factory=list)
    confidence: float = 0.5
    origin: str = "unknown"


def persist_pattern(
    type: str,
    description: str,
    evidence: Optional[List[Dict]] = None,
    confidence: float = 0.5,
    origin: str = "unknown",
    conn=None,
) -> Dict[str, str]:
    """Upsert one pattern. Pass conn to join the caller's transaction."""
    if evidence is None:
        evidence = []

    def read(sql: str, params: tuple = ()):
        if conn is None:
            return read_query(sql, params)
        return [dict(row) for row in conn.execute(sql, params).fetchall()]

    def write(sql: str, params: tuple = ()):
        if conn is None:
            return write_query(sql, params)
        cursor = conn.execute(sql, params)
        return cursor.lastrowid

    now = datetime.now(timezone.utc).isoformat()

    # Schema-field noise is quarantined, NOT dropped: the session judge emitted
    # runs of field names (conf, hits, rule, session) as 'strategy'/'lesson_rule'
    # patterns that accumulated confidence to 1.00 and bloated get_patterns. The
    # filter is deliberately aggressive, so a false positive — a legitimate lesson
    # that discusses those fields — must stay recoverable rather than be discarded.
    # Quarantined rows are excluded from get_patterns and listed by
    # /patterns/quarantined; we do NOT bump confidence on repeat.
    if _is_degenerate_pattern(description):
        existing = read(
            "SELECT type FROM patterns WHERE type = ? AND description = ?",
            (type, description),
        )
        if existing:
            write(
                """UPDATE patterns SET status = 'quarantined', last_seen = ?
                   WHERE type = ? AND description = ?""",
                (now, type, description),
            )
        else:
            write(
                """INSERT INTO patterns
                     (type, description, evidence, confidence,
                      created_at, last_seen, origin, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'quarantined')""",
                (type, description, json.dumps(evidence), confidence,
                 now, now, origin),
            )
        return {"type": type, "description": description, "origin": origin,
                "quarantined": True}

    existing = read(
        "SELECT * FROM patterns WHERE type = ? AND description = ?",
        (type, description),
    )
    if existing:
        old_evidence = json.loads(existing[0]["evidence"] or "[]")
        old_evidence.extend(evidence)
        new_confidence = min(1.0, existing[0]["confidence"] + 0.1)
        write(
            """UPDATE patterns SET evidence = ?, confidence = ?, last_seen = ?
               WHERE type = ? AND description = ?""",
            (json.dumps(old_evidence[-30:]), new_confidence, now, type, description),
        )
    else:
        write(
            """INSERT INTO patterns
                 (type, description, evidence, confidence,
                  created_at, last_seen, origin, status)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'active')""",
            (type, description, json.dumps(evidence), confidence,
             now, now, origin),
        )

    return {"type": type, "description": description, "origin": origin}


@router.post("/record")
async def record_pattern_http(req: RecordPatternRequest) -> Dict[str, str]:
    """Record a pattern from a JSON body. Query strings do not carry the text."""
    return await record_pattern(
        type=req.type,
        description=req.description,
        evidence=list(req.evidence),
        confidence=req.confidence,
        origin=req.origin,
    )


async def record_pattern(
    type: str,
    description: str,
    evidence: List[Dict] = [],
    confidence: float = 0.5,
    origin: str = "unknown",
) -> Dict[str, str]:
    """Record a new pattern or reinforce existing. Identity is (type, description)."""
    return persist_pattern(type, description, evidence, confidence, origin)
