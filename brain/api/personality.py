# brain/api/personality.py
"""Personality graph -- identity facets with confidence scoring."""
from __future__ import annotations

import hashlib
import asyncio
import json
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional

from fastapi import APIRouter, HTTPException

from brain.database import read_query, write_query
from brain.models import PersonalityFacet, PersonalityUpdate

router = APIRouter(prefix="/personality", tags=["personality"])

VALID_DOMAINS = [
    "identity",
    "preferences",
    "business",
    "assets",
    "relationship",
    "priorities",
    "connections",
]

# ---------------------------------------------------------------------------
# Priority hygiene (read-time filtering)
#
# personality_worker auto-generates "priorities" facets from scraped session
# topics as active_topic_<token> / "Working on <token>". Many tokens are shell,
# path, or stopword noise (que, los, sed, usr, node, mcp__…, head_500, …) that
# bloat every working-memory injection with zero signal. We drop the junk at
# READ time only -- DB rows are never mutated, and the raw GET /personality/
# endpoint still returns everything unfiltered for admin/debugging.
# ---------------------------------------------------------------------------

_PRIORITY_KEY_PREFIX = "active_topic_"

# Function words (ES/EN), shell/path/tooling tokens, session-judge field names,
# and generic dev nouns/verbs. These recur across nearly every session's scraped
# topics (so confidence/evidence cannot separate them from real focuses) yet
# none identifies a specific priority.
_PRIORITY_STOPWORDS = frozenset({
    # Spanish/English function words
    "que", "los", "las", "con", "del", "por", "para", "una", "uno", "sus",
    "les", "est", "the", "and", "for", "you", "are", "was", "this", "that",
    "with", "from",
    # shell / path / tooling
    "sed", "usr", "bin", "lib", "tmp", "var", "etc", "com", "node", "bash",
    "zsh", "mjs", "cjs", "json", "yaml", "args", "argv", "tabid", "head",
    "tail", "grep", "curl", "echo", "cat", "cwd", "env", "pid", "git",
    "scripts", "script", "users", "user", "owner", "claude",
    "codex", "webfetch", "imagegen", "prisma", "supabase", "service",
    "null", "true", "false", "http", "https", "www",
    # session-judge / JudgeResult field names scraped as topics
    "reason", "chars", "truncated", "duration_s", "args_size", "args_summary",
    "head_500", "rule_injected", "deep_lint", "vault_health", "by_type",
    "artifact_count", "distinct_files", "files_touched", "notes_loaded",
    "couldn", "didn", "wasn", "doesn", "ponytail",
    # generic nouns/verbs -- too vague to be a real focus
    "page", "session", "task", "plan", "step", "done", "work", "code",
    "file", "files", "skills", "skill", "projects", "project", "note",
    "notes", "data", "main", "temp", "stuff", "thing", "things", "test",
    "tests", "build", "run", "output", "input", "item", "items", "list",
    "import", "implement", "recovery", "verification", "audit", "design",
    "questions", "app", "web", "service",
})

# Tool-name fragments, numeric/size suffixes, and split-identifier debris.
_PRIORITY_JUNK_RE = re.compile(
    r"(mcp__|ssion_|_size$|_summary$|_count$|_s$|_\d+$|^\d+$|^args_|__)"
)


def _priority_topic(key: str) -> str:
    """Strip the active_topic_ prefix to recover the scraped token."""
    if key.startswith(_PRIORITY_KEY_PREFIX):
        return key[len(_PRIORITY_KEY_PREFIX):]
    return key


def _is_junk_priority(facet: dict) -> bool:
    """True if a priorities facet is scrape noise rather than a real focus.

    Genuine priorities are project slugs (project-alpha, web-portal), branded words
    (acme, billing), or multi-word phrases (acme.example.com CRM) -- so we
    deliberately do NOT reject on spaces or dots, only on true path/shell chars.
    """
    topic = _priority_topic(str(facet.get("key", ""))).strip().lower()
    if len(topic) < 4:
        return True
    if topic in _PRIORITY_STOPWORDS:
        return True
    if not any(c.isalpha() for c in topic):
        return True
    if _PRIORITY_JUNK_RE.search(topic):
        return True
    # True path/shell separators (but keep spaces/dots -- real phrases use them).
    if any(sep in topic for sep in ("/", "\\", "=")):
        return True
    # Split path fragments whose every segment is itself junk (users-dev,
    # claude-501): drop only when nothing meaningful survives the split.
    segments = [s for s in re.split(r"[-_]", topic) if s]
    if len(segments) > 1 and all(
        s in _PRIORITY_STOPWORDS or s.isdigit() or len(s) < 3 for s in segments
    ):
        return True
    return False


def _facet_id(domain: str, key: str) -> str:
    """Stable, collision-resistant primary key for a facet.

    The old scheme -- f"{domain}_{key}".lower().replace(" ", "_") -- mapped
    distinct keys that differ only in spacing/case (e.g. "nightly curation"
    vs "nightly_curation") onto the SAME id, so inserting the second raised
    `UNIQUE constraint failed: personality.id` (benign but noisy in the
    personality_worker log). Appending a short hash of the exact (domain, key)
    makes distinct facets' ids distinct. Facets are looked up by (domain, key)
    everywhere, so pre-existing rows keep their old ids and stay valid.
    """
    base = f"{domain}_{key}".lower().replace(" ", "_")
    suffix = hashlib.sha1(f"{domain}|{key}".encode("utf-8")).hexdigest()[:8]
    return f"{base}_{suffix}"


def _clean_priorities(facets: List[dict], limit: int = 10) -> List[dict]:
    """Filter junk, rank by confidence*recency, cap to `limit`.

    Returns [] when nothing meaningful survives -- honest emptiness over filler.
    The transient `_last` recency key (if present) is stripped from the output.
    """
    kept = [f for f in facets if not _is_junk_priority(f)]
    kept.sort(
        key=lambda f: (f.get("confidence", 0), f.get("_last") or ""),
        reverse=True,
    )
    trimmed = kept[:limit]
    for f in trimmed:
        f.pop("_last", None)
    return trimmed


@router.get("/", response_model=List[PersonalityFacet])
async def get_personality(domain: Optional[str] = None):
    """Read all personality facets or filter by domain."""
    from brain.auth_company import enforce_company_admin_here

    enforce_company_admin_here()
    if domain:
        if domain not in VALID_DOMAINS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid domain '{domain}'. Must be one of: {VALID_DOMAINS}",
            )
        rows = read_query(
            "SELECT * FROM personality WHERE domain = ? ORDER BY confidence DESC",
            (domain,),
        )
    else:
        rows = read_query(
            "SELECT * FROM personality ORDER BY domain, confidence DESC"
        )
    return [PersonalityFacet(**r) for r in rows]


async def personality_summary() -> Dict[str, list]:
    """Compact summary for working memory injection.

    Returns top-confidence facets grouped by domain, filtering out anything
    below 0.3 confidence. The auto-generated "priorities" domain is further
    scrubbed of scrape noise and capped at the 10 strongest, most-recent
    facets (see _clean_priorities).
    """
    rows = await asyncio.to_thread(
        read_query,
        """SELECT domain, key, value, confidence, last_reinforced FROM personality
           WHERE confidence > 0.3
           ORDER BY domain, confidence DESC"""
    )
    summary: Dict[str, list] = {}
    for r in rows:
        domain = r["domain"]
        facet = {
            "key": r["key"],
            "value": r["value"],
            "confidence": r["confidence"],
        }
        if domain == "priorities":
            # Carry recency for ranking; stripped again in _clean_priorities.
            facet["_last"] = r["last_reinforced"]
        summary.setdefault(domain, []).append(facet)

    if "priorities" in summary:
        summary["priorities"] = _clean_priorities(summary["priorities"])
    return summary


@router.get("/summary")
async def personality_summary_http() -> Dict[str, list]:
    """HTTP read of the personality summary. Admin only in company mode."""
    from brain.auth_company import enforce_company_admin_here

    enforce_company_admin_here()
    return await personality_summary()


@router.post("/update")
async def update_personality(update: PersonalityUpdate):
    """Create or reinforce a personality facet.

    If the facet already exists, bumps confidence by 0.05 (capped at 1.0),
    increments evidence_count, and appends the session_id.
    """
    from brain.auth_company import enforce_company_admin_here

    enforce_company_admin_here()
    if update.domain not in VALID_DOMAINS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid domain '{update.domain}'. Must be one of: {VALID_DOMAINS}",
        )

    now = datetime.now(timezone.utc).isoformat()
    facet_id = _facet_id(update.domain, update.key)

    existing = read_query(
        "SELECT * FROM personality WHERE domain = ? AND key = ?",
        (update.domain, update.key),
    )

    if existing:
        # Reinforce existing facet
        source_sessions = json.loads(existing[0].get("source_sessions") or "[]")
        if update.session_id:
            source_sessions.append(update.session_id)
        write_query(
            """UPDATE personality SET
                 value = ?, confidence = MIN(1.0, confidence + 0.05),
                 evidence_count = evidence_count + 1, last_reinforced = ?,
                 source_sessions = ?
               WHERE domain = ? AND key = ?""",
            (
                update.value,
                now,
                json.dumps(source_sessions[-50:]),
                update.domain,
                update.key,
            ),
        )
    else:
        # Create new facet
        sessions = json.dumps([update.session_id] if update.session_id else [])
        write_query(
            """INSERT INTO personality (id, domain, key, value, confidence,
                 evidence_count, first_seen, last_reinforced, source_sessions)
               VALUES (?, ?, ?, ?, 0.5, 1, ?, ?, ?)""",
            (facet_id, update.domain, update.key, update.value, now, now, sessions),
        )

    return {"status": "updated", "facet_id": facet_id}


@router.post("/decay")
async def decay_stale_facets():
    """Reduce confidence on facets not reinforced in 30+ days.

    Applies a 10% decay (multiplies by 0.9), floored at 0.1.
    """
    from brain.auth_company import enforce_company_admin_here

    enforce_company_admin_here()
    rows = read_query(
        """SELECT id, confidence, last_reinforced FROM personality
           WHERE julianday('now') - julianday(last_reinforced) > 30
             AND confidence > 0.2"""
    )
    count = 0
    for r in rows:
        new_conf = max(0.1, r["confidence"] * 0.9)
        write_query(
            "UPDATE personality SET confidence = ? WHERE id = ?",
            (new_conf, r["id"]),
        )
        count += 1
    return {"decayed": count}
