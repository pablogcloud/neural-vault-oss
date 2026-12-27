"""Reviewed procedural memory. Matching and smoke tests never run stored commands."""

from datetime import datetime, timezone
import fnmatch
from functools import lru_cache
import json
import re
from time import perf_counter
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    field_validator,
)
from pydantic_core import SchemaError

from brain import database
from brain.api.freshness import evaluate_freshness
from brain.api.ledger import log_recall_event
from brain.api.outcomes import compute_plasticity_score
from brain.auth_company import company_vault_enabled, require_admin

router = APIRouter(prefix="/playbooks", tags=["playbooks"])
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]
Status = Literal["draft", "approved", "deprecated"]


@lru_cache(maxsize=64)
def _pattern(pattern: str):
    # Pydantic uses Rust regex for string patterns. Never run user regex with re.search.
    try:
        re.compile(pattern)
        return TypeAdapter(Annotated[str, StringConstraints(pattern=pattern)])
    except (SchemaError, re.error, OverflowError, RecursionError) as exc:
        raise ValueError("Invalid or unsupported trigger_regex") from exc


_RESERVED_SLUGS = frozenset({"tree", "match"})


class Playbook(BaseModel):
    model_config = ConfigDict(extra="forbid")
    slug: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")
    title: Text
    domain: Text = "general"
    trigger_keywords: list[Text] = Field(default_factory=list, max_length=64)
    trigger_globs: list[Text] = Field(default_factory=list, max_length=64)
    trigger_regex: str | None = Field(None, max_length=512)
    steps: list[Text] = Field(min_length=1, max_length=32)
    checks: list[Text] = Field(default_factory=list, max_length=32)
    reasoning: str = Field("", max_length=8192)
    watched_paths: list[Text] = Field(default_factory=list, max_length=128)
    status: Literal["draft", "deprecated"] = "draft"
    author: Text = "unknown"
    stale_after_days: int = Field(90, ge=1)

    @field_validator("slug")
    @classmethod
    def check_slug_not_reserved(cls, value: str) -> str:
        if value in _RESERVED_SLUGS:
            raise ValueError(f"Slug '{value}' is reserved")
        return value

    @field_validator("trigger_regex")
    @classmethod
    def check_regex(cls, value):
        if value and value.strip():
            _pattern(value)
            return value
        return None


class Approval(BaseModel):
    approved_by: Text


class SmokeTest(BaseModel):
    changed_paths: list[str] = Field(default_factory=list, max_length=512)


class MatchRequest(BaseModel):
    query: str = Field(max_length=8192)
    files: list[str] = Field(default_factory=list, max_length=128)
    error_text: str | None = Field(None, max_length=8192)
    session_id: str | None = None
    caller_source: str = "unknown"
    include_drafts: bool = False
    limit: int = Field(3, ge=1, le=20)


def _now():
    return datetime.now(timezone.utc)


def _decode(row):
    for key in ("trigger_keywords", "trigger_globs", "steps", "checks", "watched_paths"):
        column = key + "_json" if key in ("steps", "checks") else key
        try:
            values = json.loads(row.pop(column))
        except (ValueError, TypeError):
            values = []
        row[key] = (
            values if isinstance(values, list) and all(isinstance(v, str) for v in values) else []
        )

    row["freshness_band"] = evaluate_freshness(row, _now())["freshness_band"]
    row["refresh_required"] = row["freshness_band"] == "stale"
    return row


def _stats(slug=None):
    rows = database.read_query(
        "SELECT item_id, agent_id, helped, created_at FROM note_outcomes WHERE item_type='playbook'"
        + (" AND item_id=?" if slug else ""),
        (slug,) if slug else (),
    )
    grouped = {}
    for row in rows:
        grouped.setdefault(row["item_id"], []).append(row)
    return grouped


def _with_stats(book, stats):
    outcomes = compute_plasticity_score(stats.get(book["slug"], []))
    outcomes["distinct_agent_confirmations"] = outcomes["distinct_helped_agents"]
    book["outcome_stats"] = outcomes
    return book


@router.post("/")
def save_playbook(body: Playbook):
    # Approval belongs to a particular revision, never carry it over on upsert.
    fields = body.model_dump()
    for name in ("trigger_keywords", "trigger_globs", "watched_paths", "steps", "checks"):
        column = name + "_json" if name in ("steps", "checks") else name
        fields[column] = json.dumps(fields.pop(name))
    fields.update(
        approved_by=None, approved_at=None, last_confirmed_at=None, updated_at=_now().isoformat()
    )
    # Column names come only from the fixed model above.
    updates = ", ".join(f"{k}=excluded.{k}" for k in fields if k != "slug")
    fields["created_at"] = fields["updated_at"]
    with database.transaction() as db:
        row = db.execute(
            f"""INSERT INTO playbooks ({", ".join(fields)})
                VALUES ({", ".join("?" for _ in fields)})
                ON CONFLICT(slug) DO UPDATE SET {updates} RETURNING *""",
            tuple(fields.values()),
        ).fetchone()
    return _decode(dict(row))


@router.get("/")
def list_playbooks(status: Status | None = None, domain: str | None = None):
    rows = database.read_query(
        """SELECT * FROM playbooks WHERE (? IS NULL OR status=?) AND (? IS NULL OR domain=?)
           ORDER BY domain, slug""",
        (status, status, domain, domain),
    )
    return [_decode(row) for row in rows]


@router.get("/tree")
def playbook_tree():
    stats = _stats()
    domains, strongest, refresh, suppress = {}, [], [], []
    for book in list_playbooks():
        _with_stats(book, stats)
        domains.setdefault(book["domain"], []).append(book)
        if book["status"] == "deprecated":
            continue
        if book["refresh_required"]:
            refresh.append(book)
        outcomes = book["outcome_stats"]
        if outcomes["suppress_candidate"]:
            suppress.append(book)
        elif (
            book["status"] == "approved" and not book["refresh_required"] and outcomes["score"] > 0
        ):
            strongest.append(book)
    strongest.sort(key=lambda b: b["outcome_stats"]["score"], reverse=True)
    return {
        "domains": domains,
        "strongest": strongest[:10],
        "refresh_candidates": refresh,
        "suppress_candidates": suppress,
    }


@router.get("/{slug}")
def get_playbook(slug: str):
    rows = database.read_query("SELECT * FROM playbooks WHERE slug=?", (slug,))
    if not rows:
        raise HTTPException(404, "Playbook not found")
    return _with_stats(_decode(rows[0]), _stats(slug))


@router.post("/{slug}/approve")
def approve_playbook(slug: str, body: Approval, request: Request):
    if company_vault_enabled():
        require_admin(request)
    now = _now().isoformat()
    with database.transaction(immediate=True) as db:
        existing = db.execute("SELECT * FROM playbooks WHERE slug=?", (slug,)).fetchone()
        if not existing:
            raise HTTPException(404, "Playbook not found")
        decoded = _decode(dict(existing))
        if decoded["status"] != "draft":
            raise HTTPException(409, "Only drafts can be approved")
        has_trigger = any(
            v.strip()
            for v in [
                *decoded["trigger_keywords"],
                *decoded["trigger_globs"],
                decoded["trigger_regex"] or "",
            ]
        )
        has_checks = any(v.strip() for v in decoded["checks"])
        if not has_trigger or not has_checks:
            raise HTTPException(
                422,
                "Playbook must define at least one trigger and one check before approval",
            )
        row = db.execute(
            """UPDATE playbooks SET status='approved', approved_by=?, approved_at=?,
               last_confirmed_at=?, updated_at=? WHERE slug=? AND status='draft' RETURNING *""",
            (body.approved_by, now, now, now, slug),
        ).fetchone()
        if not row:
            raise HTTPException(409, "Only drafts can be approved")
    return _decode(dict(row))


@router.post("/{slug}/confirm")
def confirm_playbook(slug: str):
    now = _now().isoformat()
    with database.transaction() as db:
        row = db.execute(
            "UPDATE playbooks SET last_confirmed_at=?, updated_at=? WHERE slug=? RETURNING *",
            (now, now, slug),
        ).fetchone()
    if not row:
        raise HTTPException(404, "Playbook not found")
    return _decode(dict(row))


def _paths_match(files, patterns):
    return any(
        fnmatch.fnmatchcase(path.replace("\\", "/"), pattern.replace("\\", "/"))
        for path in files
        for pattern in patterns
        if pattern.strip()
    )


@router.post("/{slug}/smoke-test")
def smoke_test(slug: str, body: SmokeTest | None = None):
    book = get_playbook(slug)
    errors, warnings = [], []
    if not any(
        v.strip()
        for v in [*book["trigger_keywords"], *book["trigger_globs"], book["trigger_regex"] or ""]
    ):
        errors.append("At least one trigger is required")
    for key in ("steps", "checks"):
        values = book[key]
        if not 1 <= len(values) <= 32 or any(not v.strip() or len(v) > 512 for v in values):
            errors.append(f"Expected 1-32 non-empty {key} of at most 512 characters each")
    if book["trigger_regex"]:
        try:
            _pattern(book["trigger_regex"])
        except ValueError as exc:
            errors.append(str(exc))
    if book["freshness_band"] != "fresh":
        warnings.append("Playbook is " + book["freshness_band"])
    drift = bool(body and _paths_match(body.changed_paths, book["watched_paths"]))
    if drift:
        warnings.append("Watched paths changed")
    refresh = drift or book["refresh_required"]
    return {
        "ok": not errors and not refresh,
        "errors": errors,
        "warnings": warnings,
        "freshness_band": book["freshness_band"],
        "refresh_required": refresh,
    }


def _score(book, body):
    # A full keyword, a matching path, or a non-empty regex hit is required.
    texts = [v for v in (body.query, body.error_text) if v and v.strip()]
    keywords = {v.strip().casefold() for v in book["trigger_keywords"] if v.strip()}
    score = sum(
        any(re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text.casefold()) for text in texts)
        for word in keywords
    )
    if _paths_match(body.files, book["trigger_globs"]):
        score += 2
    if book["trigger_regex"]:
        try:
            pattern = _pattern(book["trigger_regex"])
        except ValueError:
            return 0
        for text in ["", *texts]:
            try:
                pattern.validate_python(text)
            except ValidationError:
                continue
            if text:
                score += 2
            break  # A regex that matches the empty string isn't a useful trigger.
    return score


def match_playbooks_internal(body: MatchRequest, *, record_ledger: bool = True):
    start = perf_counter()
    matches = []
    for book in list_playbooks(None if body.include_drafts else "approved"):
        if book["status"] == "deprecated":
            continue
        score = _score(book, body)
        if score >= 1:
            matches.append({**book, "score": score})
    matches.sort(
        key=lambda b: (-b["score"], b["status"] != "approved", b["refresh_required"], b["slug"])
    )
    matches = matches[: body.limit]
    reason = None if matches else "No eligible playbook met the trigger threshold"
    event_id = None
    if record_ledger:
        event_id = log_recall_event(
            body.query,
            session_id=body.session_id,
            caller_source=body.caller_source,
            trigger_kind="playbook_match",
            matched_ids=[b["slug"] for b in matches],
            no_match_reason=reason,
            latency_ms=(perf_counter() - start) * 1000,
        )
    return {
        "matches": matches,
        "no_match": not matches,
        "no_match_reason": reason,
        "recall_event_id": event_id,
    }


@router.post("/match")
def match_playbooks(body: MatchRequest):
    return match_playbooks_internal(body, record_ledger=True)
