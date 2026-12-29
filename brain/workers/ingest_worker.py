# brain/workers/ingest_worker.py
"""Async worker: process ingest queue items."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from brain import database as DB
from brain.auth_company import company_vault_enabled
from brain.config import INGEST_POLL_INTERVAL
from brain.database import (
    DatabaseSwappedError,
    write_query,
)
from brain.rights import (
    IMPORT_PROVENANCE,
    STAFF_SESSION_AUTHOR,
    artifact_is_imported,
    decide_note_rights,
    decide_rights,
    staff_slugs,
    stamp_rights,
)
from brain.utils.classification import (
    category_for_primary_tag,
    classify,
    score_salience,
)
from brain.utils.ingest_hygiene import (
    consolidate_into_canonical,
    find_write_time_duplicate,
    match_junk_rule,
)
from brain.utils.provenance import canonicalize_provenance, sync_provenance_tags

logger = logging.getLogger("ingest")

# Preserve legacy enrichment; configured Jev jobs may later override only kind.
_DEFAULT_STRENGTH = 4.0
_INGEST_BATCH_SIZE = 5


def _env_enabled(name: str) -> bool:
    return os.environ.get(name, "1") not in ("0", "false", "False", "off", "no")


def _junk_filter_enabled() -> bool:
    return _env_enabled("INGEST_JUNK_FILTER_ENABLED")


def _near_dedup_enabled() -> bool:
    return _env_enabled("INGEST_NEAR_DEDUP_ENABLED")


def _handoff_valid_until(now: datetime | None = None) -> str:
    base = now or datetime.now(timezone.utc)
    return (base + timedelta(days=14)).date().isoformat()


def _structured_str(meta: Dict, key: str) -> Optional[str]:
    value = meta.get(key)
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def _explicit_kind_from_meta(meta: Dict) -> Optional[str]:
    raw = _structured_str(meta, "kind")
    if not raw:
        return None
    kind = raw.strip().lower()
    if kind == "skills":
        kind = "skill"
    if not kind or kind == "unsorted":
        return None
    try:
        from brain.utils.classification import load_taxonomy

        allowed = set(
            (load_taxonomy().axes.get("kind", {}).get("values") or {}).keys()
        )
    except Exception:  # noqa: BLE001 - fail closed when taxonomy unavailable (M8)
        return None
    if not allowed:
        return None
    return kind if kind in allowed else None


def _scope_slug(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    text = value.strip()
    if not text or len(text) > 80:
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        return None
    slug = re.sub(r"[^a-z0-9_-]+", "-", text.lower()).strip("-_")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug[:80] or None


def _structured_fields(meta: Dict) -> Dict:
    applies = meta.get("applies_to_ids")
    applies_to_ids: List[str] = []
    if isinstance(applies, list):
        applies_to_ids = [
            item.strip()
            for item in applies
            if isinstance(item, str) and item.strip()
        ]
    return {
        "title": _structured_str(meta, "title"),
        "kind": _explicit_kind_from_meta(meta),
        "scope": _scope_slug(_structured_str(meta, "scope")),
        "valid_until": _structured_str(meta, "valid_until"),
        "resolves_note_id": _structured_str(meta, "resolves_note_id"),
        "supersedes_note_id": _structured_str(meta, "supersedes_note_id"),
        "contradicts_note_id": _structured_str(meta, "contradicts_note_id"),
        "applies_to_ids": applies_to_ids,
    }


def _with_structured_tags(
    tags: List[str], *, scope: Optional[str], valid_until: Optional[str]
) -> List[str]:
    out = list(tags)
    if valid_until:
        out = [t for t in out if not t.startswith("valid_until:")]
        tag = f"valid_until:{valid_until}"
        if tag not in out:
            out.append(tag)
    if scope:
        tag = f"scope:{scope}"
        if tag not in out:
            out.append(tag)
    return out


def _writer_identity(writer_ctx: Optional[Dict]):
    """Reconstruct company-vault Identity from server-stamped queue metadata (H3).

    Fails closed (``Identity.deny()``) whenever company mode is active and a
    trusted ``_company_writer`` payload is missing, denied, or malformed.
    """
    from brain.access import Identity

    if not company_vault_enabled():
        return None
    if not isinstance(writer_ctx, dict) or writer_ctx.get("denied"):
        return Identity.deny()
    if writer_ctx.get("admin") is True or writer_ctx.get("service") is True:
        return Identity.admin_reader()

    def _str_tuple(key: str) -> tuple:
        raw = writer_ctx.get(key) or []
        if not isinstance(raw, (list, tuple)):
            return ()
        return tuple(v for v in raw if isinstance(v, str) and v)

    sub = str(writer_ctx.get("sub") or "")
    uid = str(writer_ctx.get("uid") or "")
    email = str(writer_ctx.get("email") or "")
    if not (sub or uid or email):
        return Identity.deny()
    return Identity(
        sub=sub,
        uid=uid,
        email=email,
        owner=bool(writer_ctx.get("owner", False)),
        confidential=bool(writer_ctx.get("confidential", False)),
        internal=bool(writer_ctx.get("internal", False)),
        projects=_str_tuple("projects"),
        divisions=_str_tuple("divisions"),
        review_projects=_str_tuple("review_projects"),
        review_divisions=_str_tuple("review_divisions"),
        admin=False,
        denied=False,
    )


def _create_structured_links_in_tx(
    conn,
    note_id: Optional[str],
    fields: Optional[Dict],
    *,
    now: str,
    writer_ctx: Optional[Dict] = None,
) -> None:
    """Create requested typed links inside the note's write transaction (H3, M3).

    Validates both endpoints against company access policy when company mode is
    enabled. Never swallows ``DatabaseSwappedError``.
    """
    if not note_id or not fields:
        return
    has_any = any(
        fields.get(k)
        for k in (
            "resolves_note_id",
            "supersedes_note_id",
            "contradicts_note_id",
            "applies_to_ids",
            "scope",
        )
    )
    if not has_any:
        return

    from brain.access import note_visible
    from brain.note_visibility import EXPIRED_SENTINEL, resolved_valid_until

    company = company_vault_enabled()
    reader = _writer_identity(writer_ctx) if company else None
    if company and (reader is None or reader.denied):
        return
    today = datetime.now(timezone.utc).date().isoformat()

    def _row_visible(row_obj) -> bool:
        if row_obj is None:
            return False
        row = dict(row_obj)
        if row.get("retracted_at") is not None:
            return False
        until = resolved_valid_until(row.get("valid_until"), row.get("tags"))
        if until == EXPIRED_SENTINEL or (until and until < today):
            return False
        if company and reader is not None:
            if not note_visible(reader, row):
                return False
        return True

    if company and reader is not None and not reader.admin:
        # Both endpoints must be authorized for the writing identity.
        src_row = conn.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
        if src_row is None or dict(src_row).get("retracted_at") is not None:
            return

    def _target_ok(target_id: str) -> bool:
        if not target_id or target_id == note_id:
            return False
        row_obj = conn.execute("SELECT * FROM notes WHERE id = ?", (target_id,)).fetchone()
        return _row_visible(row_obj)

    def _insert(
        source_id: str, target_id: str, relation: str, other_id: str | None = None
    ) -> None:
        if not _target_ok(other_id or target_id):
            return
        try:
            conn.execute(
                """INSERT OR IGNORE INTO links
                     (source_id, target_id, relation, base_strength,
                      effective_strength, reinforcement, decay_factor,
                      traversal_count, provenance, created_at)
                   VALUES (?, ?, ?, 1.0, 1.0, 0.0, 1.0, 0, 'manual', ?)""",
                (source_id, target_id, relation, now),
            )
        except DatabaseSwappedError:
            raise
        except Exception as exc:  # noqa: BLE001 - constraint failure does not drop note
            logger.warning(
                "structured link %s->%s (%s) skipped: %s",
                source_id, target_id, relation, exc,
            )

    if fields.get("resolves_note_id"):
        _insert(note_id, fields["resolves_note_id"], "solution_to")
    if fields.get("supersedes_note_id"):
        _insert(
            fields["supersedes_note_id"],
            note_id,
            "superseded_by",
            other_id=fields["supersedes_note_id"],
        )
    if fields.get("contradicts_note_id"):
        _insert(note_id, fields["contradicts_note_id"], "contradicts")
    for target_id in fields.get("applies_to_ids") or []:
        _insert(note_id, target_id, "applies_to")
    scope = fields.get("scope")
    if scope:
        scope_variants = list(
            dict.fromkeys(
                [
                    f"hub_{scope}",
                    f"hub_{scope.replace('-', '_')}",
                    f"hub_{scope.replace('_', '-')}",
                    scope,
                    scope.replace("-", "_"),
                ]
            )
        )
        for hub_id in scope_variants:
            if _target_ok(hub_id):
                _insert(note_id, hub_id, "applies_to")
                break


def _apply_explicit_structured_updates_in_tx(
    conn,
    note_id: Optional[str],
    fields: Optional[Dict],
    *,
    source_url: Optional[str],
    now: str,
    writer_ctx: Optional[Dict] = None,
) -> None:
    """Persist explicitly supplied kind/valid_until/scope/source_url on exact-match recapture."""
    if not note_id or not fields:
        return
    explicit_kind = fields.get("kind")
    explicit_valid_until = fields.get("valid_until")
    explicit_scope = fields.get("scope")
    if not any((explicit_kind, explicit_valid_until, explicit_scope, source_url)):
        return
    row_obj = conn.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
    if row_obj is None:
        return
    row = dict(row_obj)
    if row.get("retracted_at") is not None:
        return
    if company_vault_enabled():
        if not isinstance(writer_ctx, dict) or writer_ctx.get("denied"):
            return
        is_true_admin = writer_ctx.get("admin") is True
        writer_slug = writer_ctx.get("slug") or writer_ctx.get("sub") or ""
        owns_note = bool(writer_slug) and (
            row.get("owner") == writer_slug
            or (row.get("owner") is None and row.get("provenance") == writer_slug)
        )
        if not is_true_admin and not owns_note:
            return
    try:
        cur_tags = json.loads(row.get("tags") or "[]")
        if not isinstance(cur_tags, list):
            cur_tags = []
    except Exception:  # noqa: BLE001
        cur_tags = []
    new_tags = [t for t in cur_tags if isinstance(t, str)]
    old_category = row.get("category") or "general"
    new_category = old_category
    changed = False
    if explicit_kind and new_category != explicit_kind:
        new_category = explicit_kind
        new_tags = [t for t in new_tags if not t.startswith("kind:")]
        new_tags.insert(0, f"kind:{explicit_kind}")
        changed = True
    elif explicit_kind and f"kind:{explicit_kind}" not in new_tags:
        new_tags = [t for t in new_tags if not t.startswith("kind:")]
        new_tags.insert(0, f"kind:{explicit_kind}")
        changed = True
    if explicit_scope:
        scope_tag = f"scope:{explicit_scope}"
        if scope_tag not in new_tags:
            new_tags.append(scope_tag)
            changed = True
    new_valid_until = row.get("valid_until")
    if explicit_valid_until and new_valid_until != explicit_valid_until:
        new_valid_until = explicit_valid_until
        new_tags = [t for t in new_tags if not t.startswith("valid_until:")]
        new_tags.append(f"valid_until:{explicit_valid_until}")
        changed = True
    new_source_url = row.get("source_url")
    if source_url and new_source_url != source_url:
        new_source_url = source_url
        changed = True
    if not changed:
        return
    tags_json = json.dumps(new_tags)
    conn.execute(
        """UPDATE notes
              SET category = ?, tags = ?, valid_until = ?, source_url = ?, updated_at = ?
            WHERE id = ?""",
        (new_category, tags_json, new_valid_until, new_source_url, now, note_id),
    )
    if old_category != new_category:
        try:
            from brain.utils.anchor import sync_category_hub

            sync_category_hub(conn, note_id, old_category, new_category, now)
        except Exception:  # noqa: BLE001
            logger.debug("behavior hub sync on recapture failed for %s", note_id, exc_info=True)
    try:
        conn.execute("DELETE FROM chunks WHERE note_id = ?", (note_id,))
        conn.execute(
            "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
            (note_id, row.get("title") or "", row.get("body") or "", tags_json),
        )
    except Exception:  # noqa: BLE001
        logger.debug("chunks update on structured recapture failed for %s", note_id, exc_info=True)


def _async_categorization_enabled() -> bool:
    # H3: share the backend-aware predicate with the categorization
    # worker. Non-Jev backends (openai-compat, CLI agents) must enqueue
    # without a JEV_API_KEY; skipping them here stranded their notes.
    from brain.workers.categorization_worker import categorization_enabled

    return categorization_enabled()


def _claim_next_ingest_job() -> Optional[Dict]:
    """Atomically claim one pending queue row."""
    now = datetime.now(timezone.utc).isoformat()
    with DB.transaction() as conn:
        row = conn.execute(
            """SELECT iq.id, iq.artifact_id, sa.type, sa.content,
                      sa.source_url, sa.metadata
                 FROM ingest_queue iq
                 JOIN session_artifacts sa ON iq.artifact_id = sa.id
                WHERE iq.status = 'pending'
                ORDER BY iq.priority, iq.created_at, iq.id
                LIMIT 1"""
        ).fetchone()
        if row is None:
            return None
        changed = conn.execute(
            """UPDATE ingest_queue
                  SET status = 'processing', processing_started_at = ?
                WHERE id = ? AND status = 'pending'""",
            (now, row["id"]),
        ).rowcount
        return dict(row) if changed == 1 else None


def _complete_claim(conn, job_id: int, artifact_id: int) -> bool:
    """Complete the active attempt and return whether it owns the first write."""
    changed = conn.execute(
        """UPDATE ingest_queue SET status = 'completed', processed_at = ?
           WHERE id = ? AND artifact_id = ? AND status = 'processing'""",
        (datetime.now(timezone.utc).isoformat(), job_id, artifact_id),
    ).rowcount
    if not changed:
        return False
    changed = conn.execute(
        "UPDATE session_artifacts SET ingested = 1 WHERE id = ? AND ingested = 0",
        (artifact_id,),
    ).rowcount
    if not changed and not conn.execute(
        "SELECT 1 FROM session_artifacts WHERE id = ? AND ingested = 1", (artifact_id,)
    ).fetchone():
        raise RuntimeError("Missing ingest artifact")
    return bool(changed)


async def ingest_loop() -> None:
    """Poll ingest queue and process items."""
    from brain.workers._boot import wait_for_health_bind
    await wait_for_health_bind()
    while True:
        try:
            for _ in range(_INGEST_BATCH_SIZE):
                job = _claim_next_ingest_job()
                if job is None:
                    break
                try:
                    if await process_artifact(job):
                        continue  # The lesson and its receipt committed together.
                    with DB.transaction(immediate=True) as conn:
                        _complete_claim(conn, job["id"], job["artifact_id"])
                except DatabaseSwappedError as e:
                    # Transient INFRASTRUCTURE condition, not a bad artifact:
                    # brain.db was replaced mid-job, so the write was rolled
                    # back rather than committed to the renamed file. Marking
                    # this 'failed' would strand the artifact forever — the
                    # worker only ever picks up 'pending' — which loses the
                    # very material this guard exists to protect. Requeue it;
                    # get_connection() has already rebound to the live file.
                    logger.warning(
                        "job %s hit a DB swap; requeueing for retry: %s",
                        job["id"], e,
                    )
                    write_query(
                        "UPDATE ingest_queue SET status = 'pending', "
                        "processed_at = NULL, processing_started_at = NULL "
                        "WHERE id = ?",
                        (job["id"],),
                    )
                except Exception as e:
                    logger.error(f"Ingest failed for job {job['id']}: {e}")
                    write_query(
                        "UPDATE ingest_queue SET status = 'failed', error = ?, "
                        "failed_at = ? WHERE id = ? AND status = 'processing'",
                        (str(e), datetime.now(timezone.utc).isoformat(), job["id"]),
                    )
        except Exception as e:
            logger.error(f"Ingest loop error: {e}")
        await asyncio.sleep(INGEST_POLL_INTERVAL)


async def process_artifact(job: Dict) -> bool:
    """Return True when the note transaction also handled queue completion."""
    artifact_type = job.get("type")
    if not isinstance(artifact_type, str):
        artifact_type = None
    content = job.get("content") or ""
    source_url = job.get("source_url")
    lesson_claim = None
    if (artifact_type == "insight" and content.startswith("VERIFIED_LESSON polarity=")
            and not company_vault_enabled() and job.get("id") is not None
            and job.get("artifact_id") is not None):
        lesson_claim = (job["id"], job["artifact_id"])
    # A tag alone cannot opt a normal insight out of the regular pipeline.
    recorded = bool(lesson_claim and "agent:recorder" in (job.get("metadata") or "") and DB.read_query(
        "SELECT 1 FROM learning_lessons WHERE artifact_id=?", (lesson_claim[1],)
    ))

    if artifact_type == "url" and source_url:
        # Scrape URL content
        try:
            import httpx

            async with httpx.AsyncClient(timeout=30) as client:
                r = await client.get(source_url)
                content = r.text[:50000]  # Cap content size
        except Exception:
            pass  # Use existing content as fallback

    if not recorded and _junk_filter_enabled():
        try:
            junk_rule = match_junk_rule("", content)
        except Exception:  # noqa: BLE001 - hygiene must fail open
            junk_rule = None
        # The tiny-stub rule would drop short explicit insight captures
        # that existing callers/tests rely on; junk patterns always drop.
        if junk_rule and not (
            junk_rule == "empty_or_tiny_stub" and artifact_type == "insight"
        ):
            logger.info(
                "ingest junk filter dropped artifact (rule=%s type=%s)",
                junk_rule,
                artifact_type,
            )
            return False

    # Writing-agent identity: embedded in artifact metadata by the capture
    # endpoints (sessions API derives it from sessions.source; /ingest/queue
    # takes it as a param). Stamped as the notes.provenance column AND a
    # provenance:<author> tag so every agent can see who wrote each note.
    # Canonicalized at write time (2026-07-18): machine/task suffixes collapse
    # to the canonical agent name; tag and column always carry the same value.
    job_meta = json.loads(job.get("metadata") or "{}")
    if not isinstance(job_meta, dict):
        job_meta = {}
    author = (job_meta.get("author") or "").strip() or "unknown"
    author = canonicalize_provenance(author) or "unknown"
    # Exact slug from the server-set marker. No strip and no case folding.
    marked = job_meta.get(STAFF_SESSION_AUTHOR)
    async_categorization = _async_categorization_enabled()
    user_tags = job_meta.get("tags", [])
    if not isinstance(user_tags, list):
        user_tags = []
    user_tags = [tag for tag in user_tags if isinstance(tag, str)]
    structured = _structured_fields(job_meta)
    if not isinstance(artifact_type, str) or not artifact_type.strip():
        imported = True
    else:
        imported = artifact_is_imported(artifact_type, content)
    slugs: set[str] = set()
    if company_vault_enabled() and not imported and isinstance(marked, str):
        # A separate connection: the shared handle's SELECT would open a
        # transaction and the note insert could not BEGIN.
        try:
            lookup = sqlite3.connect(f"file:{DB.DB_PATH}?mode=ro", uri=True)
            try:
                slugs = staff_slugs(lookup)
            finally:
                lookup.close()
        except sqlite3.OperationalError:
            slugs = set()
    staff_own_text = (
        company_vault_enabled()
        and not imported
        and isinstance(marked, str)
        and marked not in IMPORT_PROVENANCE
        and marked in slugs
    )
    # One decision for the whole artifact, before the title line is removed
    # and before sections are split. Every note from this artifact gets it.
    rights_label, _rights_reason = decide_note_rights(
        staff_own_text=staff_own_text,
        source_url=source_url,
        imported=imported,
        body=content,
        artifact_type=artifact_type if isinstance(artifact_type, str) and artifact_type.strip() else None,
    )

    if artifact_type == "insight":
        cls_meta = {
            "source_type": "session_insight",
            "source_url": source_url,
        }
        explicit_kind = structured["kind"]
        # The recorder has already validated this structure. Never send this
        # payload to an optional provider to guess its kind or salience.
        cls = None if recorded else classify(content, metadata=cls_meta)
        if recorded:
            category = "lesson"
            note_tags = sync_provenance_tags(["kind:lesson", *user_tags], author)
            strength = _DEFAULT_STRENGTH
            target_hub_id = None
            enqueue = False
        elif explicit_kind:
            category = explicit_kind
            secondary = [
                t
                for t in (cls.secondary_tags or [])
                if isinstance(t, str) and not t.startswith("kind:")
            ]
            clean_user = [t for t in user_tags if not t.startswith("kind:")]
            note_tags = sync_provenance_tags(
                list(
                    dict.fromkeys(
                        [f"kind:{explicit_kind}", *secondary, *clean_user]
                    )
                ),
                author,
            )
            if cls.confidence >= 0.5 and cls.primary_tag:
                salience = score_salience(content, cls_meta, cls.primary_tag)
                strength = salience.strength
                target_hub_id = cls.hub_id
            else:
                strength = _DEFAULT_STRENGTH
                target_hub_id = None
            enqueue = False
        elif cls.confidence < 0.5 or not cls.primary_tag:
            category = "unsorted"
            note_tags = sync_provenance_tags(
                list(dict.fromkeys(["kind:unsorted", *user_tags])),
                author,
            )
            strength = _DEFAULT_STRENGTH
            target_hub_id = None
            enqueue = async_categorization
            logger.info(
                "insight classified low-conf=%.2f; routing to kind:unsorted",
                cls.confidence,
            )
        else:
            category = category_for_primary_tag(cls.primary_tag)
            note_tags = sync_provenance_tags(
                list(
                    dict.fromkeys(
                        [cls.primary_tag, *cls.secondary_tags, *user_tags]
                    )
                ),
                author,
            )
            salience = score_salience(content, cls_meta, cls.primary_tag)
            strength = salience.strength
            target_hub_id = cls.hub_id
            enqueue = async_categorization
        note_tags = _with_structured_tags(
            note_tags,
            scope=structured["scope"],
            valid_until=structured["valid_until"],
        )
        _create_note(
            title=structured["title"][:200] if structured["title"] else content[:80],
            body=content,
            category=category,
            tags=note_tags,
            source_url=source_url,
            strength=strength,
            target_hub_id=target_hub_id,
            provenance=author,
            enqueue_categorization=enqueue,
            staff_own_text=staff_own_text,
            imported=imported,
            rights_label=rights_label,
            valid_until=structured["valid_until"],
            structured_links=structured,
            writer_ctx=job_meta.get("_company_writer"),
            lesson_claim=lesson_claim,
            recorded=recorded,
        )
        return lesson_claim is not None

    # For larger content: decompose into multiple notes
    # Simple chunking: split by headers or paragraphs
    sections = _split_content(content)
    for section in sections:
        body = section["text"]
        if len(body.strip()) < 50:
            continue
        metadata = {"source_type": artifact_type, "source_url": source_url}
        cls = classify(body, metadata=metadata)
        explicit_kind = structured["kind"]
        if explicit_kind:
            category = explicit_kind
            secondary = [
                t
                for t in (cls.secondary_tags or [])
                if isinstance(t, str) and not t.startswith("kind:")
            ]
            clean_user = [t for t in user_tags if not t.startswith("kind:")]
            note_tags = sync_provenance_tags(
                list(
                    dict.fromkeys(
                        [f"kind:{explicit_kind}", *secondary, artifact_type, *clean_user]
                    )
                ),
                author,
            )
            if cls.confidence >= 0.5 and cls.primary_tag:
                salience = score_salience(body, metadata, cls.primary_tag)
                strength = salience.strength
                target_hub_id = cls.hub_id
            else:
                strength = _DEFAULT_STRENGTH
                target_hub_id = None
            enqueue = False
        elif cls.confidence < 0.5 or not cls.primary_tag:
            category = "unsorted"
            note_tags = sync_provenance_tags(
                list(dict.fromkeys(["kind:unsorted", artifact_type, *user_tags])),
                author,
            )
            strength = _DEFAULT_STRENGTH
            target_hub_id = None
            enqueue = async_categorization
            logger.info(
                "ingest classified low-conf=%.2f; routing to kind:unsorted",
                cls.confidence,
            )
        else:
            category = category_for_primary_tag(cls.primary_tag)
            note_tags = sync_provenance_tags(
                list(
                    dict.fromkeys(
                        [cls.primary_tag, *cls.secondary_tags, artifact_type, *user_tags]
                    )
                ),
                author,
            )
            salience = score_salience(body, metadata, cls.primary_tag)
            strength = salience.strength
            target_hub_id = cls.hub_id
            enqueue = async_categorization
        note_tags = _with_structured_tags(
            note_tags,
            scope=structured["scope"],
            valid_until=structured["valid_until"],
        )
        section_title = section["title"]
        if structured["title"] and len(sections) == 1:
            section_title = structured["title"][:200]
        _create_note(
            title=section_title,
            body=body,
            category=category,
            tags=note_tags,
            source_url=source_url,
            strength=strength,
            target_hub_id=target_hub_id,
            provenance=author,
            enqueue_categorization=enqueue,
            staff_own_text=staff_own_text,
            imported=imported,
            rights_label=rights_label,
            valid_until=structured["valid_until"],
            structured_links=structured,
            writer_ctx=job_meta.get("_company_writer"),
        )
    return False


def _create_note(
    title: str,
    body: str,
    category: str = "general",
    tags: Optional[List[str]] = None,
    source_url: Optional[str] = None,
    strength: Optional[float] = None,
    target_hub_id: Optional[str] = None,
    provenance: Optional[str] = None,
    enqueue_categorization: bool = False,
    staff_own_text: bool = False,
    imported: bool = False,
    rights_label: Optional[str] = None,
    valid_until: Optional[str] = None,
    structured_links: Optional[Dict] = None,
    writer_ctx: Optional[Dict] = None,
    lesson_claim: Optional[tuple[int, int]] = None,
    recorded: bool = False,
) -> Optional[str]:
    """Create a note with embedding, FTS entry, and optional hub link.

    ``enqueue_categorization`` is used by daemon capture. The note, indexes,
    graph anchor, and exact-version categorization job commit together.
    """
    if tags is None:
        tags = []

    from brain.utils.embeddings import build_embed_text, embed

    now = datetime.now(timezone.utc).isoformat()
    base_id = _slugify(title)
    note_id = base_id

    # Similar wording is not proof that two rules share the same evidence.
    # Bind recorder lessons to their exact note in the claim transaction.
    def bind_recorded_note(conn, target):
        if recorded:
            conn.execute("UPDATE learning_lessons SET note_id=? WHERE artifact_id=?",
                         (target, lesson_claim[1]))

    # If no explicit strength was passed, use the schema default. Sessions
    # that go through `process_artifact` always pass one (Sonnet or
    # fallback). Direct callers (the `insight` path) get the default.
    if strength is None:
        strength = _DEFAULT_STRENGTH

    duplicate_id = None
    existing = DB.read_query(
        "SELECT id, body FROM notes WHERE id = ?", (base_id,)
    )
    if existing:
        if existing[0]["body"] == body:
            duplicate_id = base_id
        else:
            from brain.workers.categorization_worker import note_content_hash

            candidate_id = f"{base_id}_{note_content_hash(title, body)[:10]}"
            if DB.read_query("SELECT 1 FROM notes WHERE id = ?", (candidate_id,)):
                duplicate_id = candidate_id

    if duplicate_id is not None:
        with DB.transaction(immediate=True) as conn:
            duplicate = conn.execute(
                "SELECT title, body FROM notes WHERE id = ?", (duplicate_id,)
            ).fetchone()
            if duplicate is not None and (
                duplicate_id != base_id or duplicate["body"] == body
            ):
                if lesson_claim and not _complete_claim(conn, *lesson_claim):
                    return None
                bind_recorded_note(conn, duplicate_id)
                _apply_explicit_structured_updates_in_tx(
                    conn, duplicate_id, structured_links,
                    source_url=source_url, now=now, writer_ctx=writer_ctx,
                )
                _create_structured_links_in_tx(
                    conn, duplicate_id, structured_links, now=now, writer_ctx=writer_ctx
                )
                if enqueue_categorization:
                    from brain.workers.categorization_worker import (
                        enqueue_categorization as enqueue_job,
                    )

                    enqueue_job(
                        conn,
                        note_id=duplicate_id,
                        title=duplicate["title"],
                        body=duplicate["body"],
                        now=now,
                    )
                return None

    embedding_error = None
    try:
        embedding = embed(build_embed_text(title, body))
    except Exception as exc:  # noqa: BLE001 -- re-raised unless a duplicate exists
        # Another writer may have captured this exact note while embedding
        # failed. Resolve that duplicate before propagating the failure.
        embedding_error = exc

    with ExitStack() as stack:
        try:
            conn = stack.enter_context(DB.transaction(immediate=True))
            # Reserve the mutation before any duplicate branch. A later note
            # or index failure rolls the receipt back with the mutation.
            if lesson_claim and not _complete_claim(conn, *lesson_claim):
                return None
            existing = conn.execute(
                "SELECT id, title, body FROM notes WHERE id = ?", (note_id,)
            ).fetchone()
            if existing:
                if existing["body"] == body:
                    bind_recorded_note(conn, note_id)
                    _apply_explicit_structured_updates_in_tx(
                        conn, note_id, structured_links,
                        source_url=source_url, now=now, writer_ctx=writer_ctx,
                    )
                    _create_structured_links_in_tx(
                        conn, note_id, structured_links, now=now, writer_ctx=writer_ctx
                    )
                    if enqueue_categorization:
                        from brain.workers.categorization_worker import (
                            enqueue_categorization as enqueue_job,
                        )

                        enqueue_job(
                            conn, note_id=note_id, title=existing["title"],
                            body=existing["body"], now=now,
                        )
                    return None
                from brain.workers.categorization_worker import note_content_hash

                note_id = f"{base_id}_{note_content_hash(title, body)[:10]}"
                duplicate = conn.execute(
                    "SELECT title, body FROM notes WHERE id = ?", (note_id,)
                ).fetchone()
                if duplicate is not None:
                    bind_recorded_note(conn, note_id)
                    _apply_explicit_structured_updates_in_tx(
                        conn, note_id, structured_links,
                        source_url=source_url, now=now, writer_ctx=writer_ctx,
                    )
                    _create_structured_links_in_tx(
                        conn, note_id, structured_links, now=now, writer_ctx=writer_ctx
                    )
                    if enqueue_categorization:
                        from brain.workers.categorization_worker import (
                            enqueue_categorization as enqueue_job,
                        )

                        enqueue_job(
                            conn, note_id=note_id, title=duplicate["title"],
                            body=duplicate["body"], now=now,
                        )
                    return None
        except Exception as recheck_error:
            if embedding_error is not None:
                raise recheck_error from embedding_error
            raise
        if embedding_error is not None:
            raise embedding_error
        if rights_label is None:
            rights_label = decide_rights(
                staff_own_text=staff_own_text,
                source_url=source_url,
                imported=imported,
                body=body,
            )
        if not recorded and _near_dedup_enabled():
            try:
                _company_mode = company_vault_enabled()
                _rights_key = (
                    {
                        "sensitivity": "unknown",
                        "division": None,
                        "owner": None,
                        "publication_state": "quarantine",
                        "rights": rights_label,
                        "project_ids": "[]",
                        "reader_grants": "[]",
                    }
                    if _company_mode
                    else None
                )
                _duplicate = find_write_time_duplicate(
                    conn,
                    embedding,
                    category,
                    rights_key=_rights_key,  # type: ignore[arg-type]
                    strict_rights=_company_mode,
                    body=body,
                )
                if _duplicate and not str(_duplicate.get("id") or "").startswith("hub_"):
                    _canonical_id = _duplicate["id"]
                    consolidate_into_canonical(
                        conn,
                        _canonical_id,
                        now=now,
                        new_tags=tags,
                        provenance=provenance,
                    )
                    _create_structured_links_in_tx(
                        conn, _canonical_id, structured_links, now=now, writer_ctx=writer_ctx
                    )
                    if enqueue_categorization:
                        from brain.workers.categorization_worker import (
                            enqueue_categorization as enqueue_job,
                        )

                        _canon = conn.execute(
                            "SELECT title, body FROM notes WHERE id = ?",
                            (_canonical_id,),
                        ).fetchone()
                        if _canon is not None:
                            enqueue_job(
                                conn, note_id=_canonical_id,
                                title=_canon["title"], body=_canon["body"], now=now,
                            )
                    return _canonical_id
            except Exception as dedup_error:  # noqa: BLE001 - fail open
                logger.warning("write-time dedup skipped: %s", dedup_error)
        # VX: a valid_until: tag sets the column. The worker has no HTTP
        # surface, so a malformed tag fails closed (expired sentinel).
        from brain.valid_until_backfill import SENTINEL, expiry_from_tags

        _explicit_valid_until = valid_until
        try:
            _tag_valid_until = expiry_from_tags(tags)
        except ValueError:
            _tag_valid_until = SENTINEL
        if _explicit_valid_until:
            valid_until = _explicit_valid_until
        elif _tag_valid_until is not None:
            valid_until = _tag_valid_until
        elif category == "handoff":
            valid_until = _handoff_valid_until()
        else:
            valid_until = None
        conn.execute(
            """INSERT INTO notes
                 (id, title, category, body, tags, strength, created_at, updated_at,
                  provenance, source_url, valid_until)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                note_id, title, category, body, json.dumps(tags), strength,
                now, now, provenance, source_url, valid_until,
            ),
        )
        bind_recorded_note(conn, note_id)
        from brain.utils.review_visibility import initial_review_status

        rev_status = initial_review_status(
            system_note=(category in ("cluster", "agent-config")),
        )
        if rev_status != "approved":
            try:
                conn.execute(
                    "UPDATE notes SET review_status = ? WHERE id = ?",
                    (rev_status, note_id),
                )
            except sqlite3.OperationalError as exc:
                if "no such column" not in str(exc).lower():
                    raise
        if rights_label is None:
            rights_label = decide_rights(
                staff_own_text=staff_own_text,
                source_url=source_url,
                imported=imported,
                body=body,
            )
        stamp_rights(conn, note_id, rights_label)
        # P5: fielded FTS so BM25 can weight title/body/tags differently.
        conn.execute(
            "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
            (note_id, title, body, json.dumps(tags)),
        )
        conn.execute(
            "INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)",
            (note_id, json.dumps(embedding)),
        )
        if target_hub_id:
            # Manual `derives_from` edge — mirrors bulk_ingest's hub-link
            # logic so session-derived notes reinforce hub centrality too.
            conn.execute(
                """INSERT OR IGNORE INTO links
                     (source_id, target_id, relation,
                      base_strength, effective_strength,
                      provenance, evidence_json, created_at)
                   VALUES (?, ?, 'derives_from', 0.7, 0.7, 'manual', ?, ?)""",
                (
                    note_id,
                    target_hub_id,
                    json.dumps({"kind": "session_hub_link", "tags": tags}),
                    now,
                ),
            )
        else:
            # Orphan guard: guarantee exactly one edge when the classifier
            # supplied no hub. Uses semantic KNN → hub-by-tag → weak KNN.
            # INSERT is wrapped separately so a constraint/IO failure never
            # rolls back the note / FTS / vector rows already written above.
            from brain.utils.anchor import resolve_fallback_anchor

            anchor = resolve_fallback_anchor(
                conn, note_id, embedding, tags, category
            )
            if anchor:
                try:
                    before = conn.total_changes
                    conn.execute(
                        """INSERT OR IGNORE INTO links
                             (source_id, target_id, relation,
                              base_strength, effective_strength,
                              provenance, evidence_json, created_at)
                           VALUES (?, ?, ?, ?, ?, 'orphan_guard', ?, ?)""",
                        (
                            note_id,
                            anchor["target_id"],
                            anchor["relation"],
                            anchor["strength"],
                            anchor["strength"],
                            json.dumps(anchor["evidence"]),
                            now,
                        ),
                    )
                    if conn.total_changes == before:
                        logger.warning(
                            "orphan_guard edge not written for %s -> %s "
                            "(duplicate or constraint rejected the row)",
                            note_id,
                            anchor["target_id"],
                        )
                except Exception as e:
                    logger.warning(
                        "orphan_guard INSERT failed for %s (note kept): %s",
                        note_id,
                        e,
                    )

        # Structural hub membership, independent of target_hub_id and of the
        # orphan guard: a lesson belongs to hub_behaviour because of what it
        # is. Keeps the hub from decaying as new lessons arrive.
        # Failure-isolated — the note must survive an edge problem.
        try:
            from brain.utils.anchor import anchor_category_hub

            anchor_category_hub(conn, note_id, category, now)
        except Exception as e:
            logger.warning(
                "category hub anchor failed for %s (note kept): %s", note_id, e
            )

        _create_structured_links_in_tx(
            conn, note_id, structured_links, now=now, writer_ctx=writer_ctx
        )

        if enqueue_categorization:
            from brain.workers.categorization_worker import enqueue_categorization

            enqueue_categorization(
                conn, note_id=note_id, title=title, body=body, now=now,
                baseline_category=category,
            )

    return note_id


def _slugify(text: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", text.lower())
    return re.sub(r"[-\s]+", "_", slug).strip("_")[:80]


def _split_content(content: str) -> List[Dict[str, str]]:
    """Split content into sections by markdown headers or paragraph breaks."""
    sections: List[Dict[str, str]] = []
    parts = re.split(r"\n#{1,3}\s+", content)
    for i, part in enumerate(parts):
        lines = part.strip().split("\n")
        title = lines[0][:80] if lines else f"Section {i + 1}"
        text = "\n".join(lines[1:]) if len(lines) > 1 else part
        sections.append({"title": title, "text": text})
    return sections if sections else [{"title": "Content", "text": content}]
