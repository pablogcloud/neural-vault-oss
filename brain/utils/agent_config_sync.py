# brain/utils/agent_config_sync.py
"""Snapshot builder and idempotent DB sync for agent-config behavior docs.

Builds a redacted snapshot of an agent-config checkout (MAIN.md, rules
template, manuals, references, routing state, and every skill) and applies
it to the vault as deterministic ``agent_config_*`` / ``skill_*`` notes.
Re-running with unchanged content is a no-op (content SHA-256 in a
``sha256:<hex16>`` tag decides). Removed docs/skills are tombstoned, never
hard-deleted. Auto ``applies_to`` links connect skills to matching
problem/solution notes.

The config directory is always passed in — no personal paths are hardcoded.
Secrets are redacted via ``brain.utils.llm_provider.redact_secrets`` before
anything is persisted.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import struct
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from brain.note_writes import insert_tagged_note, update_tagged_note
from brain.valid_until_backfill import expiry_from_tags

logger = logging.getLogger("agent_config_sync")

SCHEMA_VERSION = "agent-config-sync.v1"
PROVENANCE = "agent-config-sync"
MANIFEST_ID = "agent_config_state"

_MAX_ROUTING_CHARS = 6000
_MAX_SKILL_BODY_CHARS = 4000
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_DOC_ID_RE = re.compile(r"^agent_config_[a-z0-9][a-z0-9_]{0,120}$")
_SKILL_ID_RE = re.compile(r"^skill_[a-z0-9][a-z0-9_]{0,120}$")

# Secret scrubbers beyond llm_provider.redact_secrets (H1):
# <private> blocks, Bearer tokens, quoted JSON credentials, and env assignments.
_PRIVATE_BLOCK_RE = re.compile(r"<private>.*?</private>", re.IGNORECASE | re.DOTALL)
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._\-+/=]{6,}", re.IGNORECASE)
_JSON_SECRET_RE = re.compile(
    r'("(?:api[_-]?key|token|secret|password|passwd|auth(?:orization)?|'
    r'access[_-]?token|refresh[_-]?token|private[_-]?key|client[_-]?secret|'
    r'webhook[_-]?secret|cookie)"\s*:\s*")([^"]+)(")',
    re.IGNORECASE,
)
_ENV_SECRET_RE = re.compile(
    r"(\b[A-Z0-9_]*(?:TOKEN|SECRET|API_KEY|PRIVATE_KEY|PASSWORD|PASSWD|AUTH_HEADER)[A-Z0-9_]*\s*=\s*)"
    r"(\"[^\"]*\"|'[^']*'|[^\s#;]+)",
)


class OwnershipConflictError(ValueError):
    """Raised when a sync item ID collides with a non-sync note."""


def _scrub_secrets(text: Any) -> str:
    """Redact credentials, private blocks, JSON tokens, and env secrets."""
    from brain.utils.llm_provider import redact_secrets

    if text is None:
        return ""
    out = str(text)
    if not out:
        return ""
    out = _PRIVATE_BLOCK_RE.sub("[REDACTED]", out)
    out = redact_secrets(out)
    out = _BEARER_RE.sub("Bearer [REDACTED]", out)
    out = _JSON_SECRET_RE.sub(r"\1[REDACTED]\3", out)
    out = _ENV_SECRET_RE.sub(r"\1[REDACTED]", out)
    return out


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (value or "").lower())
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug or "item"


def _sha256(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _read_redacted(path: Path) -> str:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return _scrub_secrets(raw)


def _git_meta(config_dir: Path) -> tuple[Optional[str], Optional[str], bool]:
    """(commit_sha, branch, dirty); (None, None, False) outside a git repo."""
    if not (config_dir / ".git").exists():
        return None, None, False
    try:
        def _run(*args: str) -> str:
            out = subprocess.run(
                ["git", "-C", str(config_dir), *args],
                capture_output=True, text=True, timeout=10, check=False,
            )
            return (out.stdout or "").strip() if out.returncode == 0 else ""

        sha = _run("rev-parse", "HEAD") or None
        branch = _run("rev-parse", "--abbrev-ref", "HEAD") or None
        dirty = bool(_run("status", "--porcelain"))
        return sha, branch, dirty
    except Exception:  # noqa: BLE001 — git is optional here
        logger.debug("git metadata unavailable for %s", config_dir, exc_info=True)
        return None, None, False


def _title_from_body(body: str, fallback: str) -> str:
    for line in (body or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
            if title:
                return title[:200]
    return fallback


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    """Split YAML frontmatter; tolerant of malformed/missing blocks."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    raw_block = text[3:end]
    rest = text[end + 4:]
    if rest.startswith("\n"):
        rest = rest[1:]
    parsed: dict = {}
    try:
        import yaml

        loaded = yaml.safe_load(raw_block)
        if isinstance(loaded, dict):
            parsed = loaded
    except Exception:  # noqa: BLE001 — fall back to the simple parser
        parsed = {}
    if not parsed:
        current_key: Optional[str] = None
        for line in raw_block.splitlines():
            stripped = line.strip()
            if stripped.startswith("- ") and current_key:
                existing = parsed.get(current_key)
                item = stripped[2:].strip().strip("'\"")
                if isinstance(existing, list):
                    existing.append(item)
                elif existing:
                    parsed[current_key] = [existing, item]
                else:
                    parsed[current_key] = [item]
                continue
            if ":" in line and not line[:1].isspace():
                key, _, value = line.partition(":")
                key = key.strip()
                value = value.strip()
                current_key = key
                if value.startswith("[") and value.endswith("]"):
                    inner = value[1:-1].strip()
                    parsed[key] = (
                        [v.strip().strip("'\"") for v in inner.split(",") if v.strip()]
                        if inner else []
                    )
                else:
                    parsed[key] = value.strip("'\"")
    return parsed, rest


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]
    text = str(value).strip()
    return [text] if text else []


# ---------------------------------------------------------------------------
# Snapshot builder
# ---------------------------------------------------------------------------

def _make_document(
    *,
    note_id: str,
    rel_path: str,
    category: str,
    role: str,
    strength: float,
    body: str,
    fallback_title: str,
) -> dict:
    body = (body or "").strip()
    digest = _sha256(body)
    return {
        "id": note_id,
        "title": _title_from_body(body, fallback_title),
        "category": category,
        "role": role,
        "strength": strength,
        "rel_path": rel_path,
        "body": body,
        "sha256": digest,
        "tags": [
            "agent-config",
            f"kind:{category}",
            f"role:{role}",
            "source:agent-config",
            f"sha256:{digest[:16]}",
        ],
    }


def _routing_document(config_dir: Path) -> Optional[dict]:
    candidates = ["layers.json", "data/seat-env.json", "data/usage-config.json"]
    sections: list[str] = []
    first_rel: Optional[str] = None
    for rel in candidates:
        path = config_dir / rel
        if not path.is_file():
            continue
        if first_rel is None:
            first_rel = rel
        sections.append(f"## {rel}\n{_read_redacted(path).strip()}")
    if not sections:
        return None
    body = _scrub_secrets("\n\n".join(sections))[:_MAX_ROUTING_CHARS]
    return _make_document(
        note_id="agent_config_routing_state",
        rel_path=first_rel or "layers.json",
        category="reference",
        role="routing",
        strength=8.5,
        body=body,
        fallback_title="Agent Config Routing State",
    )


def _skill_note_body(
    *, name: str, description: str, rel_path: str, pack: Optional[str], scrubbed: str
) -> str:
    lines = [f"# {name}", ""]
    if description:
        lines.append(f"Trigger/Description: {description}")
    lines.append(f"Skill Path: {rel_path}")
    if pack:
        lines.append(f"Pack: {pack}")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(scrubbed.strip())
    return "\n".join(lines)[:_MAX_SKILL_BODY_CHARS]


def build_snapshot(config_dir: Path, *, machine: Optional[str] = None) -> dict:
    """Collect a redacted agent-config snapshot from ``config_dir``."""
    config_dir = Path(config_dir)
    if not config_dir.exists() or not config_dir.is_dir():
        raise ValueError(f"agent-config directory not found: {config_dir}")
    has_core = (
        (config_dir / "MAIN.md").is_file()
        or (config_dir / "templates" / "RULES.template.md").is_file()
        or (config_dir / "skills").is_dir()
    )
    if not has_core:
        raise ValueError(
            f"invalid agent-config checkout (expected MAIN.md, templates/RULES.template.md, or skills/): {config_dir}"
        )
    commit_sha, branch, dirty = _git_meta(config_dir)
    documents: list[dict] = []

    main_path = config_dir / "MAIN.md"
    if main_path.is_file():
        documents.append(_make_document(
            note_id="agent_config_main", rel_path="MAIN.md", category="procedure",
            role="boot", strength=9.0, body=_read_redacted(main_path),
            fallback_title="Agent Config Main",
        ))

    rules_path = config_dir / "templates" / "RULES.template.md"
    if rules_path.is_file():
        documents.append(_make_document(
            note_id="agent_config_rules", rel_path="templates/RULES.template.md",
            category="preference", role="rules", strength=9.5,
            body=_read_redacted(rules_path), fallback_title="Agent Config Rules",
        ))

    manual_dir = config_dir / "manual"
    if manual_dir.is_dir():
        for path in sorted(manual_dir.glob("*.md")):
            documents.append(_make_document(
                note_id=f"agent_config_manual_{_slugify(path.stem)}",
                rel_path=f"manual/{path.name}", category="procedure", role="manual",
                strength=8.5, body=_read_redacted(path),
                fallback_title=f"Agent Config Manual {path.stem}",
            ))

    ref_dir = config_dir / "references"
    if ref_dir.is_dir():
        for path in sorted(ref_dir.glob("*.md")):
            documents.append(_make_document(
                note_id=f"agent_config_ref_{_slugify(path.stem)}",
                rel_path=f"references/{path.name}", category="reference",
                role="reference", strength=8.0, body=_read_redacted(path),
                fallback_title=f"Agent Config Reference {path.stem}",
            ))

    routing = _routing_document(config_dir)
    if routing is not None:
        documents.append(routing)

    skills: list[dict] = []
    skills_dir = config_dir / "skills"
    if skills_dir.is_dir():
        for skill_file in sorted(skills_dir.glob("*/SKILL.md")):
            slug = _slugify(skill_file.parent.name)
            rel_path = f"skills/{skill_file.parent.name}/SKILL.md"
            raw = _read_redacted(skill_file)
            frontmatter, remainder = _parse_frontmatter(raw)
            name = str(frontmatter.get("name") or "").strip() or slug.replace("_", " ").title()
            description = str(frontmatter.get("description") or "").strip()
            pack_raw = frontmatter.get("pack")
            pack = str(pack_raw).strip() if pack_raw else None
            triggers = _as_str_list(frontmatter.get("triggers"))
            if not description:
                for line in remainder.splitlines():
                    stripped = line.strip()
                    if stripped and not stripped.startswith("#"):
                        description = stripped
                        break
            scrubbed = _scrub_secrets(remainder)
            body = _skill_note_body(
                name=name, description=description[:500], rel_path=rel_path,
                pack=pack, scrubbed=scrubbed,
            )
            digest = _sha256(body)
            skill: dict[str, Any] = {
                "id": f"skill_{slug}",
                "slug": slug,
                "name": name,
                "title": name,
                "description": description[:500],
                "trigger": description[:500],
                "rel_path": rel_path,
                "body": body,
                "category": "skill",
                "strength": 8.0,
                "sha256": digest,
                "pack": pack,
                "triggers": triggers,
            }
            skills.append(skill)

    return {
        "schema_version": SCHEMA_VERSION,
        "commit_sha": commit_sha,
        "branch": branch,
        "dirty": dirty,
        "machine": machine,
        "generated_at": _now_iso(),
        "documents": documents,
        "skills": skills,
    }


# ---------------------------------------------------------------------------
# DB apply (idempotent upsert, tombstone sweep, skill linking)
# ---------------------------------------------------------------------------

def _parse_tags(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [t for t in raw if isinstance(t, str)]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return [raw]
        if isinstance(parsed, list):
            return [t for t in parsed if isinstance(t, str)]
    return []


def _row_dict(row: Any) -> Optional[dict]:
    if row is None:
        return None
    if isinstance(row, dict):
        return dict(row)
    try:
        return dict(row)
    except Exception:  # noqa: BLE001
        return None


def _sha_tag(tags: list[str]) -> Optional[str]:
    for tag in tags:
        if tag.startswith("sha256:"):
            return tag[len("sha256:"):]
    return None


def _try_embed(title: str, body: str) -> Optional[list[float]]:
    """Embed when the local model is present; fail soft to None otherwise.

    Skipping when model files are absent avoids triggering a multi-hundred-MB
    download from a sync request; the embed worker owns model fetching.
    """
    try:
        from brain.utils import embeddings as emb_mod

        model_dir = getattr(emb_mod, "MODEL_DIR", None)
        if model_dir is not None and not (Path(model_dir) / "model.onnx").exists():
            return None
        build = getattr(emb_mod, "build_embed_text", None)
        text = build(title, body) if callable(build) else f"{title} {body}"
        vec = emb_mod.embed(text)
        return [float(x) for x in vec] if vec else None
    except Exception:  # noqa: BLE001 — vector index is best-effort
        logger.debug("embedding unavailable; skipping vec row", exc_info=True)
        return None


def _write_fts_chunk(conn, note_id: str, title: str, body: str, tags_json: str) -> None:
    try:
        conn.execute("DELETE FROM chunks WHERE note_id = ?", (note_id,))
        conn.execute(
            "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
            (note_id, title, body, tags_json),
        )
    except Exception:  # noqa: BLE001 — FTS is best-effort
        logger.debug("chunks write failed for %s", note_id, exc_info=True)


def _replace_vec_rows(
    conn,
    purge_ids: list[str],
    insert_vectors: dict[str, list[float]],
) -> None:
    """Batch-purge stale/updated vec0 rows (sqlite-vec 0.1.1 safe) then insert replacements."""
    if purge_ids:
        try:
            from brain.utils.ingest_hygiene import _delete_vec_rows

            _delete_vec_rows(conn, list(dict.fromkeys(purge_ids)))
        except Exception:  # noqa: BLE001 — sqlite-vec unavailable
            logger.debug("vec purge failed", exc_info=True)
    for note_id, embedding in insert_vectors.items():
        if not embedding:
            continue
        try:
            conn.execute(
                "INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)",
                (note_id, json.dumps(embedding)),
            )
        except Exception:  # noqa: BLE001 — sqlite-vec unavailable
            logger.debug("vec insert failed for %s", note_id, exc_info=True)


def _is_sync_owned_row(row: dict) -> bool:
    return row.get("provenance") == PROVENANCE


def _upsert_note(
    conn,
    *,
    item: dict,
    tags: list[str],
    now: str,
    company_mode: bool = False,
) -> tuple[str, bool]:
    """Insert/update one note. Returns (status, vec_needs_refresh).

    Raises ``OwnershipConflictError`` if ``note_id`` already exists under
    another provenance (H2). Compares full managed metadata (LOW-1).
    """
    note_id = str(item.get("id") or "")
    title = str(item.get("title") or note_id)
    category = str(item.get("category") or "general")
    body = str(item.get("body") or "")
    rel_path = str(item.get("rel_path") or "")
    try:
        strength = float(item.get("strength") or 4.0)
    except (TypeError, ValueError):
        strength = 4.0
    tags_json = json.dumps(tags)
    watched = json.dumps([rel_path]) if rel_path else "[]"
    source_url = f"agent-config:{rel_path}" if rel_path else "agent-config:manifest"

    row = _row_dict(conn.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone())
    if row is not None and not _is_sync_owned_row(row):
        raise OwnershipConflictError(
            f"refusing to overwrite non-sync note {note_id!r} (provenance={row.get('provenance')!r})"
        )

    if row is not None and not row.get("retracted_at"):
        expiry = expiry_from_tags(tags, row.get("valid_until"))
        existing_sha = _sha_tag(_parse_tags(row.get("tags")))
        try:
            existing_strength = float(row.get("strength")) if row.get("strength") is not None else None
        except (TypeError, ValueError):
            existing_strength = None
        same_content = (
            (row.get("title") or "") == title
            and existing_sha is not None
            and existing_sha == _sha256(body)[:16]
        )
        same_meta = (
            (row.get("category") or "") == category
            and (row.get("tags") or "") == tags_json
            and (expiry is None or expiry == row.get("valid_until"))
            and existing_strength == strength
            and (row.get("watched_paths") or "[]") == watched
            and (row.get("source_url") or "") == source_url
        )
        if same_content and same_meta:
            if not row.get("last_confirmed_at"):
                conn.execute(
                    "UPDATE notes SET last_confirmed_at = ? WHERE id = ?", (now, note_id)
                )
            return "unchanged", False

    if row is None:
        insert_tagged_note(
            conn, note_id=note_id, title=title, category=category, body=body, tags=tags,
            strength=strength, now=now, provenance=PROVENANCE, source_url=source_url,
            last_confirmed_at=now, watched_paths=watched,
        )
        _write_fts_chunk(conn, note_id, title, body, tags_json)
        return "created", True

    existing_sha = _sha_tag(_parse_tags(row.get("tags")))
    content_changed = (
        row.get("retracted_at") is not None
        or (row.get("title") or "") != title
        or existing_sha != _sha256(body)[:16]
    )
    update_tagged_note(
        conn, note_id, tags, now, title=title, category=category, body=body, strength=strength,
        provenance=PROVENANCE, source_url=source_url, last_confirmed_at=now, watched_paths=watched,
        refresh_required=0, retracted_at=None, retract_reason=None,
        quarantine=company_mode and content_changed,
    )
    _write_fts_chunk(conn, note_id, title, body, tags_json)
    return "updated", content_changed


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall((text or "").lower()))


def _overlap(a_tokens: set[str], b_tokens: set[str]) -> float:
    """Overlap coefficient: |intersection| / min(|A|, |B|)."""
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / min(len(a_tokens), len(b_tokens))


def _decode_vec_blob(raw: Any) -> Optional[list[float]]:
    """Decode sqlite-vec float32 BLOB or JSON array into list[float] (M2)."""
    if raw is None:
        return None
    if isinstance(raw, (bytes, bytearray, memoryview)):
        buf = bytes(raw)
        if not buf or len(buf) % 4 != 0:
            return None
        count = len(buf) // 4
        return list(struct.unpack(f"<{count}f", buf))
    if isinstance(raw, str):
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [float(x) for x in parsed]
        return None
    if isinstance(raw, (list, tuple)):
        return [float(x) for x in raw]
    return None


def _skill_embedding(conn, skill_id: str, title: str, body: str) -> Optional[list[float]]:
    try:
        row = conn.execute(
            "SELECT embedding FROM vec_chunks_v2 WHERE note_id = ?", (skill_id,)
        ).fetchone()
        if row is not None:
            raw = row[0] if not isinstance(row, dict) else row.get("embedding")
            decoded = _decode_vec_blob(raw)
            if decoded:
                return decoded
    except Exception:  # noqa: BLE001 — fall through to fresh embed / tokens
        pass
    return _try_embed(title, body)


def _target_eligible_for_auto_link(row: dict, *, company_mode: bool, today: str) -> bool:
    """Exclude expired notes; in company mode allow only shared published non-confidential notes (H3)."""
    from brain.note_visibility import EXPIRED_SENTINEL, resolved_valid_until

    until = resolved_valid_until(row.get("valid_until"), row.get("tags"))
    if until == EXPIRED_SENTINEL or (until and until < today):
        return False
    if company_mode:
        if row.get("publication_state") != "published":
            return False
        if row.get("sensitivity") != "internal":
            return False
    return True


def _compute_skill_link_plan(
    conn,
    *,
    max_links_per_skill: int,
    min_skill_sim: float,
    company_mode: bool,
    precomputed_vectors: Optional[dict[str, list[float]]] = None,
) -> dict[str, list[tuple[str, float, str]]]:
    """Compute ranked target links per active skill without holding a write lock."""
    today = datetime.now(timezone.utc).date().isoformat()
    try:
        skill_rows = [
            _row_dict(r) for r in conn.execute(
                "SELECT * FROM notes WHERE retracted_at IS NULL AND category = 'skill' ORDER BY id"
            ).fetchall()
        ]
        target_rows = [
            _row_dict(r) for r in conn.execute(
                """SELECT * FROM notes WHERE retracted_at IS NULL
                   AND category IN ('problem', 'solution') ORDER BY id"""
            ).fetchall()
        ]
    except Exception:  # noqa: BLE001 — minimal DBs without categories still sync
        return {}
    skill_rows = [
        r for r in skill_rows
        if r and r.get("id") and _target_eligible_for_auto_link(r, company_mode=False, today=today)
    ]
    target_rows = [
        r for r in target_rows
        if r and r.get("id") and _target_eligible_for_auto_link(r, company_mode=company_mode, today=today)
    ]
    if not skill_rows:
        return {}
    targets_by_id = {r["id"]: r for r in target_rows}
    target_tokens = {
        r["id"]: _tokens(f"{r.get('title') or ''} {r.get('body') or ''}")
        for r in target_rows
    }
    cap = max(0, int(max_links_per_skill))
    plan: dict[str, list[tuple[str, float, str]]] = {}

    for skill in skill_rows:
        skill_id = skill["id"]
        scored: dict[str, tuple[float, str]] = {}
        if targets_by_id:
            embedding = (precomputed_vectors or {}).get(skill_id) or _skill_embedding(
                conn, skill_id, skill.get("title") or "", skill.get("body") or ""
            )
            if embedding:
                try:
                    from brain.utils.vec_knn import vec_knn

                    for row in vec_knn(conn, embedding, 50) or []:
                        try:
                            tid, distance = row[0], float(row[1])
                        except Exception:  # noqa: BLE001
                            continue
                        if tid == skill_id or tid not in targets_by_id:
                            continue
                        cosine = max(-1.0, min(1.0, 1.0 - (distance * distance) / 2.0))
                        if cosine >= min_skill_sim:
                            scored[tid] = (cosine, "embedding")
                except Exception:  # noqa: BLE001 — token fallback below
                    logger.debug("vec linking unavailable for %s", skill_id, exc_info=True)

            if not scored:
                skill_tokens = _tokens(f"{skill.get('title') or ''} {skill.get('body') or ''}")
                for target in target_rows:
                    score = _overlap(skill_tokens, target_tokens[target["id"]])
                    if score >= min_skill_sim and score > 0:
                        scored[target["id"]] = (score, "token_overlap")

        ranked = sorted(scored.items(), key=lambda kv: (-kv[1][0], kv[0]))
        plan[skill_id] = [(tid, score, via) for tid, (score, via) in ranked[:cap]]
    return plan


def _apply_skill_link_plan(
    conn,
    plan: dict[str, list[tuple[str, float, str]]],
    *,
    now: str,
) -> int:
    """Reconcile sync-owned ``applies_to`` links while preserving manual links (M6)."""
    created = 0
    for skill_id, desired in plan.items():
        desired_ids = {tid for tid, _score, _via in desired}
        # Remove stale sync-owned embedding links no longer in the ranked set.
        try:
            existing_rows = conn.execute(
                """SELECT target_id, evidence_json FROM links
                   WHERE source_id = ? AND relation = 'applies_to'
                     AND provenance = 'embedding'""",
                (skill_id,),
            ).fetchall()
            for erow in existing_rows:
                etarget = erow[0] if not isinstance(erow, dict) else erow.get("target_id")
                ejson = erow[1] if not isinstance(erow, dict) else erow.get("evidence_json")
                try:
                    ev = json.loads(ejson or "{}")
                except Exception:  # noqa: BLE001
                    ev = {}
                if isinstance(ev, dict) and ev.get("source") == PROVENANCE and etarget not in desired_ids:
                    conn.execute(
                        """DELETE FROM links
                           WHERE source_id = ? AND target_id = ?
                             AND relation = 'applies_to' AND provenance = 'embedding'""",
                        (skill_id, etarget),
                    )
        except Exception:  # noqa: BLE001
            logger.debug("stale skill link reconciliation failed for %s", skill_id, exc_info=True)

        for target_id, score, via in desired:
            try:
                before = conn.total_changes
                conn.execute(
                    """INSERT OR IGNORE INTO links
                       (source_id, target_id, relation, base_strength,
                        effective_strength, provenance, evidence_json, created_at)
                       VALUES (?, ?, 'applies_to', ?, ?, 'embedding', ?, ?)""",
                    (
                        skill_id, target_id, round(float(score), 4),
                        round(float(score), 4),
                        json.dumps({"score": round(float(score), 4), "via": via,
                                    "source": PROVENANCE}),
                        now,
                    ),
                )
                if conn.total_changes > before:
                    created += 1
            except Exception:  # noqa: BLE001 — links CHECK variants fail soft
                logger.debug("skill link insert failed %s -> %s", skill_id, target_id,
                             exc_info=True)
    return created


def _link_skills_inner(conn, *, max_links_per_skill: int, min_skill_sim: float, now: str) -> int:
    from brain.auth_company import company_vault_enabled

    plan = _compute_skill_link_plan(
        conn,
        max_links_per_skill=max_links_per_skill,
        min_skill_sim=min_skill_sim,
        company_mode=company_vault_enabled(),
    )
    return _apply_skill_link_plan(conn, plan, now=now)


def link_skills_to_problems_and_solutions(
    conn=None,
    *,
    max_links_per_skill: int = 8,
    min_skill_sim: float = 0.50,
) -> int:
    """Create and reconcile capped ``applies_to`` links from skills to matching problems/solutions."""
    from brain.auth_company import company_vault_enabled

    company_mode = company_vault_enabled()
    if conn is not None:
        plan = _compute_skill_link_plan(
            conn,
            max_links_per_skill=max_links_per_skill,
            min_skill_sim=min_skill_sim,
            company_mode=company_mode,
        )
        return _apply_skill_link_plan(conn, plan, now=_now_iso())
    from brain import database as _db

    read_conn = _db.get_connection()
    plan = _compute_skill_link_plan(
        read_conn,
        max_links_per_skill=max_links_per_skill,
        min_skill_sim=min_skill_sim,
        company_mode=company_mode,
    )
    with _db.transaction(immediate=True) as owned:
        return _apply_skill_link_plan(owned, plan, now=_now_iso())


def _manifest_body(metadata: dict, document_ids: list[str]) -> str:
    lines = [
        "# Agent Config Sync State",
        "",
        f"commit_sha: {metadata.get('commit_sha') or ''}",
        f"branch: {metadata.get('branch') or ''}",
        f"machine: {metadata.get('machine') or ''}",
        f"synced_at: {metadata.get('synced_at') or ''}",
        f"skills_count: {metadata.get('skills_count', 0)}",
        f"documents_count: {len(document_ids)}",
        "document_ids: " + ", ".join(document_ids),
        "",
        "```json",
        json.dumps(metadata, ensure_ascii=False, sort_keys=True),
        "```",
    ]
    return "\n".join(lines)


def _normalize_and_validate_snapshot(snapshot: dict, *, allow_empty: bool) -> dict:
    """Validate namespaces, reject malformed/empty snapshots, and scrub all fields (H1, H2, H4)."""
    if not isinstance(snapshot, dict):
        raise ValueError("snapshot must be a JSON object")
    version = snapshot.get("schema_version")
    if version is not None and version != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {version!r}; expected {SCHEMA_VERSION!r}")
    raw_docs = snapshot.get("documents")
    raw_skills = snapshot.get("skills")
    if raw_docs is None or not isinstance(raw_docs, list):
        raise ValueError("snapshot requires a 'documents' list")
    if raw_skills is None or not isinstance(raw_skills, list):
        raise ValueError("snapshot requires a 'skills' list")
    if not allow_empty and len(raw_docs) == 0 and len(raw_skills) == 0:
        raise ValueError(
            "refusing empty snapshot (pass allow_empty=True for an explicit administrative clear)"
        )

    seen_ids: set[str] = set()
    documents: list[dict] = []
    for idx, doc in enumerate(raw_docs):
        if not isinstance(doc, dict):
            raise ValueError(f"documents[{idx}] must be an object")
        doc_id = str(doc.get("id") or "").strip()
        if not doc_id or doc_id == MANIFEST_ID or not _DOC_ID_RE.fullmatch(doc_id):
            raise ValueError(
                f"invalid document id {doc_id!r}; must match agent_config_* and not equal {MANIFEST_ID!r}"
            )
        if doc_id in seen_ids:
            raise ValueError(f"duplicate id in snapshot: {doc_id!r}")
        seen_ids.add(doc_id)
        body = _scrub_secrets(doc.get("body") or "")
        title = _scrub_secrets(doc.get("title") or doc_id)[:200] or doc_id
        rel_path = _scrub_secrets(doc.get("rel_path") or "")[:300]
        role = _slugify(str(doc.get("role") or "")) if doc.get("role") else ""
        category = str(doc.get("category") or "reference").strip().lower() or "reference"
        documents.append({
            "id": doc_id,
            "title": title,
            "category": category,
            "role": role,
            "rel_path": rel_path,
            "body": body,
            "strength": doc.get("strength"),
        })

    skills: list[dict] = []
    for idx, skill in enumerate(raw_skills):
        if not isinstance(skill, dict):
            raise ValueError(f"skills[{idx}] must be an object")
        skill_id = str(skill.get("id") or "").strip()
        if not skill_id or not _SKILL_ID_RE.fullmatch(skill_id):
            raise ValueError(f"invalid skill id {skill_id!r}; must match skill_*")
        if skill_id in seen_ids:
            raise ValueError(f"duplicate id in snapshot: {skill_id!r}")
        seen_ids.add(skill_id)
        slug = _slugify(str(skill.get("slug") or skill_id.removeprefix("skill_")))
        rel_path = _scrub_secrets(skill.get("rel_path") or f"skills/{slug}/SKILL.md")[:300]
        body = _scrub_secrets(skill.get("body") or "")[:_MAX_SKILL_BODY_CHARS]
        title = _scrub_secrets(skill.get("title") or skill.get("name") or skill_id)[:200] or skill_id
        skills.append({
            "id": skill_id,
            "slug": slug,
            "title": title,
            "category": "skill",
            "rel_path": rel_path,
            "body": body,
            "strength": skill.get("strength") or 8.0,
        })

    return {
        "schema_version": SCHEMA_VERSION,
        "commit_sha": _scrub_secrets(snapshot.get("commit_sha"))[:64] or None,
        "branch": _scrub_secrets(snapshot.get("branch"))[:120] or None,
        "machine": _scrub_secrets(snapshot.get("machine"))[:120] or None,
        "documents": documents,
        "skills": skills,
    }


def _prepare_sync_items(clean: dict, now: str) -> tuple[list[tuple[str, dict, list[str]]], dict, tuple[dict, list[str]]]:
    items: list[tuple[str, dict, list[str]]] = []
    for doc in clean["documents"]:
        digest = _sha256(doc["body"])
        role = doc["role"]
        category = doc["category"]
        tags = [
            "agent-config", f"kind:{category}",
            *([f"role:{role}"] if role else []),
            "source:agent-config", f"sha256:{digest[:16]}",
        ]
        items.append(("documents", doc, tags))

    for skill in clean["skills"]:
        digest = _sha256(skill["body"])
        tags = [
            "kind:skill", "agent-config", "source:agent-config",
            f"skill:{skill['slug']}", f"skill_path:{skill['rel_path']}",
            f"sha256:{digest[:16]}",
        ]
        items.append(("skills", skill, tags))

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "commit_sha": clean.get("commit_sha"),
        "branch": clean.get("branch"),
        "machine": clean.get("machine"),
        "synced_at": now,
        "document_ids": [d["id"] for d in clean["documents"]],
        "skill_ids": [s["id"] for s in clean["skills"]],
        "skills_count": len(clean["skills"]),
        "documents_count": len(clean["documents"]),
    }
    manifest_body = _manifest_body(metadata, metadata["document_ids"])
    manifest_digest = _sha256(manifest_body)
    manifest_item = {
        "id": MANIFEST_ID,
        "title": "Agent Config Sync State",
        "category": "reference",
        "body": manifest_body,
        "rel_path": "agent-config-state",
        "strength": 8.5,
    }
    manifest_tags = [
        "kind:reference", "agent-config", "agent-config:manifest",
        f"sha256:{manifest_digest[:16]}",
    ]
    return items, metadata, (manifest_item, manifest_tags)


def _precompute_vectors(
    read_conn,
    items: list[tuple[str, dict, list[str]]],
    manifest_pair: tuple[dict, list[str]],
) -> dict[str, list[float]]:
    """Compute embeddings for new/changed notes BEFORE taking the write lock (M7)."""
    existing: dict[str, dict] = {}
    all_ids = [item["id"] for _bucket, item, _tags in items] + [manifest_pair[0]["id"]]
    if all_ids:
        placeholders = ",".join("?" for _ in all_ids)
        try:
            for row in read_conn.execute(
                f"SELECT id, title, tags, retracted_at FROM notes WHERE id IN ({placeholders})",
                tuple(all_ids),
            ).fetchall():
                d = _row_dict(row)
                if d and d.get("id"):
                    existing[d["id"]] = d
        except Exception:  # noqa: BLE001
            existing = {}

    vectors: dict[str, list[float]] = {}
    for _bucket, item, _tags in [*items, ("manifest", manifest_pair[0], manifest_pair[1])]:
        nid = item["id"]
        row = existing.get(nid)
        needs_embed = (
            row is None
            or row.get("retracted_at") is not None
            or (row.get("title") or "") != item["title"]
            or _sha_tag(_parse_tags(row.get("tags"))) != _sha256(item["body"])[:16]
        )
        if needs_embed:
            vec = _try_embed(item["title"], item["body"])
            if vec:
                vectors[nid] = vec
    return vectors


def _apply_writes(
    conn,
    clean: dict,
    items: list[tuple[str, dict, list[str]]],
    manifest_pair: tuple[dict, list[str]],
    precomputed_vectors: dict[str, list[float]],
    *,
    now: str,
    company_mode: bool,
) -> tuple[dict, list[str]]:
    counts = {
        "documents_created": 0, "documents_updated": 0, "documents_unchanged": 0,
        "skills_created": 0, "skills_updated": 0, "skills_unchanged": 0,
    }
    vec_purge_ids: list[str] = []
    vec_insert_map: dict[str, list[float]] = {}

    for bucket, item, tags in items:
        outcome, vec_refresh = _upsert_note(
            conn, item=item, tags=tags, now=now, company_mode=company_mode
        )
        counts[f"{bucket}_{outcome}"] += 1
        if vec_refresh:
            if outcome == "updated":
                vec_purge_ids.append(item["id"])
            if item["id"] in precomputed_vectors:
                vec_insert_map[item["id"]] = precomputed_vectors[item["id"]]

    # Tombstone sweep: previously synced notes absent from this snapshot.
    keep_ids = {d["id"] for d in clean["documents"]} | {s["id"] for s in clean["skills"]}
    retracted_ids: list[str] = []
    try:
        for row in conn.execute(
            """SELECT * FROM notes WHERE retracted_at IS NULL
               AND provenance = ? ORDER BY id""", (PROVENANCE,),
        ).fetchall():
            note = _row_dict(row)
            if not note or note.get("id") in keep_ids or note.get("id") == MANIFEST_ID:
                continue
            if "agent-config" not in _parse_tags(note.get("tags")):
                continue
            retracted_ids.append(str(note["id"]))
    except Exception:  # noqa: BLE001
        logger.debug("tombstone sweep scan failed", exc_info=True)
    if retracted_ids:
        placeholders = ",".join("?" for _ in retracted_ids)
        conn.execute(
            f"""UPDATE notes SET retracted_at = ?, retract_reason = 'agent_config_removed',
                   updated_at = ? WHERE id IN ({placeholders})""",
            (now, now, *retracted_ids),
        )
        try:
            conn.execute(
                f"DELETE FROM chunks WHERE note_id IN ({placeholders})",
                tuple(retracted_ids),
            )
        except Exception:  # noqa: BLE001
            logger.debug("chunks purge for retracted notes failed", exc_info=True)
        vec_purge_ids.extend(retracted_ids)
        try:
            conn.execute(
                f"""DELETE FROM links WHERE relation = 'applies_to'
                    AND provenance = 'embedding' AND source_id IN ({placeholders})""",
                tuple(retracted_ids),
            )
        except Exception:  # noqa: BLE001
            logger.debug("stale skill link cleanup failed", exc_info=True)

    manifest_item, manifest_tags = manifest_pair
    m_outcome, m_refresh = _upsert_note(
        conn, item=manifest_item, tags=manifest_tags, now=now, company_mode=company_mode
    )
    if m_refresh:
        if m_outcome == "updated":
            vec_purge_ids.append(MANIFEST_ID)
        if MANIFEST_ID in precomputed_vectors:
            vec_insert_map[MANIFEST_ID] = precomputed_vectors[MANIFEST_ID]

    _replace_vec_rows(conn, vec_purge_ids, vec_insert_map)
    return counts, retracted_ids


def apply_snapshot(
    snapshot: dict,
    *,
    link_skills: bool = True,
    max_links_per_skill: int = 8,
    min_skill_sim: float = 0.50,
    allow_empty: bool = False,
    conn=None,
) -> dict:
    """Idempotently apply a validated, scrubbed snapshot into the vault."""
    from brain.auth_company import company_vault_enabled

    clean = _normalize_and_validate_snapshot(snapshot, allow_empty=allow_empty)
    now = _now_iso()
    company_mode = company_vault_enabled()
    items, _metadata, manifest_pair = _prepare_sync_items(clean, now)

    if conn is not None:
        precomputed_vectors = _precompute_vectors(conn, items, manifest_pair)
        counts, retracted_ids = _apply_writes(
            conn, clean, items, manifest_pair, precomputed_vectors,
            now=now, company_mode=company_mode,
        )
        links_created = 0
        if link_skills:
            plan = _compute_skill_link_plan(
                conn,
                max_links_per_skill=max_links_per_skill,
                min_skill_sim=min_skill_sim,
                company_mode=company_mode,
                precomputed_vectors=precomputed_vectors,
            )
            links_created = _apply_skill_link_plan(conn, plan, now=now)
    else:
        from brain import database as _db

        read_conn = _db.get_connection()
        precomputed_vectors = _precompute_vectors(read_conn, items, manifest_pair)
        with _db.transaction(immediate=True) as owned:
            counts, retracted_ids = _apply_writes(
                owned, clean, items, manifest_pair, precomputed_vectors,
                now=now, company_mode=company_mode,
            )
        links_created = 0
        if link_skills:
            # Compute similarity rankings outside the write lock, then commit links in one short tx.
            plan = _compute_skill_link_plan(
                _db.get_connection(),
                max_links_per_skill=max_links_per_skill,
                min_skill_sim=min_skill_sim,
                company_mode=company_mode,
                precomputed_vectors=precomputed_vectors,
            )
            with _db.transaction(immediate=True) as owned:
                links_created = _apply_skill_link_plan(owned, plan, now=now)

    return {
        "commit_sha": clean.get("commit_sha"),
        "branch": clean.get("branch"),
        "synced_at": now,
        **counts,
        "retracted": len(retracted_ids),
        "skill_links_created": links_created,
    }
