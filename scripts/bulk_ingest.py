#!/usr/bin/env python3
"""Bulk-feeder CLI for the Neural Vault.

Pipeline per source item:

  1. SourceAdapter extracts (content, metadata)
  2. Normalize + content-hash for dedup
  3. Chunk on markdown headers (fallback: paragraph chunks)
  4. brain.utils.classification.classify(chunk) → primary_tag, hub_id, ...
  5. brain.utils.classification.score_salience(chunk, ..., primary_tag) → strength
  6. INSERT note + chunks + vec_chunks_v2 (or skip if dedup hit)
  7. INSERT manual hub link (relation='derives_from', provenance='manual')
  8. Append per-item record to scripts/run_logs/bulk_<ts>.jsonl

Run modes:
    --folder DIR        walk a directory tree
    --url URL           single URL
    --url-list FILE     newline-separated URL list
    --file FILE         single .md / .pdf
    --dry-run           default ON unless --live is passed; never writes to DB
    --live              required for actual DB writes
    --resume RUN_ID     read previous run log, skip completed items

Examples:
    python scripts/bulk_ingest.py --folder ~/Docs/industry-reports
    python scripts/bulk_ingest.py --folder ~/Docs/industry-reports --live
    python scripts/bulk_ingest.py --url https://example.com/report --live
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from brain.utils.classification import (  # noqa: E402
    ClassificationResult,
    SalienceResult,
    classify,
    score_salience,
)
from source_adapters import (  # noqa: E402
    ExtractedItem,
    FolderAdapter,
    MarkdownAdapter,
    PDFAdapter,
    RSSAdapter,
    SourceAdapter,
    URLAdapter,
    adapter_for_path,
)

LOG = logging.getLogger("bulk_ingest")
LOGS_DIR = REPO_ROOT / "scripts" / "run_logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_RELATION = "derives_from"
DEFAULT_HUB_LINK_STRENGTH = 0.7
MIN_CHUNK_CHARS = 200
MAX_CHUNK_CHARS = 2500


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

_HEADER_RE = re.compile(r"(?m)^(#{1,3})\s+(.+?)\s*$")


def chunk_content(content: str) -> List[Dict[str, str]]:
    """Header-aware split with paragraph fallback. Each chunk has title+text.

    A chunk is kept only when its body has ≥ MIN_CHUNK_CHARS of real text;
    very long chunks are recursively split on paragraph breaks at the
    MAX_CHUNK_CHARS boundary.
    """
    chunks: List[Dict[str, str]] = []
    if not content or not content.strip():
        return chunks

    matches = list(_HEADER_RE.finditer(content))
    if matches:
        spans: List[tuple[str, int, int]] = []
        for i, m in enumerate(matches):
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
            title = m.group(2).strip()
            spans.append((title, start, end))
        for title, start, end in spans:
            body = content[start:end].strip()
            chunks.extend(_split_long(title or "Section", body))
        head = content[: matches[0].start()].strip()
        if len(head) >= MIN_CHUNK_CHARS:
            intro_chunks = _split_long("Intro", head)
            chunks = intro_chunks + chunks
    else:
        # No headers — fall back to one chunk per paragraph cluster.
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", content) if p.strip()]
        if not paragraphs:
            return chunks
        buf: list[str] = []
        buf_len = 0
        for p in paragraphs:
            if buf_len + len(p) > MAX_CHUNK_CHARS and buf:
                chunks.append({"title": _derive_title(buf[0]), "text": "\n\n".join(buf)})
                buf, buf_len = [], 0
            buf.append(p)
            buf_len += len(p) + 2
        if buf:
            chunks.append({"title": _derive_title(buf[0]), "text": "\n\n".join(buf)})

    return [c for c in chunks if len(c["text"]) >= MIN_CHUNK_CHARS]


def _split_long(title: str, body: str) -> List[Dict[str, str]]:
    if len(body) <= MAX_CHUNK_CHARS:
        return [{"title": title, "text": body}] if body else []
    out: List[Dict[str, str]] = []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    buf: list[str] = []
    buf_len = 0
    part_idx = 1
    for p in paragraphs:
        if buf_len + len(p) > MAX_CHUNK_CHARS and buf:
            out.append({"title": f"{title} (part {part_idx})", "text": "\n\n".join(buf)})
            part_idx += 1
            buf, buf_len = [], 0
        buf.append(p)
        buf_len += len(p) + 2
    if buf:
        suffix = f" (part {part_idx})" if out else ""
        out.append({"title": f"{title}{suffix}", "text": "\n\n".join(buf)})
    return out


def _derive_title(text: str) -> str:
    line = text.strip().splitlines()[0]
    return line[:80].rstrip(".:! ")


# ---------------------------------------------------------------------------
# Dedup
# ---------------------------------------------------------------------------


def content_hash(text: str) -> str:
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def slugify(text: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", text.lower())
    slug = re.sub(r"[-\s]+", "_", slug).strip("_")[:80]
    return slug or "note"


def exists_by_id(conn, note_id: str) -> bool:
    cur = conn.execute("SELECT 1 FROM notes WHERE id = ?", (note_id,))
    return cur.fetchone() is not None


# NOTE: cross-run dedup against legacy notes (predating this pipeline) is a
# known P1 gap — the `notes` table has no queryable content_hash column. The
# 8-char hash suffix on the note_id is sufficient for this pipeline's own
# notes to round-trip dedup; legacy-corpus dedup is part of P3 backfill.
HASH_SUFFIX_LEN = 8


# ---------------------------------------------------------------------------
# DB write
# ---------------------------------------------------------------------------


def write_note(
    *,
    note_id: str,
    title: str,
    body: str,
    primary_tag: str,
    secondary_tags: List[str],
    hub_id: Optional[str],
    strength: float,
    decay_factor: float,
    run_id: str,
    source_url: Optional[str],
) -> None:
    """Insert note + chunks + embedding + optional hub link, atomically.

    Note: `decay_factor` belongs to the note (Sonnet salience output). The
    hub link's edge decay is left at the schema default (1.0) — edge decay
    and note decay are distinct concepts that tier_worker handles separately.
    """
    from brain.database import transaction
    from brain.utils.embeddings import build_embed_text, embed

    now = datetime.now(timezone.utc).isoformat()
    all_tags = [primary_tag] + [t for t in secondary_tags if t != primary_tag]
    # VX2b: synchronous tool writer — a malformed expiry RAISES before
    # any persistence (the caller at process_extracted_item catches it
    # and reports written=False). No note, chunk, or vector is stored.
    from brain.valid_until_backfill import resolve_writer_expiry

    valid_until = resolve_writer_expiry(None, all_tags)
    embedding = embed(build_embed_text(title, body))
    category = primary_tag.split(":", 1)[0]

    with transaction() as conn:
        conn.execute(
            """INSERT INTO notes
                 (id, title, category, body, tags, strength, created_at, updated_at, valid_until)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (note_id, title, category, body, json.dumps(all_tags), strength, now, now, valid_until),
        )
        from brain.rights import decide_rights, stamp_rights

        stamp_rights(
            conn,
            note_id,
            decide_rights(
                staff_own_text=False,
                source_url=source_url,
                imported=True,
                body=body,
            ),
        )
        conn.execute(
            "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
            (note_id, title, body, json.dumps(all_tags)),
        )
        conn.execute(
            "INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)",
            (note_id, json.dumps(embedding)),
        )
        if hub_id:
            conn.execute(
                """INSERT OR IGNORE INTO links
                     (source_id, target_id, relation,
                      base_strength, effective_strength,
                      provenance, evidence_json, created_at, created_by_run_id)
                   VALUES (?, ?, ?, ?, ?, 'manual', ?, ?, ?)""",
                (
                    note_id,
                    hub_id,
                    DEFAULT_RELATION,
                    DEFAULT_HUB_LINK_STRENGTH,
                    DEFAULT_HUB_LINK_STRENGTH,
                    json.dumps(
                        {
                            "kind": "bulk_hub_link",
                            "primary_tag": primary_tag,
                            "source_url": source_url,
                        }
                    ),
                    now,
                    run_id,
                ),
            )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ItemDecision:
    """Per-chunk outcome recorded in the run log."""

    chunk_title: str
    note_id: str
    primary_tag: Optional[str]
    secondary_tags: List[str]
    hub_id: Optional[str]
    confidence: float
    strength: float
    decay_factor: float
    rationale: str
    written: bool
    skipped_reason: Optional[str]
    source_path: Optional[str]
    source_url: Optional[str]
    # Full sha256 of normalized body. Required for resume — note_id only
    # carries the first 8 chars and that prefix is not a stable join key.
    content_hash: str = ""


class _NullContext:
    """Context manager that yields None — used so the spool-file `with` block
    can be conditionally a no-op without restructuring the surrounding code."""
    def __enter__(self): return None
    def __exit__(self, *a): return False


def process_extracted_item(
    item: ExtractedItem,
    *,
    run_id: str,
    live: bool,
    completed_hashes: set[str],
    extract_only_spool: Optional[Any] = None,
) -> List[ItemDecision]:
    decisions: List[ItemDecision] = []
    source_url = item.metadata.get("source_url")
    source_path = item.metadata.get("source_path")

    err = item.metadata.get("error")
    if err:
        # Adapter could not extract this source. Emit a decision so the run
        # log has a record and totals route it to `errors` instead of silently
        # dropping it via the prior LOG.warning-only path.
        LOG.warning("adapter error: %s — %s", source_path or source_url, err)
        decisions.append(
            ItemDecision(
                chunk_title=source_path or source_url or "<adapter error>",
                note_id="", primary_tag=None, secondary_tags=[], hub_id=None,
                confidence=0.0, strength=0.0, decay_factor=1.0,
                rationale=f"adapter_error: {err}",
                written=False, skipped_reason="adapter_error",
                source_path=source_path, source_url=source_url,
                content_hash="",
            )
        )
        return decisions

    if not item.content or not item.content.strip():
        return decisions

    chunks = chunk_content(item.content)
    if not chunks:
        LOG.info("no chunks for %s (content too short)", source_path or source_url)
        return decisions

    for chunk in chunks:
        title = chunk["title"]
        body = chunk["text"]
        h = content_hash(body)

        if h in completed_hashes:
            decisions.append(
                ItemDecision(
                    chunk_title=title, note_id="", primary_tag=None, secondary_tags=[],
                    hub_id=None, confidence=0.0, strength=0.0, decay_factor=1.0,
                    rationale="resumed-skip: hash seen in prior run",
                    written=False, skipped_reason="resume_hash",
                    source_path=source_path, source_url=source_url,
                    content_hash=h,
                )
            )
            continue

        # --extract-only short-circuit: write the chunk to a spool JSONL and
        # skip classification entirely. Used to decouple expensive (Sonnet)
        # classification from cheap extraction so the classifier can run on
        # a different machine / model / quota tier.
        if extract_only_spool is not None:
            spool_row = {
                "content_hash": h,
                "title": title,
                "body": body,
                "source_url": source_url,
                "source_path": source_path,
                "source_type": item.metadata.get("source_type"),
                "raw_title": item.metadata.get("raw_title"),
                "metadata": {k: v for k, v in item.metadata.items()
                             if k not in {"source_url", "source_path", "source_type", "raw_title"}},
                "extracted_at": item.metadata.get("extracted_at"),
            }
            extract_only_spool.write(json.dumps(spool_row, ensure_ascii=False) + "\n")
            extract_only_spool.flush()
            completed_hashes.add(h)  # in-memory dedup for the rest of this run
            decisions.append(
                ItemDecision(
                    chunk_title=title, note_id="", primary_tag=None, secondary_tags=[],
                    hub_id=None, confidence=0.0, strength=0.0, decay_factor=1.0,
                    rationale="extract-only: spooled for off-host classification",
                    written=False, skipped_reason="extract_only",
                    source_path=source_path, source_url=source_url,
                    content_hash=h,
                )
            )
            continue

        try:
            cls: ClassificationResult = classify(
                body,
                metadata={
                    "source_type": item.metadata.get("source_type"),
                    "source_url": source_url,
                    "raw_title": item.metadata.get("raw_title"),
                },
            )
        except Exception as e:
            LOG.exception("classify failed for chunk in %s", source_path or source_url)
            decisions.append(
                ItemDecision(
                    chunk_title=title, note_id="", primary_tag=None, secondary_tags=[],
                    hub_id=None, confidence=0.0, strength=0.0, decay_factor=1.0,
                    rationale=f"classify_error: {type(e).__name__}: {e}",
                    written=False, skipped_reason="classify_error",
                    source_path=source_path, source_url=source_url,
                    content_hash=h,
                )
            )
            continue

        if cls.confidence < 0.5 or not cls.primary_tag:
            decisions.append(
                ItemDecision(
                    chunk_title=title, note_id="", primary_tag=cls.primary_tag,
                    secondary_tags=cls.secondary_tags, hub_id=cls.hub_id,
                    confidence=cls.confidence, strength=0.0, decay_factor=1.0,
                    rationale=cls.rationale or "low confidence",
                    written=False, skipped_reason="low_confidence",
                    source_path=source_path, source_url=source_url,
                    content_hash=h,
                )
            )
            continue

        try:
            sal: SalienceResult = score_salience(body, item.metadata, cls.primary_tag)
        except Exception as e:
            LOG.exception("salience failed for chunk in %s", source_path or source_url)
            decisions.append(
                ItemDecision(
                    chunk_title=title, note_id="", primary_tag=cls.primary_tag,
                    secondary_tags=cls.secondary_tags, hub_id=cls.hub_id,
                    confidence=cls.confidence, strength=0.0, decay_factor=1.0,
                    rationale=f"salience_error: {type(e).__name__}: {e}",
                    written=False, skipped_reason="salience_error",
                    source_path=source_path, source_url=source_url,
                    content_hash=h,
                )
            )
            continue

        note_id = f"{slugify(title)}_{h[:HASH_SUFFIX_LEN]}"

        if live:
            from brain.database import get_connection

            with get_connection() as conn:
                if exists_by_id(conn, note_id):
                    decisions.append(
                        ItemDecision(
                            chunk_title=title, note_id=note_id, primary_tag=cls.primary_tag,
                            secondary_tags=cls.secondary_tags, hub_id=cls.hub_id,
                            confidence=cls.confidence, strength=sal.strength,
                            decay_factor=sal.decay_factor,
                            rationale=cls.rationale,
                            written=False, skipped_reason="dedup_id",
                            source_path=source_path, source_url=source_url,
                            content_hash=h,
                        )
                    )
                    continue

        if live:
            try:
                write_note(
                    note_id=note_id,
                    title=title,
                    body=body,
                    primary_tag=cls.primary_tag,
                    secondary_tags=cls.secondary_tags,
                    hub_id=cls.hub_id,
                    strength=sal.strength,
                    decay_factor=sal.decay_factor,
                    run_id=run_id,
                    source_url=source_url,
                )
                written = True
                skipped = None
            except Exception as e:
                LOG.exception("write failed for %s", note_id)
                written = False
                skipped = f"write_error: {e}"
        else:
            written = False
            skipped = "dry_run"

        decisions.append(
            ItemDecision(
                chunk_title=title, note_id=note_id, primary_tag=cls.primary_tag,
                secondary_tags=cls.secondary_tags, hub_id=cls.hub_id,
                confidence=cls.confidence, strength=sal.strength,
                decay_factor=sal.decay_factor, rationale=sal.rationale or cls.rationale,
                written=written, skipped_reason=skipped,
                source_path=source_path, source_url=source_url,
                content_hash=h,
            )
        )

    return decisions


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _adapter_error_item(
    *,
    source_type: str,
    error: str,
    source_path: Optional[str] = None,
    source_url: Optional[str] = None,
) -> ExtractedItem:
    """Build an error-marker ExtractedItem. Mirrors the per-file pattern
    FolderAdapter uses so the main loop sees one item per source no matter
    what — process_extracted_item routes these to the run-log JSONL.
    """
    return ExtractedItem(
        content="",
        metadata={
            "source_type": "error",
            "source_path": source_path,
            "source_url": source_url,
            "original_source_type": source_type,
            "error": error,
        },
    )


def _iter_items(args: argparse.Namespace) -> Iterable[ExtractedItem]:
    if args.folder:
        try:
            yield from FolderAdapter().extract(args.folder)
        except Exception as e:
            LOG.exception("FolderAdapter failed on %s", args.folder)
            yield _adapter_error_item(
                source_type="folder", source_path=args.folder,
                error=f"{type(e).__name__}: {e}",
            )
    if args.file:
        try:
            adapter = adapter_for_path(args.file)
            yield from adapter.extract(args.file)
        except Exception as e:
            LOG.exception("file adapter failed on %s", args.file)
            yield _adapter_error_item(
                source_type="file", source_path=args.file,
                error=f"{type(e).__name__}: {e}",
            )
    if args.url:
        try:
            yield from URLAdapter().extract(args.url)
        except Exception as e:
            LOG.exception("URLAdapter failed on %s", args.url)
            yield _adapter_error_item(
                source_type="url", source_url=args.url,
                error=f"{type(e).__name__}: {e}",
            )
    if args.url_list:
        for line in Path(args.url_list).read_text(encoding="utf-8").splitlines():
            url = line.strip()
            if not url or url.startswith("#"):
                continue
            try:
                yield from URLAdapter().extract(url)
            except Exception as e:
                LOG.warning("URL %s skipped: %s", url, e)
                yield _adapter_error_item(
                    source_type="url", source_url=url,
                    error=f"{type(e).__name__}: {e}",
                )
    if args.rss:
        try:
            yield from RSSAdapter().extract(args.rss)
        except Exception as e:
            LOG.exception("RSSAdapter failed on %s", args.rss)
            yield _adapter_error_item(
                source_type="rss", source_url=args.rss,
                error=f"{type(e).__name__}: {e}",
            )
    if args.rss_list:
        rss_adapter = RSSAdapter()  # share state file across feeds in this run
        for line in Path(args.rss_list).read_text(encoding="utf-8").splitlines():
            url = line.strip()
            if not url or url.startswith("#"):
                continue
            try:
                yield from rss_adapter.extract(url)
            except Exception as e:
                LOG.warning("RSS %s skipped: %s", url, e)
                yield _adapter_error_item(
                    source_type="rss", source_url=url,
                    error=f"{type(e).__name__}: {e}",
                )


def _load_completed_hashes(resume_run_id: str, retry_low_confidence: bool = False) -> set[str]:
    """Read a prior run log and return the set of full content hashes whose
    processing has reached a terminal state (written, dedup, or low-conf).

    Reads the `content_hash` field added to ItemDecision; older logs that
    pre-date that field are skipped silently and their items will be
    reprocessed — acceptable since the in-DB dedup-by-id will catch repeats
    of anything that actually wrote successfully.

    `retry_low_confidence=True` drops low_confidence from the terminal set
    so those chunks get re-processed on the next run. Useful after fixing
    a taxonomy gap or a transient classifier outage.
    """
    completed: set[str] = set()
    low_conf_hashes: set[str] = set()
    candidate = LOGS_DIR / f"bulk_{resume_run_id}.jsonl"
    if not candidate.exists():
        LOG.warning("resume log %s not found; starting fresh", candidate)
        return completed
    terminal = {"dedup_id", "low_confidence", "resume_hash"}
    with candidate.open() as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            h = rec.get("content_hash")
            if not h:
                continue
            if rec.get("skipped_reason") == "low_confidence":
                low_conf_hashes.add(h)
            if rec.get("written") or rec.get("skipped_reason") in terminal:
                completed.add(h)
    if retry_low_confidence:
        # A hash may appear with both `low_confidence` (first encounter) AND
        # `resume_hash` (subsequent encounters inside the same prior run, once
        # the in-memory dedup picked it up). Just dropping `low_confidence`
        # from the terminal set above isn't enough — the resume_hash row would
        # still seed `completed`. Explicitly subtract every hash that was ever
        # low_confidence, but never subtract a hash that also wrote
        # successfully (those stay in completed via the `written=True` check
        # which we keep regardless).
        wrote_hashes = set()
        with candidate.open() as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                h = rec.get("content_hash")
                if h and rec.get("written"):
                    wrote_hashes.add(h)
        retry_set = low_conf_hashes - wrote_hashes
        completed -= retry_set
        LOG.info("retry-low-confidence: re-opening %d hashes (had %d low_conf, %d also wrote)",
                 len(retry_set), len(low_conf_hashes), len(low_conf_hashes & wrote_hashes))
    return completed


def main() -> int:
    parser = argparse.ArgumentParser(description="Neural Vault bulk feeder")
    grp = parser.add_argument_group("sources")
    grp.add_argument("--folder", help="walk a directory tree")
    grp.add_argument("--file", help="single file (.md/.pdf)")
    grp.add_argument("--url", help="single http(s) URL")
    grp.add_argument("--url-list", help="newline-separated URL list")
    grp.add_argument("--rss", help="single RSS/Atom feed URL")
    grp.add_argument("--rss-list", help="newline-separated RSS feed list")

    parser.add_argument("--live", action="store_true",
                        help="actually write to the vault DB (default: dry-run)")
    parser.add_argument("--resume", help="resume a prior run by id (e.g. 1715539200)")
    parser.add_argument("--extract-only",
                        help="extract + chunk only; write each chunk to the given JSONL spool "
                             "and skip classification entirely. Used to decouple extraction "
                             "(cheap, runs on VPS) from classification (expensive, can run on "
                             "another machine via Codex / OpenAI API). Incompatible with --live.")
    parser.add_argument("--retry-low-confidence", action="store_true",
                        help="when used with --resume, drop low_confidence from the terminal "
                             "set so chunks that previously failed classification (transient "
                             "claude errors, invalid taxonomy tags now allowed, etc.) get "
                             "re-processed. dedup_id and resume_hash stay terminal so "
                             "successful writes are not redone.")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    if args.extract_only and args.live:
        parser.error("--extract-only and --live are mutually exclusive (extract-only never writes to DB)")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    )

    if not any([args.folder, args.file, args.url, args.url_list, args.rss, args.rss_list]):
        parser.error("provide at least one of --folder / --file / --url / --url-list / --rss / --rss-list")

    if args.retry_low_confidence and not args.resume:
        parser.error("--retry-low-confidence requires --resume (it filters a prior run log)")

    run_id = args.resume or f"{int(time.time())}"
    log_path = LOGS_DIR / f"bulk_{run_id}.jsonl"
    completed_hashes = _load_completed_hashes(args.resume, args.retry_low_confidence) if args.resume else set()

    # Extract-only mode: dedup against the existing spool so reruns skip
    # already-spooled chunks. The spool itself is the dedup state, no
    # external run log dependency.
    if args.extract_only:
        spool_path = Path(args.extract_only)
        spool_path.parent.mkdir(parents=True, exist_ok=True)
        if spool_path.exists():
            with spool_path.open("r", encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    h = rec.get("content_hash")
                    if h:
                        completed_hashes.add(h)
            LOG.info("extract-only resume: %d hashes already in %s", len(completed_hashes), spool_path)

    mode = "EXTRACT-ONLY" if args.extract_only else ("LIVE" if args.live else "DRY-RUN")
    LOG.info("bulk_ingest start | run_id=%s | mode=%s | log=%s", run_id, mode, log_path)

    totals = {"chunks": 0, "written": 0, "skipped_low_conf": 0,
              "skipped_dedup": 0, "skipped_dry": 0, "errors": 0}

    spool_ctx = (Path(args.extract_only).open("a", encoding="utf-8")
                 if args.extract_only else _NullContext())

    with log_path.open("a", encoding="utf-8") as logf, spool_ctx as spool_fh:
        for item in _iter_items(args):
            try:
                decisions = process_extracted_item(
                    item,
                    run_id=f"bulk_{run_id}",
                    live=args.live,
                    completed_hashes=completed_hashes,
                    extract_only_spool=spool_fh if args.extract_only else None,
                )
            except Exception as e:
                LOG.exception("pipeline error on item %s", item.metadata.get("source_path") or item.metadata.get("source_url"))
                logf.write(json.dumps({
                    "kind": "item_error",
                    "source_path": item.metadata.get("source_path"),
                    "source_url": item.metadata.get("source_url"),
                    "error": str(e),
                }) + "\n")
                totals["errors"] += 1
                continue

            for d in decisions:
                totals["chunks"] += 1
                if d.written:
                    totals["written"] += 1
                elif d.skipped_reason == "low_confidence":
                    totals["skipped_low_conf"] += 1
                elif d.skipped_reason in {"dedup_id", "resume_hash"}:
                    totals["skipped_dedup"] += 1
                elif d.skipped_reason == "dry_run":
                    totals["skipped_dry"] += 1
                else:
                    totals["errors"] += 1
                logf.write(json.dumps(dataclasses.asdict(d)) + "\n")
                logf.flush()
                LOG.info(
                    "%s%s | tag=%s | conf=%.2f | strength=%.1f | hub=%s",
                    "✓ " if d.written else "· ",
                    d.note_id or d.chunk_title[:50],
                    d.primary_tag or "—",
                    d.confidence,
                    d.strength,
                    d.hub_id or "—",
                )

    LOG.info("bulk_ingest done | %s", json.dumps(totals))
    print(json.dumps({"run_id": run_id, "mode": mode, "log": str(log_path), **totals}, indent=2))
    return 0 if totals["errors"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
