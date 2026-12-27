"""RSS / Atom feed adapter.

Yields one ExtractedItem per <item>/<entry>. Uses feedparser for parsing
(handles RSS 2.0, Atom, RDF). Supports conditional GET via per-feed
etag/last-modified state persisted in a JSON sidecar.

Design constraints:
- Idempotent on re-poll: feeds re-publishing the same entries should NOT
  produce duplicate ExtractedItems. We track the top-N entry ids seen per
  feed and skip already-seen.
- 304 short-circuit: when the server says Not Modified, yield nothing
  without invoking the classifier. Steady-state cost approaches zero.
- Adapter is a pure extractor — no DB writes, no classifier calls.
- Per-feed failures raise AdapterError so the caller (_iter_items) wraps
  them as adapter-error items via the existing pattern in bulk_ingest.py.

State file: scripts/run_logs/feed_state.json
Format:
  {
    "https://example.com/feed.xml": {
      "etag": "\"abc123\"",
      "modified": "Mon, 13 May 2026 12:00:00 GMT",
      "seen_ids": ["entry-id-1", "entry-id-2", ...],   # bounded to STATE_KEEP_IDS
      "last_polled": 1715539200
    },
    ...
  }
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from .base import AdapterError, ExtractedItem, SourceAdapter, now_iso

LOG = logging.getLogger("rss_adapter")

# Hard cap on entries extracted per single poll. Defends against pathological
# feeds that publish hundreds of items in one shot (would burn classifier
# quota on a single run). Owner can raise this if a feed legitimately needs it.
MAX_ENTRIES_PER_POLL = 25

# Cap on entry ids retained per feed. Must comfortably exceed MAX_ENTRIES_PER_POLL
# times the burst-recovery depth (we hold onto enough history that a feed
# yielding MAX_ENTRIES_PER_POLL × 8 stable entries does not roll prior ids out
# and replay them). 200 covers feeds up to ~8 polls deep of held bursts.
STATE_KEEP_IDS = 200

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_STATE_PATH = _REPO_ROOT / "scripts" / "run_logs" / "feed_state.json"


def _strip_html(html_or_text: str) -> str:
    """Best-effort HTML → plain text. feedparser already strips most markup
    from summaries, but content[].value is often raw HTML."""
    if not html_or_text:
        return ""
    if "<" not in html_or_text:
        return html_or_text
    try:
        from bs4 import BeautifulSoup  # type: ignore
        soup = BeautifulSoup(html_or_text, "html.parser")
        return soup.get_text(separator="\n", strip=True)
    except ImportError:
        import re
        return re.sub(r"<[^>]+>", "", html_or_text)


def _entry_content(entry: dict) -> str:
    """Extract the best-available text body from a feedparser entry."""
    content_list = entry.get("content") or []
    if content_list:
        body = content_list[0].get("value") or ""
        if body.strip():
            return _strip_html(body)
    summary = entry.get("summary") or entry.get("description") or ""
    return _strip_html(summary)


def _entry_id(entry: dict, fallback_link: str) -> str:
    """Stable id for dedup. Prefer entry.id (Atom/RSS guid), fall back to link."""
    return entry.get("id") or entry.get("guid") or fallback_link


class RSSAdapter(SourceAdapter):
    name = "rss"

    def __init__(self, state_path: Optional[Path] = None) -> None:
        self.state_path = Path(state_path) if state_path else DEFAULT_STATE_PATH
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.state_path.with_suffix(".json.lock")

    # ----- state I/O ---------------------------------------------------

    @contextmanager
    def _state_lock(self) -> Iterator[None]:
        # fcntl.flock blocks until acquired. Use a sibling lock file so the
        # state file itself can be replaced atomically without disturbing the
        # lock holder. Per-process flock semantics: two processes contend
        # correctly; threads in one process do not (fine — adapter runs once
        # per process via bulk_ingest).
        with self._lock_path.open("a") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _load_state(self) -> dict:
        if not self.state_path.exists():
            return {}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            LOG.warning("feed_state.json unreadable (%s); starting fresh", e)
            return {}

    def _save_state(self, state: dict) -> None:
        # Per-process unique tmp path avoids collisions when multiple bulk_ingest
        # processes share the same state file directory.
        tmp = self.state_path.with_suffix(f".json.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True))
        tmp.replace(self.state_path)

    # ----- public API --------------------------------------------------

    def supports(self, source: Any) -> bool:
        return isinstance(source, str) and source.lower().startswith(
            ("http://", "https://")
        )

    def extract(self, source: Any) -> Iterable[ExtractedItem]:
        if not isinstance(source, str) or not self.supports(source):
            raise AdapterError(f"RSSAdapter expects an http(s) URL, got {source!r}")
        try:
            import feedparser  # type: ignore
        except ImportError as e:
            raise AdapterError("feedparser not installed; pip install feedparser") from e

        url = source.strip()
        with self._state_lock():
            state = self._load_state()
            prior = state.get(url) or {}
            etag = prior.get("etag")
            modified = prior.get("modified")
            seen_ids = list(prior.get("seen_ids") or [])

        # feedparser handles etag/modified as kwargs; passing them produces a
        # conditional GET. On 304, parsed.status == 304 and parsed.entries is
        # typically empty.
        parsed = feedparser.parse(url, etag=etag, modified=modified)

        # feedparser sets `bozo` on parse errors. If we got a hard failure
        # (no entries AND a bozo exception), raise so the caller emits an
        # adapter-error item. A bozo with entries (common for sloppy feeds)
        # is fine — extract what's there.
        bozo_exc = parsed.get("bozo_exception") if parsed.get("bozo") else None
        if bozo_exc and not parsed.get("entries"):
            raise AdapterError(f"feed parse failed for {url}: {bozo_exc}")

        status = parsed.get("status") or 0
        if status == 304:
            LOG.info("RSS 304 not-modified: %s (no new entries)", url)
            with self._state_lock():
                state = self._load_state()
                # Touch last_polled but preserve etag/modified/seen_ids.
                state[url] = {
                    "etag": etag,
                    "modified": modified,
                    "seen_ids": seen_ids,
                    "last_polled": int(_unix_now()),
                }
                self._save_state(state)
            return

        feed_meta = parsed.get("feed") or {}
        feed_title = feed_meta.get("title") or ""

        new_seen: list[str] = []
        yielded = 0
        cap_hit = False

        for entry in parsed.get("entries") or []:
            link = entry.get("link") or ""
            entry_id = _entry_id(entry, link)
            if not entry_id:
                continue
            if entry_id in seen_ids:
                continue
            content = _entry_content(entry)
            if not content.strip():
                # Skip empty bodies but do NOT mark them seen — if the entry
                # gains content later, we want to pick it up. Empty entries
                # are cheap to re-check (no classifier call).
                continue

            metadata = {
                "source_type": "rss",
                "source_url": link,
                "feed_url": url,
                "feed_title": feed_title,
                "raw_title": entry.get("title") or "",
                "published": entry.get("published") or entry.get("updated") or "",
                "rss_entry_id": entry_id,
                "extracted_at": now_iso(),
            }
            yield ExtractedItem(content=content, metadata=metadata)
            new_seen.append(entry_id)
            yielded += 1
            if yielded >= MAX_ENTRIES_PER_POLL:
                LOG.info(
                    "RSS poll cap hit (%d) for %s — remaining entries deferred to next poll",
                    MAX_ENTRIES_PER_POLL, url,
                )
                cap_hit = True
                break

        # Update state. Keep newly-seen ids first (FIFO truncation favors recency).
        # When the poll cap was hit, preserve the prior etag/modified so the
        # next poll re-fetches with stale validators and picks up the deferred
        # entries. Advancing validators would cause a 304 and orphan them.
        with self._state_lock():
            state = self._load_state()
            seen_ids_now = list((state.get(url) or {}).get("seen_ids") or seen_ids)
            combined = (new_seen + seen_ids_now)[:STATE_KEEP_IDS]
            if cap_hit:
                new_etag = etag
                new_modified = modified
            else:
                new_etag = parsed.get("etag") or etag
                new_modified = parsed.get("modified") or modified
            state[url] = {
                "etag": new_etag,
                "modified": new_modified,
                "seen_ids": combined,
                "last_polled": int(_unix_now()),
            }
            self._save_state(state)
        LOG.info("RSS %s: yielded %d new entries (status=%s)", url, yielded, status or "?")


def _unix_now() -> float:
    import time
    return time.time()
