"""URL adapter — fetch + clean HTML to plain text.

Strategy (best-available, no hard failure on missing deps):

  1. Firecrawl — preferred when FIRECRAWL_API_KEY is set. Best quality on
     JS-rendered pages and content extraction. Implemented as a thin POST
     to the Firecrawl REST API; no SDK required.
  2. trafilatura — pure-Python readability extractor. Used when Firecrawl
     isn't configured or returns nothing useful.
  3. readability-lxml + BeautifulSoup — secondary HTML cleanup fallback.
  4. httpx raw text — last resort if extractors are unavailable.

P1 ships steps 1–3 unconditionally; step 4 always works as long as httpx
is installed (it's a base requirement).
"""
from __future__ import annotations

import os
from typing import Any, Iterable, Optional

from .base import AdapterError, ExtractedItem, SourceAdapter, now_iso

_FIRECRAWL_ENDPOINT = "https://api.firecrawl.dev/v2/scrape"
_DEFAULT_TIMEOUT = 30.0
_MAX_CONTENT_BYTES = 2_000_000  # 2MB safety cap for in-memory HTML


def _try_firecrawl(url: str, api_key: str) -> Optional[tuple[str, dict]]:
    """Returns (markdown, metadata) or None if Firecrawl unavailable/failed."""
    try:
        import httpx
    except ImportError:
        return None
    try:
        with httpx.Client(timeout=_DEFAULT_TIMEOUT) as client:
            r = client.post(
                _FIRECRAWL_ENDPOINT,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={"url": url, "formats": ["markdown"]},
            )
            r.raise_for_status()
            data = r.json() or {}
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("success") is False:
        return None
    payload = data.get("data")
    if not isinstance(payload, dict):
        return None
    markdown = payload.get("markdown")
    if not isinstance(markdown, str) or not markdown.strip():
        return None
    meta = payload.get("metadata")
    if not isinstance(meta, dict):
        meta = {}
    raw_title = meta.get("title")
    if isinstance(raw_title, list):
        raw_title = next(
            (item for item in raw_title if isinstance(item, str) and item.strip()),
            "",
        )
    elif not isinstance(raw_title, str):
        raw_title = ""
    return markdown, {
        "extractor": "firecrawl",
        "raw_title": raw_title,
        "page_metadata": {
            k: v
            for k, v in meta.items()
            if isinstance(v, (str, int, float, bool)) and k != "html"
        },
    }


def _try_trafilatura(html: str, url: str) -> Optional[tuple[str, dict]]:
    try:
        import trafilatura
    except ImportError:
        return None
    text = trafilatura.extract(html, url=url, include_comments=False, include_tables=True) or ""
    if not text.strip():
        return None
    title = ""
    try:
        meta = trafilatura.extract_metadata(html)
        if meta is not None:
            title = getattr(meta, "title", "") or ""
    except Exception:
        title = ""
    return text, {"extractor": "trafilatura", "raw_title": title}


def _try_readability(html: str) -> Optional[tuple[str, dict]]:
    try:
        from readability import Document
        from bs4 import BeautifulSoup
    except ImportError:
        return None
    try:
        doc = Document(html)
        cleaned_html = doc.summary(html_partial=True)
        title = (doc.short_title() or "").strip()
    except Exception:
        return None
    text = BeautifulSoup(cleaned_html, "html.parser").get_text("\n", strip=True)
    if not text.strip():
        return None
    return text, {"extractor": "readability", "raw_title": title}


def _fetch_html(url: str) -> tuple[str, dict]:
    try:
        import httpx
    except ImportError as e:
        raise AdapterError("httpx required for URL fetching") from e
    try:
        with httpx.Client(timeout=_DEFAULT_TIMEOUT, follow_redirects=True) as client:
            r = client.get(
                url,
                headers={
                    "User-Agent": "neural-vault-bulk-ingest/1.0 (+https://example.com)"
                },
            )
            r.raise_for_status()
    except Exception as e:
        raise AdapterError(f"HTTP fetch failed for {url}: {e}") from e
    html = r.text
    if len(html.encode("utf-8", errors="ignore")) > _MAX_CONTENT_BYTES:
        html = html[: _MAX_CONTENT_BYTES // 2]
    response_meta = {
        "http_status": r.status_code,
        "content_type": r.headers.get("content-type", ""),
        "final_url": str(r.url),
    }
    return html, response_meta


class URLAdapter(SourceAdapter):
    name = "url"

    def supports(self, source: Any) -> bool:
        return isinstance(source, str) and source.lower().startswith(
            ("http://", "https://")
        )

    def extract(self, source: Any) -> Iterable[ExtractedItem]:
        if not isinstance(source, str) or not self.supports(source):
            raise AdapterError(f"URLAdapter expects an http(s) URL, got {source!r}")

        url = source.strip()
        firecrawl_key = os.environ.get("FIRECRAWL_API_KEY")
        firecrawl_result = None
        if firecrawl_key:
            firecrawl_result = _try_firecrawl(url, firecrawl_key)

        if firecrawl_result is not None:
            content, extractor_meta = firecrawl_result
            response_meta = {"final_url": url}
        else:
            html, response_meta = _fetch_html(url)
            extracted = (
                _try_trafilatura(html, url)
                or _try_readability(html)
            )
            if extracted is None:
                # Last-resort: strip nothing, hand raw HTML to caller. The
                # classifier will likely refuse on confidence < 0.5, which
                # is the right behavior for low-signal content.
                content = html
                extractor_meta = {"extractor": "raw_html", "raw_title": ""}
            else:
                content, extractor_meta = extracted

        metadata = {
            "source_type": "url",
            "source_url": url,
            "extracted_at": now_iso(),
            **response_meta,
            **extractor_meta,
        }
        yield ExtractedItem(content=content, metadata=metadata)
