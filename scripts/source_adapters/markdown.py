"""Markdown / plain-text adapter.

Reads a single .md, .markdown, .txt, or .text file from disk. One file =>
one ExtractedItem. Frontmatter (--- ... ---) is parsed and merged into the
metadata dict; the body is stripped of frontmatter before being returned as
content.
"""
from __future__ import annotations

import os
from typing import Any, Iterable

from .base import AdapterError, ExtractedItem, SourceAdapter, now_iso

_EXTENSIONS = (".md", ".markdown", ".txt", ".text")


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    """Extract YAML frontmatter if present. Tolerates absence."""
    if not text.startswith("---"):
        return {}, text
    try:
        import yaml
    except ImportError:
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    raw = text[3:end].strip()
    body = text[end + 4 :].lstrip("\n")
    try:
        parsed = yaml.safe_load(raw) or {}
        if not isinstance(parsed, dict):
            return {}, text
        return parsed, body
    except yaml.YAMLError:
        return {}, text


def _derive_title(metadata: dict, body: str, path: str) -> str:
    title = metadata.get("title")
    if title:
        return str(title).strip()
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("# "):
            return s[2:].strip()
        if s:
            return s[:80]
    return os.path.basename(path)


class MarkdownAdapter(SourceAdapter):
    name = "markdown"

    def supports(self, source: Any) -> bool:
        if not isinstance(source, str):
            return False
        return source.lower().endswith(_EXTENSIONS)

    def extract(self, source: Any) -> Iterable[ExtractedItem]:
        if not isinstance(source, str):
            raise AdapterError(f"MarkdownAdapter expects a path string, got {type(source).__name__}")
        if not os.path.isfile(source):
            raise AdapterError(f"Not a file: {source}")
        try:
            # utf-8-sig strips a BOM if present so frontmatter and the leading
            # `# Title` line aren't masked by an invisible byte.
            with open(source, "r", encoding="utf-8-sig", errors="replace") as f:
                raw = f.read()
        except OSError as e:
            raise AdapterError(f"Read failed for {source}: {e}") from e

        fm, body = _parse_frontmatter(raw)
        st = os.stat(source)
        metadata = {
            "source_type": "markdown",
            "source_path": os.path.abspath(source),
            "extracted_at": now_iso(),
            "byte_size": st.st_size,
            "mtime": st.st_mtime,
            "raw_title": _derive_title(fm, body, source),
            "frontmatter": fm,
        }
        yield ExtractedItem(content=body, metadata=metadata)
