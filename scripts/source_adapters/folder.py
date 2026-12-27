"""Folder adapter — walk a directory tree and dispatch per file.

The folder adapter is a *dispatcher*: it walks the tree, picks an adapter
for each file by extension, and yields items from each per-file adapter.
Errors from individual files are caught and re-raised as AdapterError with
the path attached, so bulk_ingest can log + continue.

Skips:
  - hidden files / dirs (leading dot)
  - common VCS dirs: .git, .hg, .svn
  - common dependency dirs: node_modules, .venv, __pycache__
  - empty files
  - files larger than `max_bytes` (default 25MB; PDFs > this are usually
    scanned, not text — caller can override)
"""
from __future__ import annotations

import os
from typing import Any, Iterable, Optional

from .base import AdapterError, ExtractedItem, SourceAdapter
from .markdown import MarkdownAdapter, _EXTENSIONS as _MD_EXTENSIONS
from .pdf import PDFAdapter

_SKIP_DIR_NAMES = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "dist",
    "build",
}


class FolderAdapter(SourceAdapter):
    name = "folder"

    def __init__(
        self,
        max_bytes: int = 25 * 1024 * 1024,
        follow_symlinks: bool = False,
        include_hidden: bool = False,
    ) -> None:
        self.max_bytes = max_bytes
        self.follow_symlinks = follow_symlinks
        self.include_hidden = include_hidden
        self._md = MarkdownAdapter()
        self._pdf = PDFAdapter()

    def supports(self, source: Any) -> bool:
        return isinstance(source, str) and os.path.isdir(source)

    def _pick_adapter(self, path: str) -> Optional[SourceAdapter]:
        lower = path.lower()
        if lower.endswith(".pdf"):
            return self._pdf
        if lower.endswith(_MD_EXTENSIONS):
            return self._md
        return None  # silently skip unsupported file types

    def extract(self, source: Any) -> Iterable[ExtractedItem]:
        if not isinstance(source, str) or not os.path.isdir(source):
            raise AdapterError(f"FolderAdapter expects a directory path, got {source!r}")

        root = os.path.abspath(source)
        for dirpath, dirnames, filenames in os.walk(root, followlinks=self.follow_symlinks):
            # Prune in-place so os.walk skips these subtrees.
            dirnames[:] = [
                d
                for d in dirnames
                if d not in _SKIP_DIR_NAMES
                and (self.include_hidden or not d.startswith("."))
            ]

            for name in sorted(filenames):
                if not self.include_hidden and name.startswith("."):
                    continue
                full = os.path.join(dirpath, name)
                if not os.path.isfile(full):
                    continue
                try:
                    size = os.path.getsize(full)
                except OSError:
                    continue
                if size == 0 or size > self.max_bytes:
                    continue
                adapter = self._pick_adapter(full)
                if adapter is None:
                    continue
                try:
                    for item in adapter.extract(full):
                        item.metadata.setdefault("folder_root", root)
                        yield item
                except AdapterError as e:
                    # Surface per-file errors as a single empty item with an
                    # error marker — bulk_ingest will route to the error log
                    # instead of refetching.
                    yield ExtractedItem(
                        content="",
                        metadata={
                            "source_type": "error",
                            "source_path": full,
                            "folder_root": root,
                            "error": str(e),
                            "via_adapter": adapter.name,
                        },
                    )
