"""Source adapters for the bulk ingestion pipeline.

Each adapter implements the SourceAdapter interface and emits ExtractedItem
records for the bulk_ingest CLI to classify, salience-score, and write to the
vault DB. P1 ships: folder, markdown, pdf, url. P5 will add: rss, gmail,
drive, slack — by implementing the same interface without changes to
bulk_ingest.
"""
from .base import ExtractedItem, SourceAdapter, AdapterError
from .folder import FolderAdapter
from .markdown import MarkdownAdapter
from .pdf import PDFAdapter
from .rss import RSSAdapter
from .url import URLAdapter

__all__ = [
    "ExtractedItem",
    "SourceAdapter",
    "AdapterError",
    "FolderAdapter",
    "MarkdownAdapter",
    "PDFAdapter",
    "RSSAdapter",
    "URLAdapter",
    "adapter_for_path",
]


def adapter_for_path(path: str) -> SourceAdapter:
    """Pick the right adapter for a single filesystem path.

    Folders → FolderAdapter (recursive); .pdf → PDFAdapter; everything else
    treated as text/markdown. URLs are not paths — call URLAdapter directly.
    """
    import os

    if os.path.isdir(path):
        return FolderAdapter()
    if path.lower().endswith(".pdf"):
        return PDFAdapter()
    return MarkdownAdapter()
