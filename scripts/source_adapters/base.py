"""SourceAdapter ABC + shared dataclasses.

An adapter takes a source reference (a path, a URL, a config dict) and emits
zero-or-more `ExtractedItem` records. Each item is a self-contained unit of
extracted content + provenance metadata that the bulk_ingest pipeline will
classify, salience-score, and persist.

Design constraints:
- Adapters are *pure extractors*. They never write to the vault DB.
- Adapters yield items lazily — bulk_ingest may stream millions of files.
- Errors per-item must be raised as AdapterError and caught by the caller;
  one bad PDF should not abort a 10,000-file folder run.
- Metadata is free-form but adapters SHOULD populate: source_url (if any),
  source_path (if from disk), source_type, extracted_at (ISO timestamp),
  mime, byte_size, raw_title (best-effort title from the source).
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable


class AdapterError(Exception):
    """Raised when an adapter fails on a single item. Caller catches and
    logs; the run continues with the next item."""


@dataclass
class ExtractedItem:
    """One unit of extracted content ready for classification."""

    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def content_hash(self) -> str:
        """SHA256 of normalized content for dedup. Whitespace-collapsed +
        lowercased so trivial reformat doesn't break dedup."""
        normalized = " ".join(self.content.lower().split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SourceAdapter(ABC):
    """Abstract base for all source adapters.

    Implementations must override `extract`. `name` is used for run-log
    provenance and should be a stable lowercase identifier."""

    name: str = "abstract"

    @abstractmethod
    def extract(self, source: Any) -> Iterable[ExtractedItem]:
        """Yield ExtractedItem records for the given source reference.

        `source` shape depends on the adapter (path, URL, dict). Adapters
        should validate their input and raise AdapterError for unrecoverable
        problems with the source reference itself.
        """
        raise NotImplementedError

    def supports(self, source: Any) -> bool:
        """Optional hint for dispatch. FolderAdapter uses this to pick a
        per-file adapter. Default: True (adapter accepts anything its
        caller hands it)."""
        return True
