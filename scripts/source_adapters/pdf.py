"""PDF adapter — text-only extraction (pdfplumber).

P1 ships text-only extraction. P5 will extend this same class to also emit
structured table extractions (Camelot/Tabula) and inline-image extractions
without changing the bulk_ingest wiring. One file => one ExtractedItem;
page-level chunking is deferred to bulk_ingest's chunker for consistency
with markdown/url adapters.
"""
from __future__ import annotations

import os
from typing import Any, Iterable

from .base import AdapterError, ExtractedItem, SourceAdapter, now_iso


class PDFAdapter(SourceAdapter):
    name = "pdf"

    def supports(self, source: Any) -> bool:
        return isinstance(source, str) and source.lower().endswith(".pdf")

    def extract(self, source: Any) -> Iterable[ExtractedItem]:
        if not isinstance(source, str):
            raise AdapterError(f"PDFAdapter expects a path string, got {type(source).__name__}")
        if not os.path.isfile(source):
            raise AdapterError(f"Not a file: {source}")
        try:
            import pdfplumber
        except ImportError as e:
            raise AdapterError(
                "pdfplumber not installed. Run: pip install -r scripts/requirements.txt"
            ) from e

        pages_text: list[str] = []
        try:
            with pdfplumber.open(source) as pdf:
                page_count = len(pdf.pages)
                doc_meta = pdf.metadata or {}
                for page in pdf.pages:
                    text = page.extract_text() or ""
                    if text.strip():
                        pages_text.append(text)
        except Exception as e:
            raise AdapterError(f"PDF parse failed for {source}: {e}") from e

        if not pages_text:
            raise AdapterError(f"No extractable text in {source}")

        body = "\n\n".join(pages_text)
        st = os.stat(source)
        raw_title = (
            (doc_meta.get("Title") or "").strip()
            or os.path.splitext(os.path.basename(source))[0]
        )
        metadata = {
            "source_type": "pdf",
            "source_path": os.path.abspath(source),
            "extracted_at": now_iso(),
            "byte_size": st.st_size,
            "page_count": page_count,
            "raw_title": raw_title,
            "pdf_metadata": {k: str(v) for k, v in doc_meta.items() if v is not None},
        }
        yield ExtractedItem(content=body, metadata=metadata)
