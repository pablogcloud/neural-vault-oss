"""Item-scoped error handling in bulk_ingest.

These tests stub out classify / score_salience so they don't burn Sonnet
quota; they exercise the wrappers added for the punch-list item on
adapter, classify, and salience failures.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import bulk_ingest  # noqa: E402
from brain.utils.classification import ClassificationResult, SalienceResult  # noqa: E402
from source_adapters import ExtractedItem  # noqa: E402


def _good_classification() -> ClassificationResult:
    return ClassificationResult(
        primary_tag="subject:test",
        secondary_tags=[],
        hub_id=None,
        confidence=0.8,
        rationale="stub",
    )


def _good_salience() -> SalienceResult:
    return SalienceResult(strength=2.0, decay_factor=1.0, rationale="stub")


# ---------------------------------------------------------------------------
# _iter_items
# ---------------------------------------------------------------------------


def test_iter_items_folder_with_truncated_pdf_yields_error_item(tmp_path: Path):
    """A folder containing one broken file and one good markdown file
    must yield two items: the good content + an adapter-error marker."""
    good = tmp_path / "good.md"
    good.write_text("# Heading\n\n" + ("paragraph body " * 30) + "\n", encoding="utf-8")
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\nnot really a pdf, truncated")

    class _Args:
        folder = str(tmp_path)
        file = None
        url = None
        url_list = None
        rss = None
        rss_list = None

    items = list(bulk_ingest._iter_items(_Args()))
    sources = {(it.metadata.get("source_type"), it.metadata.get("error") is not None) for it in items}
    # At minimum: one error item for broken.pdf and at least one non-error for good.md.
    assert any(src_type == "error" for src_type, _ in sources), f"expected adapter-error item, got {sources}"
    assert any(err is False for _, err in sources), f"expected at least one non-error item, got {sources}"


def test_iter_items_file_mode_handles_broken_pdf(tmp_path: Path):
    """Single --file mode with a broken file used to abort; it now yields
    one adapter-error item."""
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"%PDF-truncated")

    class _Args:
        folder = None
        file = str(bad)
        url = None
        url_list = None
        rss = None
        rss_list = None

    items = list(bulk_ingest._iter_items(_Args()))
    assert len(items) == 1
    assert items[0].metadata.get("error"), f"expected error metadata, got {items[0].metadata}"
    assert items[0].metadata.get("original_source_type") == "file"


# ---------------------------------------------------------------------------
# process_extracted_item
# ---------------------------------------------------------------------------


def test_process_emits_adapter_error_decision():
    item = ExtractedItem(
        content="",
        metadata={
            "source_type": "error",
            "source_path": "/tmp/broken.pdf",
            "error": "AdapterError: PDF parse failed",
        },
    )
    decisions = bulk_ingest.process_extracted_item(
        item, run_id="test", live=False, completed_hashes=set()
    )
    assert len(decisions) == 1
    assert decisions[0].skipped_reason == "adapter_error"
    assert "PDF parse failed" in decisions[0].rationale


def test_process_emits_classify_error_decision(monkeypatch):
    def _raise(*_a, **_kw):
        raise RuntimeError("simulated classify failure")

    monkeypatch.setattr(bulk_ingest, "classify", _raise)

    body = "# Title\n\n" + ("real body text " * 40)
    item = ExtractedItem(content=body, metadata={"source_path": "/tmp/x.md"})

    decisions = bulk_ingest.process_extracted_item(
        item, run_id="test", live=False, completed_hashes=set()
    )
    assert decisions, "expected at least one decision"
    assert all(d.skipped_reason == "classify_error" for d in decisions)
    assert "simulated classify failure" in decisions[0].rationale


def test_process_emits_salience_error_decision(monkeypatch):
    monkeypatch.setattr(bulk_ingest, "classify", lambda *_a, **_kw: _good_classification())

    def _raise(*_a, **_kw):
        raise RuntimeError("simulated salience failure")

    monkeypatch.setattr(bulk_ingest, "score_salience", _raise)

    body = "# Title\n\n" + ("real body text " * 40)
    item = ExtractedItem(content=body, metadata={"source_path": "/tmp/y.md"})

    decisions = bulk_ingest.process_extracted_item(
        item, run_id="test", live=False, completed_hashes=set()
    )
    assert decisions
    assert all(d.skipped_reason == "salience_error" for d in decisions)


def test_process_happy_path_still_writes_dry_run_decision(monkeypatch):
    monkeypatch.setattr(bulk_ingest, "classify", lambda *_a, **_kw: _good_classification())
    monkeypatch.setattr(bulk_ingest, "score_salience", lambda *_a, **_kw: _good_salience())

    body = "# Title\n\n" + ("real body text " * 40)
    item = ExtractedItem(content=body, metadata={"source_path": "/tmp/z.md"})

    decisions = bulk_ingest.process_extracted_item(
        item, run_id="test", live=False, completed_hashes=set()
    )
    assert decisions
    assert all(d.skipped_reason == "dry_run" for d in decisions)
    assert all(d.primary_tag == "subject:test" for d in decisions)


# ---------------------------------------------------------------------------
# JSONL log integration
# ---------------------------------------------------------------------------


def test_run_log_jsonl_records_adapter_error(tmp_path: Path, monkeypatch):
    """End-to-end-lite: run main()'s outer loop manually with one broken file
    and one good file, and verify the run-log JSONL has both an adapter_error
    row and a dry_run row."""
    good = tmp_path / "good.md"
    good.write_text("# Heading\n\n" + ("paragraph body " * 30) + "\n", encoding="utf-8")
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"%PDF-truncated")

    monkeypatch.setattr(bulk_ingest, "classify", lambda *_a, **_kw: _good_classification())
    monkeypatch.setattr(bulk_ingest, "score_salience", lambda *_a, **_kw: _good_salience())

    class _Args:
        folder = str(tmp_path)
        file = None
        url = None
        url_list = None
        rss = None
        rss_list = None

    log_path = tmp_path / "run.jsonl"
    with log_path.open("a", encoding="utf-8") as logf:
        for item in bulk_ingest._iter_items(_Args()):
            decisions = bulk_ingest.process_extracted_item(
                item, run_id="bulk_test", live=False, completed_hashes=set()
            )
            for d in decisions:
                import dataclasses
                logf.write(json.dumps(dataclasses.asdict(d)) + "\n")

    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    reasons = {r.get("skipped_reason") for r in rows}
    assert "adapter_error" in reasons, f"expected adapter_error row, got {reasons}"
    assert "dry_run" in reasons, f"expected dry_run row, got {reasons}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
