"""Tests for transcript extraction, Obsidian export, seed packs, lifecycle CLI, and skills."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import re
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
VAULT_PATH = REPO / "bin" / "vault"
EXTRACTOR_PATH = REPO / "scripts" / "extract_transcripts.py"
PACK_PATH = REPO / "selfhost" / "packs" / "engineering-principles.json"
SKILLS_DIR = REPO / "skills"

EXPECTED_SKILL_NAMES = (
    "vault-reflect",
    "vault-ruminate",
    "vault-meditate",
    "vault-plan",
    "vault-review",
)

EXPECTED_PRINCIPLE_IDS = {
    "root-cause-debugging",
    "boundary-validation",
    "idempotent-operations",
    "subtraction-first-simplification",
    "structural-enforcement-over-prose",
    "context-window-discipline",
    "direct-proof-of-work",
    "serialized-shared-state",
    "data-structures-first",
    "migrate-callers-before-deletion",
    "bounded-delegation",
    "async-human-review",
    "design-space-exploration",
    "user-experience-priority",
}

EXPECTED_PLAYBOOK_SLUGS = {
    "safe-schema-migration",
    "pre-merge-verification",
}

# Build markers via fragments so this test suite avoids carrying raw personal
# identifiers while still strictly scanning OSS-bound deliverables.
_FORBIDDEN_MARKERS = (
    "for" + "mm",
    "pa" + "blo",
    "miro" + "fish",
    "in" + "thropic",
    "neuralvault." + "duckdns.org",
    "/users/" + "pa" + "blo",
    "for" + "mm-mac",
    "for" + "mm01",
    "for" + "mm-windows",
)

_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.DOTALL)


def _load_vault():
    loader = importlib.machinery.SourceFileLoader(
        "vault_cli_cognitive_under_test", str(VAULT_PATH)
    )
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def _load_extractor():
    spec = importlib.util.spec_from_file_location(
        "extract_transcripts_under_test", str(EXTRACTOR_PATH)
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(r) for r in records) + "\n"
    path.write_text(content, encoding="utf-8")
    return path


def _parse_frontmatter(md_text: str) -> tuple[dict, str]:
    match = _FRONTMATTER_RE.match(md_text)
    assert match is not None, f"Missing YAML frontmatter in:\n{md_text[:200]}"
    meta = yaml.safe_load(match.group(1))
    assert isinstance(meta, dict), f"Frontmatter must be a mapping, got {type(meta)}"
    return meta, md_text[match.end() :]


def _find_forbidden_markers(text: str) -> list[str]:
    low = text.lower()
    return [m for m in _FORBIDDEN_MARKERS if m in low]


@pytest.fixture
def vault():
    return _load_vault()


@pytest.fixture
def extractor():
    return _load_extractor()


@pytest.fixture
def seeded_sqlite_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "vault.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE notes (
                id TEXT PRIMARY KEY,
                title TEXT,
                body TEXT,
                category TEXT,
                tags TEXT,
                provenance TEXT,
                created_at TEXT,
                updated_at TEXT,
                retracted_at TEXT,
                review_status TEXT,
                graduated_at TEXT,
                enforced_by TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE links (
                source_id TEXT,
                target_id TEXT,
                relation TEXT
            )
            """
        )
        notes = [
            (
                "n-princ-1",
                "Validate at boundaries",
                "Parse untrusted input once at the edge.",
                "principle",
                json.dumps(["kind:principle", "scope:api"]),
                "seed",
                "2026-01-10T00:00:00Z",
                "2026-01-15T00:00:00Z",
                None,
                "approved",
                None,
                None,
            ),
            (
                "n-lesson-1",
                "Retry idempotency bug",
                "Duplicate writes happened when network dropped acks in api.",
                "lesson",
                json.dumps(["kind:lesson", "scope:api"]),
                "codex",
                "2026-01-11T00:00:00Z",
                "2026-01-14T00:00:00Z",
                None,
                "approved",
                None,
                None,
            ),
            (
                "n-dup-a",
                "Shared Title",
                "First note sharing a title.",
                "solution",
                json.dumps(["kind:solution", "scope:web"]),
                "cli",
                "2026-01-12T00:00:00Z",
                "2026-01-13T00:00:00Z",
                None,
                "approved",
                None,
                None,
            ),
            (
                "n-dup-b",
                "Shared Title",
                "Second note sharing a title.",
                "solution",
                json.dumps(["kind:solution", "scope:web"]),
                "cli",
                "2026-01-12T01:00:00Z",
                "2026-01-12T02:00:00Z",
                None,
                "approved",
                None,
                None,
            ),
            # Excluded notes (negative control)
            (
                "n-retracted",
                "Retracted Secret Rule",
                "MUST_NOT_EXPORT_RETRACTED",
                "principle",
                json.dumps(["kind:principle"]),
                "cli",
                "2026-01-01T00:00:00Z",
                "2026-01-20T00:00:00Z",
                "2026-01-21T00:00:00Z",
                "approved",
                None,
                None,
            ),
            (
                "n-pending",
                "Pending Draft Rule",
                "MUST_NOT_EXPORT_PENDING",
                "lesson",
                json.dumps(["kind:lesson"]),
                "cli",
                "2026-01-02T00:00:00Z",
                "2026-01-19T00:00:00Z",
                None,
                "pending",
                None,
                None,
            ),
            (
                "n-rejected",
                "Rejected Bad Rule",
                "MUST_NOT_EXPORT_REJECTED",
                "lesson",
                json.dumps(["kind:lesson"]),
                "cli",
                "2026-01-03T00:00:00Z",
                "2026-01-18T00:00:00Z",
                None,
                "rejected",
                None,
                None,
            ),
            (
                "n-grad-status",
                "Graduated Status Rule",
                "MUST_NOT_EXPORT_GRAD_STATUS",
                "principle",
                json.dumps(["kind:principle"]),
                "cli",
                "2026-01-04T00:00:00Z",
                "2026-01-17T00:00:00Z",
                None,
                "graduated",
                None,
                None,
            ),
            (
                "n-grad-at",
                "Graduated Timestamp Rule",
                "MUST_NOT_EXPORT_GRAD_AT",
                "principle",
                json.dumps(["kind:principle"]),
                "cli",
                "2026-01-05T00:00:00Z",
                "2026-01-16T00:00:00Z",
                None,
                "approved",
                "2026-01-16T12:00:00Z",
                None,
            ),
            (
                "n-enforced",
                "Enforced By Code Rule",
                "MUST_NOT_EXPORT_ENFORCED",
                "principle",
                json.dumps(["kind:principle"]),
                "cli",
                "2026-01-06T00:00:00Z",
                "2026-01-15T12:00:00Z",
                None,
                "approved",
                None,
                "tests/test_guards.py::test_rule",
            ),
            (
                "n-grad-tag",
                "Graduated Tag Rule",
                "MUST_NOT_EXPORT_GRAD_TAG",
                "principle",
                json.dumps(["kind:principle", "lifecycle:graduated"]),
                "cli",
                "2026-01-07T00:00:00Z",
                "2026-01-15T06:00:00Z",
                None,
                "approved",
                None,
                None,
            ),
        ]
        conn.executemany(
            "INSERT INTO notes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            notes,
        )
        links = [
            ("n-lesson-1", "n-princ-1", "supports"),
            ("n-princ-1", "n-retracted", "supersedes"),
            ("n-pending", "n-princ-1", "refines"),
            ("n-grad-tag", "n-lesson-1", "applies_to"),
            ("n-princ-1", "n-princ-1", "self_loop"),
        ]
        conn.executemany("INSERT INTO links VALUES (?, ?, ?)", links)
        conn.commit()
    finally:
        conn.close()
    return db_path


# ---------------------------------------------------------------------------
# 1. Transcript Extractor (scripts/extract_transcripts.py)
# ---------------------------------------------------------------------------


def test_extractor_claude_fixture_filters_meta_and_reminders(extractor, tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    _write_jsonl(
        in_dir / "claude_session.jsonl",
        [
            {
                "type": "user",
                "timestamp": "2026-02-01T10:00:00Z",
                "isMeta": True,
                "message": {"content": "meta hidden text"},
            },
            {
                "type": "user",
                "timestamp": "2026-02-01T10:01:00Z",
                "message": {
                    "content": "<system-reminder>pure noise reminder</system-reminder>"
                },
            },
            {
                "type": "user",
                "timestamp": "2026-02-01T10:02:00Z",
                "message": {
                    "content": "<system-reminder>strip me</system-reminder>Keep this real question."
                },
            },
            {
                "type": "assistant",
                "timestamp": "2026-02-01T10:03:00Z",
                "message": {
                    "content": [
                        {"type": "thinking", "text": "internal thought ignored"},
                        {"type": "text", "text": "Answer block one."},
                        {"type": "text", "text": "Answer block two."},
                    ]
                },
            },
        ],
    )

    summary = extractor.extract_transcripts(in_dir, out_dir, fmt="auto", batches=2)
    assert summary["files_scanned"] == 1
    assert summary["files_extracted"] == 1

    out_file = Path(summary["extracted_files"][0])
    assert out_file.name == "000_claude_session.txt"
    text = out_file.read_text(encoding="utf-8")
    assert "# Format: claude" in text
    assert "# Turns: 2" in text
    assert "Keep this real question." in text
    assert "Answer block one.\nAnswer block two." in text
    assert "meta hidden text" not in text
    assert "pure noise reminder" not in text
    assert "strip me" not in text
    assert "<system-reminder>" not in text
    assert "internal thought ignored" not in text


def test_extractor_codex_and_generic_and_newest_first_ordering(extractor, tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"

    _write_jsonl(
        in_dir / "old_generic.jsonl",
        [
            {"role": "user", "text": "generic user turn", "ts": "2026-01-05T08:00:00Z"},
            {
                "role": "assistant",
                "content": "generic assistant turn",
                "ts": "2026-01-05T08:01:00Z",
            },
        ],
    )
    _write_jsonl(
        in_dir / "new_codex.jsonl",
        [
            {
                "type": "response_item",
                "timestamp": "2026-03-10T12:00:00Z",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "codex input message"}],
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-03-10T12:01:00Z",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "codex output message"}],
                },
            },
            {
                "type": "event_msg",
                "timestamp": "2026-03-10T12:02:00Z",
                "payload": {"type": "user_message", "message": "codex event user"},
            },
            {
                "type": "event_msg",
                "timestamp": "2026-03-10T12:03:00Z",
                "payload": {"type": "agent_message", "message": "codex event agent"},
            },
        ],
    )

    summary = extractor.extract_transcripts(in_dir, out_dir, fmt="auto", batches=4)
    assert summary["files_extracted"] == 2
    names = [Path(p).name for p in summary["extracted_files"]]
    assert names == ["000_new_codex.txt", "001_old_generic.txt"]

    codex_text = Path(summary["extracted_files"][0]).read_text(encoding="utf-8")
    assert "# Format: codex" in codex_text
    assert "codex input message" in codex_text
    assert "codex output message" in codex_text
    assert "codex event user" in codex_text
    assert "codex event agent" in codex_text

    generic_text = Path(summary["extracted_files"][1]).read_text(encoding="utf-8")
    assert "# Format: jsonl" in generic_text
    assert "generic user turn" in generic_text
    assert "generic assistant turn" in generic_text


def test_extractor_date_range_min_size_and_empty_batches(extractor, tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"

    _write_jsonl(
        in_dir / "too_early.jsonl",
        [{"role": "user", "content": "early", "timestamp": "2026-01-01T00:00:00Z"}],
    )
    _write_jsonl(
        in_dir / "in_range.jsonl",
        [
            {
                "role": "user",
                "content": "kept message with enough padding " + ("x" * 200),
                "timestamp": "2026-02-15T00:00:00Z",
            }
        ],
    )
    _write_jsonl(
        in_dir / "too_late.jsonl",
        [{"role": "user", "content": "late", "timestamp": "2026-04-01T00:00:00Z"}],
    )
    _write_jsonl(
        in_dir / "tiny.jsonl",
        [{"role": "user", "content": "hi", "timestamp": "2026-02-16T00:00:00Z"}],
    )

    summary = extractor.extract_transcripts(
        in_dir,
        out_dir,
        date_from="2026-02-01",
        date_to="2026-03-01",
        min_size=150,
        batches=2,
    )
    assert summary["files_scanned"] == 4
    assert summary["files_extracted"] == 1
    assert summary["files_skipped"] == 3
    assert Path(summary["extracted_files"][0]).name == "000_in_range.txt"

    # Empty match must still create batches/ directory with no batch files.
    empty_out = tmp_path / "empty_out"
    empty_summary = extractor.extract_transcripts(
        in_dir, empty_out, date_from="2027-01-01", batches=3
    )
    assert empty_summary["files_extracted"] == 0
    assert empty_summary["batches"] == []
    assert (empty_out / "batches").is_dir()


def test_extractor_batch_splitting_and_truncation(extractor, tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"

    long_user = "U" * (extractor.USER_MAX_CHARS + 250)
    long_asst = "A" * (extractor.ASSISTANT_MAX_CHARS + 250)
    for idx in range(5):
        _write_jsonl(
            in_dir / f"sess_{idx}.jsonl",
            [
                {
                    "role": "user",
                    "content": long_user if idx == 0 else f"user {idx}",
                    "timestamp": f"2026-02-0{idx + 1}T00:00:00Z",
                },
                {
                    "role": "assistant",
                    "content": long_asst if idx == 0 else f"assistant {idx}",
                    "timestamp": f"2026-02-0{idx + 1}T00:01:00Z",
                },
            ],
        )

    summary = extractor.extract_transcripts(in_dir, out_dir, batches=3)
    assert summary["files_extracted"] == 5
    batch_paths = [Path(p) for p in summary["batches"]]
    assert [p.name for p in batch_paths] == ["batch_0.txt", "batch_1.txt", "batch_2.txt"]
    assert all(p.is_file() for p in batch_paths)

    # Oldest session (idx=0) is 004_sess_0.txt because ordering is newest-first.
    long_file = out_dir / "004_sess_0.txt"
    long_text = long_file.read_text(encoding="utf-8")
    expected_user = "U" * extractor.USER_MAX_CHARS + extractor.TRUNCATION_SUFFIX
    expected_asst = "A" * extractor.ASSISTANT_MAX_CHARS + extractor.TRUNCATION_SUFFIX
    assert expected_user in long_text
    assert "U" * (extractor.USER_MAX_CHARS + 1) not in long_text
    assert expected_asst in long_text
    assert "A" * (extractor.ASSISTANT_MAX_CHARS + 1) not in long_text


def test_extractor_cli_json_vs_default_output(extractor, tmp_path: Path, capsys):
    in_dir = tmp_path / "in"
    out_json = tmp_path / "out_json"
    out_plain = tmp_path / "out_plain"
    _write_jsonl(
        in_dir / "one.jsonl",
        [{"role": "user", "content": "hello", "timestamp": "2026-02-10T00:00:00Z"}],
    )

    rc = extractor.main([str(in_dir), str(out_json), "--json", "--batches", "2"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["files_extracted"] == 1
    assert payload["output_dir"] == str(out_json)

    rc = extractor.main([str(in_dir), str(out_plain), "--batches", "2"])
    assert rc == 0
    plain = capsys.readouterr().out.strip()
    assert plain == str(out_plain)


def test_extractor_negative_control_redacts_secrets_and_noise(extractor, tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    raw_secrets = [
        "eyJhbGciOiJIUzI1NiJ9.supersecretbearerpayload",
        "sk-proj-1234567890ABCDEFGHIJ",
        "ghp_1234567890abcdefghij123456",
        "AKIAIOSFODNN7EXAMPLE",
        "ultra_private_tag_value",
        "supersecret_vault_token_value",
        "abc123_quoted_api_key_value",
    ]
    _write_jsonl(
        in_dir / "leaky.jsonl",
        [
            {
                "type": "user",
                "timestamp": "2026-02-12T00:00:00Z",
                "message": {
                    "content": "<system-reminder>DROP_ONLY_REMINDER</system-reminder>"
                },
            },
            {
                "type": "user",
                "timestamp": "2026-02-12T00:01:00Z",
                "message": {
                    "content": (
                        f"Authorization: Bearer {raw_secrets[0]}\n"
                        f"OpenAI: {raw_secrets[1]}\n"
                        f"GitHub: {raw_secrets[2]}\n"
                        f"AWS: {raw_secrets[3]}\n"
                        f"<private>{raw_secrets[4]}</private>\n"
                        f"VAULT_API_TOKEN={raw_secrets[5]}\n"
                        f'MY_API_KEY="{raw_secrets[6]}"\n'
                        "<system-reminder>INLINE_REMINDER_NOISE</system-reminder>"
                        "Keep sanitized context."
                    )
                },
            },
        ],
    )

    summary = extractor.extract_transcripts(in_dir, out_dir, fmt="claude", batches=2)
    assert summary["files_extracted"] == 1
    assert len(summary["batches"]) == 1

    all_outputs = [Path(p) for p in summary["extracted_files"] + summary["batches"]]
    for out_path in all_outputs:
        content = out_path.read_text(encoding="utf-8")
        assert "Keep sanitized context." in content
        for secret in raw_secrets:
            assert secret not in content, f"Secret leaked into {out_path.name}: {secret}"
        assert "DROP_ONLY_REMINDER" not in content
        assert "INLINE_REMINDER_NOISE" not in content
        assert "<system-reminder>" not in content
        assert "<private>" not in content


def test_vault_ruminate_delegates_offline_without_config(
    vault, monkeypatch, tmp_path: Path, capsys
):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    _write_jsonl(
        in_dir / "session.jsonl",
        [{"role": "user", "content": "offline test", "timestamp": "2026-02-20T00:00:00Z"}],
    )

    def fail_load_config():
        raise AssertionError("load_config must not be called for vault ruminate")

    monkeypatch.delenv("VAULT_API_TOKEN", raising=False)
    monkeypatch.setattr(vault, "load_config", fail_load_config)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vault",
            "ruminate",
            str(in_dir),
            str(out_dir),
            "--format",
            "auto",
            "--batches",
            "2",
            "--json",
        ],
    )

    vault.main()

    assert (out_dir / "000_session.txt").is_file()
    assert (out_dir / "batches" / "batch_0.txt").is_file()
    # Child subprocess writes directly to fd 1/2; ensure no vault error output.
    captured = capsys.readouterr()
    assert captured.err == ""


# ---------------------------------------------------------------------------
# 2. Obsidian Export (vault export --obsidian)
# ---------------------------------------------------------------------------


def test_export_sqlite_offline_wikilinks_index_principles_and_negative_control(
    vault, monkeypatch, seeded_sqlite_db: Path, tmp_path: Path, capsys
):
    out_dir = tmp_path / "obsidian"

    def fail_load_config():
        raise AssertionError("load_config must not be called when --db is given")

    monkeypatch.delenv("VAULT_API_TOKEN", raising=False)
    monkeypatch.setattr(vault, "load_config", fail_load_config)
    monkeypatch.setattr(
        sys,
        "argv",
        ["vault", "export", "--obsidian", str(out_dir), "--db", str(seeded_sqlite_db)],
    )

    vault.main()

    summary = json.loads(capsys.readouterr().out)
    assert summary["exported"] == 4
    assert summary["categories"] == {"principle": 1, "lesson": 1, "solution": 2}

    princ_file = out_dir / "principle" / "validate-at-boundaries.md"
    lesson_file = out_dir / "lesson" / "retry-idempotency-bug.md"
    assert princ_file.is_file()
    assert lesson_file.is_file()

    princ_meta, princ_body = _parse_frontmatter(princ_file.read_text(encoding="utf-8"))
    assert princ_meta["id"] == "n-princ-1"
    assert princ_meta["category"] == "principle"
    assert "kind:principle" in princ_meta["tags"]
    # Incoming wikilink from lesson -> principle
    assert "[[retry-idempotency-bug|Retry idempotency bug]]" in princ_body
    assert "- <- supports:" in princ_body

    lesson_meta, lesson_body = _parse_frontmatter(lesson_file.read_text(encoding="utf-8"))
    assert lesson_meta["id"] == "n-lesson-1"
    # Outgoing wikilink from lesson -> principle
    assert "[[validate-at-boundaries|Validate at boundaries]]" in lesson_body
    assert "- supports:" in lesson_body

    # Duplicate-title slug collision produces two distinct files in solution/.
    sol_files = sorted((out_dir / "solution").glob("*.md"))
    assert len(sol_files) == 2
    assert sol_files[0].name != sol_files[1].name
    sol_ids = {
        _parse_frontmatter(p.read_text(encoding="utf-8"))[0]["id"] for p in sol_files
    }
    assert sol_ids == {"n-dup-a", "n-dup-b"}

    index_text = (out_dir / "index.md").read_text(encoding="utf-8")
    principles_text = (out_dir / "principles.md").read_text(encoding="utf-8")
    assert "Exported notes: 4" in index_text
    assert "[[principle/validate-at-boundaries|Validate at boundaries]]" in index_text
    assert "[[principle/validate-at-boundaries|Validate at boundaries]]" in principles_text

    # Negative control: ZERO trace of retracted, pending, rejected, or graduated notes.
    forbidden_tokens = [
        "MUST_NOT_EXPORT_RETRACTED",
        "MUST_NOT_EXPORT_PENDING",
        "MUST_NOT_EXPORT_REJECTED",
        "MUST_NOT_EXPORT_GRAD_STATUS",
        "MUST_NOT_EXPORT_GRAD_AT",
        "MUST_NOT_EXPORT_ENFORCED",
        "MUST_NOT_EXPORT_GRAD_TAG",
        "n-retracted",
        "n-pending",
        "n-rejected",
        "n-grad-status",
        "n-grad-at",
        "n-enforced",
        "n-grad-tag",
        "Retracted Secret Rule",
        "Pending Draft Rule",
        "Rejected Bad Rule",
        "Graduated Status Rule",
        "Graduated Timestamp Rule",
        "Enforced By Code Rule",
        "Graduated Tag Rule",
    ]
    all_md = list(out_dir.rglob("*.md"))
    assert len(all_md) == 6  # 4 notes + index.md + principles.md
    for md_path in all_md:
        content = md_path.read_text(encoding="utf-8")
        for token in forbidden_tokens:
            assert token not in content, f"Excluded marker {token!r} leaked in {md_path}"


def test_export_sqlite_filters_category_scope_and_limit(
    vault, seeded_sqlite_db: Path, tmp_path: Path, capsys
):
    cat_out = tmp_path / "cat"
    vault.cmd_export(
        SimpleNamespace(
            obsidian=str(cat_out),
            db=str(seeded_sqlite_db),
            category="principle",
            scope=None,
            limit=None,
        ),
        None,
    )
    assert json.loads(capsys.readouterr().out)["exported"] == 1

    scope_out = tmp_path / "scope"
    vault.cmd_export(
        SimpleNamespace(
            obsidian=str(scope_out),
            db=str(seeded_sqlite_db),
            category=None,
            scope="scope:api",
            limit=None,
        ),
        None,
    )
    assert json.loads(capsys.readouterr().out)["exported"] == 2

    limit_out = tmp_path / "limit"
    vault.cmd_export(
        SimpleNamespace(
            obsidian=str(limit_out),
            db=str(seeded_sqlite_db),
            category=None,
            scope=None,
            limit=1,
        ),
        None,
    )
    assert json.loads(capsys.readouterr().out)["exported"] == 1


def test_export_api_snapshot_text_block_format(vault, monkeypatch, tmp_path: Path, capsys):
    seen = {}

    def fake_get(cfg, path, params=None):
        seen["path"] = path
        seen["params"] = params
        return {
            "count": 2,
            "snapshot": (
                "=== api-1 | principle | 2026-02-01T00:00:00Z | ===\n"
                "# First Principle\n"
                "Body of first principle.\n\n"
                "=== api-2 | lesson | 2026-02-02T00:00:00Z | src/app.py ===\n"
                "# Second Lesson\n"
                "Body of second lesson.\n\n"
            ),
        }

    monkeypatch.setattr(vault, "api_get", fake_get)
    out_dir = tmp_path / "api_snap_out"
    vault.cmd_export(
        SimpleNamespace(
            obsidian=str(out_dir),
            db=None,
            scope=None,
            category=None,
            limit=25,
        ),
        {"base_url": "http://example.invalid", "token": "t"},
    )

    result = json.loads(capsys.readouterr().out)
    assert result["exported"] == 2
    assert seen["path"] == "/lint/snapshot"
    assert seen["params"]["max_body_chars"] <= 8000
    assert (out_dir / "principle" / "first-principle.md").is_file()
    assert (out_dir / "lesson" / "second-lesson.md").is_file()


def test_export_api_404_fallback_to_notes_by_category(
    vault, monkeypatch, tmp_path: Path, capsys
):
    calls = []

    def fake_get(cfg, path, params=None):
        calls.append((path, params))
        if path == "/lint/snapshot":
            raise vault.VaultError("not found", status_code=404)
        if path == "/memory/notes-by-category":
            assert params["category"] == "principle"
            return {
                "notes": [
                    {
                        "id": "fb-1",
                        "title": "Fallback Principle",
                        "body": "Loaded via fallback endpoint.",
                        "category": "principle",
                        "tags": ["kind:principle"],
                        "review_status": "approved",
                    },
                    {
                        "id": "fb-excl",
                        "title": "Excluded Fallback",
                        "body": "MUST_NOT_EXPORT_FALLBACK",
                        "category": "principle",
                        "tags": ["lifecycle:graduated"],
                        "review_status": "approved",
                    },
                ]
            }
        raise AssertionError(f"Unexpected path: {path}")

    monkeypatch.setattr(vault, "api_get", fake_get)
    out_dir = tmp_path / "api_fb_out"
    vault.cmd_export(
        SimpleNamespace(
            obsidian=str(out_dir),
            db=None,
            scope=None,
            category="principle",
            limit=10,
        ),
        {"base_url": "http://example.invalid", "token": "t"},
    )

    result = json.loads(capsys.readouterr().out)
    assert result["exported"] == 1
    assert calls[0][0] == "/lint/snapshot"
    assert calls[0][1]["max_body_chars"] <= 8000
    assert calls[1][0] == "/memory/notes-by-category"
    assert (out_dir / "principle" / "fallback-principle.md").is_file()
    assert not list(out_dir.rglob("*excluded*"))


def test_export_api_warnings_truncation_and_server_scoped_match(
    vault, monkeypatch, tmp_path: Path, capsys
):
    long_body = "X" * 8000

    def fake_get(cfg, path, params=None):
        assert path == "/lint/snapshot"
        assert params["scope"] == "alpha-scope"
        return {
            "count": 2,
            "truncated": True,
            "snapshot": (
                "=== tag-only-1 | lesson | 2026-02-01T00:00:00Z | alpha_scope/core.py ===\n"
                "# Watched Path Match\n"
                "Body does not repeat the scope keyword.\n\n"
                "=== long-2 | principle | 2026-02-02T00:00:00Z | ===\n"
                "# Long Principle\n"
                f"{long_body}\n\n"
            ),
        }

    monkeypatch.setattr(vault, "api_get", fake_get)
    out_dir = tmp_path / "api_scoped_warn"
    vault.cmd_export(
        SimpleNamespace(
            obsidian=str(out_dir),
            db=None,
            scope="alpha-scope",
            category=None,
            limit=50,
        ),
        {"base_url": "http://example.invalid", "token": "t"},
    )

    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert result["exported"] == 2
    assert result["truncated"] is True
    assert len(result["warnings"]) >= 3
    joined_warnings = " ".join(result["warnings"]).lower()
    assert "truncated" in joined_warnings
    assert "tags" in joined_warnings and "links" in joined_warnings and "created_at" in joined_warnings
    assert "8000" in joined_warnings
    assert "warning:" in captured.err.lower()
    # Tag-only/watched-path-only match returned by server MUST NOT be dropped by local scope filter.
    assert (out_dir / "lesson" / "watched-path-match.md").is_file()
    assert (out_dir / "principle" / "long-principle.md").is_file()


def test_export_reexport_prunes_stale_manifest_files_only(
    vault, monkeypatch, tmp_path: Path, capsys
):
    out_dir = tmp_path / "reexport"
    out_dir.mkdir(parents=True, exist_ok=True)
    user_note = out_dir / "My Personal Note.md"
    user_note.write_text("# Keep me\nUser owned note.\n", encoding="utf-8")

    notes_by_run = [
        [
            {
                "id": "n1",
                "title": "Keep Rule",
                "body": "Always keep.",
                "category": "principle",
                "tags": ["kind:principle"],
                "review_status": "approved",
            },
            {
                "id": "n2",
                "title": "Withdrawn Lesson",
                "body": "Will be retracted later.",
                "category": "lesson",
                "tags": ["kind:lesson"],
                "review_status": "approved",
            },
        ],
        [
            {
                "id": "n1",
                "title": "Keep Rule",
                "body": "Always keep.",
                "category": "principle",
                "tags": ["kind:principle"],
                "review_status": "approved",
            },
        ],
    ]
    current_idx = {"i": 0}

    def fake_get(cfg, path, params=None):
        assert path == "/lint/snapshot"
        return {"notes": notes_by_run[current_idx["i"]], "links": [], "truncated": False}

    monkeypatch.setattr(vault, "api_get", fake_get)
    cfg = {"base_url": "http://example.invalid", "token": "t"}

    vault.cmd_export(
        SimpleNamespace(obsidian=str(out_dir), db=None, scope=None, category=None, limit=None),
        cfg,
    )
    capsys.readouterr()
    assert (out_dir / "principle" / "keep-rule.md").is_file()
    assert (out_dir / "lesson" / "withdrawn-lesson.md").is_file()
    manifest_path = out_dir / ".vault-export-manifest.json"
    assert manifest_path.is_file()
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["files"] == [
        "lesson/withdrawn-lesson.md",
        "principle/keep-rule.md",
    ]

    # Second run withdraws n2: stale file and empty lesson/ dir removed, user note preserved.
    current_idx["i"] = 1
    vault.cmd_export(
        SimpleNamespace(obsidian=str(out_dir), db=None, scope=None, category=None, limit=None),
        cfg,
    )
    capsys.readouterr()
    assert (out_dir / "principle" / "keep-rule.md").is_file()
    assert not (out_dir / "lesson" / "withdrawn-lesson.md").exists()
    assert not (out_dir / "lesson").exists()
    assert user_note.is_file()
    assert "User owned note." in user_note.read_text(encoding="utf-8")
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["files"] == [
        "principle/keep-rule.md",
    ]


def test_extractor_redacts_unprefixed_json_credentials_and_sets_private_modes(
    extractor, tmp_path: Path, monkeypatch
):
    raw_json_secrets = {
        "api_key": "plainkey1234",
        "access_token": "accesstoken99",
        "auth_token": "authtoken88",
        "refresh_token": "refreshtoken77",
        "client_secret": "clientsecret66",
        "secret": "baresecret55",
        "password": "hunter2password",
        "passwd": "passwdvalue44",
        "pwd": "pwdval33",
        "private_key": "rawprivatekey22",
        "session_token": "sessiontok11",
        "cookie": "sid=cookievalue00",
        "authorization": "Basic dXNlcjpwYXNz",
        "token": "baretok9999",
    }
    sample = json.dumps(
        {
            **raw_json_secrets,
            "short_pwd": "12345",
            "already": "[REDACTED]",
            "token_count": 123456,
        }
    )
    redacted = extractor.redact_secrets(sample)
    parsed = json.loads(redacted)
    for key, val in raw_json_secrets.items():
        assert key in parsed
        assert val not in redacted, f"JSON secret for {key} leaked"
        assert parsed[key] == "[REDACTED]"
    assert parsed["short_pwd"] == "12345"
    assert parsed["already"] == "[REDACTED]"
    assert parsed["token_count"] == 123456

    # Ensure already-redacted bearer stays untouched.
    assert extractor.redact_secrets('{"authorization": "Bearer [REDACTED]"}') == (
        '{"authorization": "Bearer [REDACTED]"}'
    )

    # Verify os.open mode 0o600 and mkdir mode 0o700 are requested.
    open_modes = []
    real_open = extractor.os.open

    def spy_open(path, flags, mode=0o777, *args, **kwargs):
        open_modes.append((Path(path).name, mode))
        return real_open(path, flags, mode, *args, **kwargs)

    monkeypatch.setattr(extractor.os, "open", spy_open)
    in_dir = tmp_path / "sec_in"
    out_dir = tmp_path / "sec_out"
    _write_jsonl(
        in_dir / "s.jsonl",
        [{"role": "user", "content": "hello", "timestamp": "2026-02-10T00:00:00Z"}],
    )
    summary = extractor.extract_transcripts(in_dir, out_dir, batches=1)
    assert summary["files_extracted"] == 1
    assert ("000_s.txt", 0o600) in open_modes
    assert ("batch_0.txt", 0o600) in open_modes
    if extractor.os.name != "nt":
        assert (out_dir.stat().st_mode & 0o777) == 0o700
        assert ((out_dir / "batches").stat().st_mode & 0o777) == 0o700
        assert (Path(summary["extracted_files"][0]).stat().st_mode & 0o777) == 0o600
        assert (Path(summary["batches"][0]).stat().st_mode & 0o777) == 0o600


# ---------------------------------------------------------------------------
# 3. Starter Pack & vault seed --pack engineering-principles
# ---------------------------------------------------------------------------


def test_engineering_principles_pack_structure_and_playbook_schema():
    from brain.api.playbooks import Playbook

    raw = PACK_PATH.read_text(encoding="utf-8")
    assert _find_forbidden_markers(raw) == []

    data = json.loads(raw)
    assert data["pack"] == "engineering-principles"
    principles = data["principles"]
    playbooks = data["playbooks"]

    assert len(principles) == 14
    assert {p["id"] for p in principles} == EXPECTED_PRINCIPLE_IDS

    for p in principles:
        body = p["body"]
        line_count = len(body.splitlines())
        assert 30 <= line_count <= 45, (
            f"Principle {p['id']} has {line_count} lines (expected 30-45)"
        )
        for heading in ("## Why", "## Pattern", "## Test"):
            assert heading in body, f"Principle {p['id']} missing {heading}"

    assert len(playbooks) == 2
    assert {pb["slug"] for pb in playbooks} == EXPECTED_PLAYBOOK_SLUGS
    for pb in playbooks:
        validated = Playbook.model_validate(pb)
        assert validated.slug in EXPECTED_PLAYBOOK_SLUGS


def test_vault_seed_dry_run_offline(vault, monkeypatch, capsys):
    def fail_load_config():
        raise AssertionError("load_config must not be called for --dry-run")

    monkeypatch.delenv("VAULT_API_TOKEN", raising=False)
    monkeypatch.setattr(vault, "load_config", fail_load_config)
    monkeypatch.setattr(
        sys,
        "argv",
        ["vault", "seed", "--pack", "engineering-principles", "--dry-run"],
    )

    vault.main()

    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert out["pack"] == "engineering-principles"
    assert out["principle_count"] == 14
    assert out["playbook_count"] == 2
    assert set(out["principles"]) == EXPECTED_PRINCIPLE_IDS
    assert set(out["playbooks"]) == EXPECTED_PLAYBOOK_SLUGS


def test_vault_seed_live_idempotent_and_approve(vault, monkeypatch, capsys):
    notes_store: dict[str, dict] = {}
    playbooks_store: dict[str, dict] = {}
    post_log: list[tuple[str, dict]] = []

    def fake_get(cfg, path, params=None):
        if path.startswith("/playbooks/"):
            slug = path.removeprefix("/playbooks/")
            if slug in playbooks_store:
                return dict(playbooks_store[slug])
            raise vault.VaultError("not found", status_code=404)
        raise AssertionError(f"Unexpected GET {path}")

    def fake_post(cfg, path, payload, idempotent=False):
        post_log.append((path, payload))
        if path == "/ingest/classified":
            ch = payload["content_hash"]
            if ch in notes_store:
                return {"written": False, "note_id": notes_store[ch]["note_id"], "review_status": "pending"}
            nid = f"note-{len(notes_store) + 1}"
            notes_store[ch] = {"note_id": nid, "payload": payload, "review_status": "pending"}
            return {"written": True, "note_id": nid, "review_status": "pending"}
        if path == "/playbooks/":
            slug = payload["slug"]
            playbooks_store[slug] = {**payload, "status": "draft"}
            return playbooks_store[slug]
        if path.endswith("/approve") and path.startswith("/playbooks/"):
            slug = path.removeprefix("/playbooks/").removesuffix("/approve")
            playbooks_store[slug]["status"] = "approved"
            return {"slug": slug, "status": "approved"}
        if path.endswith("/approve") and path.startswith("/review/"):
            nid = path.removeprefix("/review/").removesuffix("/approve")
            for entry in notes_store.values():
                if entry["note_id"] == nid:
                    entry["review_status"] = "approved"
            return {"note_id": nid, "review_status": "approved"}
        raise AssertionError(f"Unexpected POST {path}")

    monkeypatch.setattr(vault, "api_get", fake_get)
    monkeypatch.setattr(vault, "api_post", fake_post)
    cfg = {"base_url": "http://example.invalid", "token": "t"}

    # First run: writes 14 principles and 2 playbooks.
    vault.cmd_seed(
        SimpleNamespace(
            pack="engineering-principles",
            dry_run=False,
            approve=False,
            provenance="seed-test",
        ),
        cfg,
    )
    first = json.loads(capsys.readouterr().out)
    assert first["principles"] == {"written": 14, "skipped": 0, "approved": 0}
    assert first["playbooks"] == {"written": 2, "skipped": 0, "approved": 0}

    classified_posts = [p for path, p in post_log if path == "/ingest/classified"]
    assert len(classified_posts) == 14
    for payload in classified_posts:
        assert payload["primary_tag"] == "kind:principle"
        assert "pack:engineering-principles" in payload["secondary_tags"]

    # Second run (idempotency): 0 writes, NO redundant POST /playbooks/.
    post_log.clear()
    vault.cmd_seed(
        SimpleNamespace(
            pack="engineering-principles",
            dry_run=False,
            approve=False,
            provenance="seed-test",
        ),
        cfg,
    )
    second = json.loads(capsys.readouterr().out)
    assert second["principles"] == {"written": 0, "skipped": 14, "approved": 0}
    assert second["playbooks"] == {"written": 0, "skipped": 2, "approved": 0}
    assert [path for path, _ in post_log if path == "/playbooks/"] == []

    # Third run with --approve: approves pending principles and draft playbooks without rewriting.
    post_log.clear()
    vault.cmd_seed(
        SimpleNamespace(
            pack="engineering-principles",
            dry_run=False,
            approve=True,
            provenance="reviewer",
        ),
        cfg,
    )
    third = json.loads(capsys.readouterr().out)
    assert third["principles"] == {"written": 0, "skipped": 14, "approved": 14}
    assert third["playbooks"] == {"written": 0, "skipped": 2, "approved": 2}
    assert [path for path, _ in post_log if path == "/playbooks/"] == []
    pb_approvals = [path for path, _ in post_log if path.startswith("/playbooks/") and path.endswith("/approve")]
    rev_approvals = [path for path, _ in post_log if path.startswith("/review/") and path.endswith("/approve")]
    assert len(pb_approvals) == 2
    assert len(rev_approvals) == 14
    assert all(pb["status"] == "approved" for pb in playbooks_store.values())


def test_vault_seed_approve_checks_review_detail_when_duplicate_omits_status(
    vault, monkeypatch, capsys
):
    review_checks: list[str] = []
    approvals: list[str] = []

    def fake_get(cfg, path, params=None):
        if path.startswith("/playbooks/"):
            raise vault.VaultError("not found", status_code=404)
        if path.startswith("/review/notes/"):
            nid = path.removeprefix("/review/notes/")
            review_checks.append(nid)
            return {
                "id": nid,
                "review_status": "pending" if nid == "dup-pending" else "approved",
            }
        raise AssertionError(f"Unexpected GET {path}")

    def fake_post(cfg, path, payload, idempotent=False):
        if path == "/ingest/classified":
            # Duplicate responses omit review_status completely.
            nid = "dup-pending" if "first" in payload["title"].lower() else "dup-approved"
            return {"written": False, "note_id": nid}
        if path.endswith("/approve") and path.startswith("/review/"):
            nid = path.removeprefix("/review/").removesuffix("/approve")
            approvals.append(nid)
            return {"note_id": nid, "review_status": "approved"}
        if path == "/playbooks/" or path.endswith("/approve"):
            return {"ok": True}
        raise AssertionError(f"Unexpected POST {path}")

    pack_path = vault._resolve_pack_path("engineering-principles")
    del pack_path
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(
            {
                "pack": "dup-test",
                "version": "1",
                "principles": [
                    {"id": "p1", "title": "First Principle", "body": "Body one."},
                    {"id": "p2", "title": "Second Principle", "body": "Body two."},
                ],
                "playbooks": [],
            },
            tf,
        )
        tmp_pack = tf.name

    monkeypatch.setattr(vault, "api_get", fake_get)
    monkeypatch.setattr(vault, "api_post", fake_post)
    try:
        vault.cmd_seed(
            SimpleNamespace(pack=tmp_pack, dry_run=False, approve=True, provenance="rev"),
            {"base_url": "http://example.invalid", "token": "t"},
        )
    finally:
        Path(tmp_pack).unlink(missing_ok=True)

    out = json.loads(capsys.readouterr().out)
    assert out["principles"] == {"written": 0, "skipped": 2, "approved": 1}
    assert sorted(review_checks) == ["dup-approved", "dup-pending"]
    assert approvals == ["dup-pending"]


def test_vault_seed_preserves_customized_existing_playbook(vault, monkeypatch, capsys):
    import tempfile

    playbooks_store = {
        "custom-approved": {
            "slug": "custom-approved",
            "title": "Custom Local Title",
            "domain": "ops",
            "trigger_keywords": ["local"],
            "steps": ["custom step"],
            "checks": ["custom check"],
            "reasoning": "customized locally",
            "status": "approved",
        },
        "custom-draft": {
            "slug": "custom-draft",
            "title": "Custom Draft Title",
            "domain": "ops",
            "trigger_keywords": ["draft"],
            "steps": ["draft step"],
            "checks": ["draft check"],
            "reasoning": "still draft",
            "status": "draft",
        },
    }
    posts: list[tuple[str, dict]] = []

    def fake_get(cfg, path, params=None):
        if path.startswith("/playbooks/"):
            slug = path.removeprefix("/playbooks/")
            if slug in playbooks_store:
                return dict(playbooks_store[slug])
            raise vault.VaultError("not found", status_code=404)
        raise AssertionError(f"Unexpected GET {path}")

    def fake_post(cfg, path, payload, idempotent=False):
        posts.append((path, payload))
        if path.endswith("/approve") and path.startswith("/playbooks/"):
            slug = path.removeprefix("/playbooks/").removesuffix("/approve")
            playbooks_store[slug]["status"] = "approved"
            return {"slug": slug, "status": "approved"}
        raise AssertionError(f"Must not overwrite existing playbook via POST {path}")

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(
            {
                "pack": "preserve-test",
                "version": "1",
                "principles": [],
                "playbooks": [
                    {
                        "slug": "custom-approved",
                        "title": "Bundled Default Title",
                        "domain": "general",
                        "steps": ["bundled step"],
                        "checks": ["bundled check"],
                    },
                    {
                        "slug": "custom-draft",
                        "title": "Bundled Draft Title",
                        "domain": "general",
                        "steps": ["bundled draft step"],
                        "checks": ["bundled draft check"],
                    },
                ],
            },
            tf,
        )
        tmp_pack = tf.name

    monkeypatch.setattr(vault, "api_get", fake_get)
    monkeypatch.setattr(vault, "api_post", fake_post)
    try:
        vault.cmd_seed(
            SimpleNamespace(pack=tmp_pack, dry_run=False, approve=True, provenance="rev"),
            {"base_url": "http://example.invalid", "token": "t"},
        )
    finally:
        Path(tmp_pack).unlink(missing_ok=True)

    out = json.loads(capsys.readouterr().out)
    assert out["playbooks"] == {"written": 0, "skipped": 2, "approved": 1}
    assert posts == [("/playbooks/custom-draft/approve", {"approved_by": "rev"})]
    assert playbooks_store["custom-approved"]["title"] == "Custom Local Title"
    assert playbooks_store["custom-draft"]["title"] == "Custom Draft Title"
    assert playbooks_store["custom-draft"]["status"] == "approved"


# ---------------------------------------------------------------------------
# 4. vault graduate & vault snapshot CLI
# ---------------------------------------------------------------------------


def test_vault_graduate_encodes_id_and_sends_exact_payload(vault, monkeypatch, capsys):
    seen = {}

    def fake_post(cfg, path, payload, idempotent=False):
        seen.update(path=path, payload=payload, idempotent=idempotent)
        return {"ok": True, "note_id": "ns/note?1", "enforced_by": payload["enforced_by"]}

    monkeypatch.setattr(
        vault,
        "load_config",
        lambda: {"base_url": "http://example.invalid", "token": "t"},
    )
    monkeypatch.setattr(vault, "api_post", fake_post)
    note_id = "ns/note?1"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vault",
            "graduate",
            note_id,
            "--enforced-by",
            "tests/test_rule.py::test_invariant",
            "--reason",
            "Covered by CI gate",
            "--reviewed-by",
            "maintainer",
        ],
    )

    vault.main()

    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert seen["path"] == f"/admin/notes/{quote(note_id, safe='')}/graduate"
    assert seen["idempotent"] is True
    assert seen["payload"] == {
        "enforced_by": "tests/test_rule.py::test_invariant",
        "reason": "Covered by CI gate",
        "reviewed_by": "maintainer",
    }


@pytest.mark.parametrize(
    ("server_payload", "expected_count"),
    [
        ({"count": 3, "snapshot": "=== a | principle | ts | ===\n# A\nbody\n"}, 3),
        ({"notes": [{"id": "n1"}, {"id": "n2"}]}, 2),
    ],
)
def test_vault_snapshot_writes_file_and_reports_count(
    vault, monkeypatch, tmp_path: Path, capsys, server_payload, expected_count
):
    seen = {}

    def fake_get(cfg, path, params=None):
        seen.update(path=path, params=params)
        return server_payload

    monkeypatch.setattr(
        vault,
        "load_config",
        lambda: {"base_url": "http://example.invalid", "token": "t"},
    )
    monkeypatch.setattr(vault, "api_get", fake_get)
    out_file = tmp_path / "nested" / "dir" / "snapshot.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vault",
            "snapshot",
            "--scope",
            "my-repo",
            "--categories",
            "principle,lesson",
            "--max-notes",
            "50",
            "--max-body-chars",
            "1200",
            "--out",
            str(out_file),
        ],
    )

    vault.main()

    summary = json.loads(capsys.readouterr().out)
    assert summary == {"out": str(out_file), "notes": expected_count}
    assert seen == {
        "path": "/lint/snapshot",
        "params": {
            "scope": "my-repo",
            "categories": "principle,lesson",
            "max_notes": 50,
            "max_body_chars": 1200,
        },
    }
    assert out_file.is_file()
    assert json.loads(out_file.read_text(encoding="utf-8")) == server_payload


def test_vault_snapshot_writes_output_with_private_mode(vault, monkeypatch, tmp_path: Path, capsys):
    import os as _os

    open_modes = []
    real_open = vault.os.open

    def spy_open(path, flags, mode=0o777, *args, **kwargs):
        open_modes.append((Path(path).name, mode))
        return real_open(path, flags, mode, *args, **kwargs)

    monkeypatch.setattr(vault.os, "open", spy_open)
    monkeypatch.setattr(vault, "api_get", lambda cfg, path, params=None: {"count": 1, "snapshot": "ok"})
    out_file = tmp_path / "snap_private.json"
    vault.cmd_snapshot(
        SimpleNamespace(
            scope=None,
            categories=None,
            max_notes=None,
            max_body_chars=None,
            out=str(out_file),
        ),
        {"base_url": "http://example.invalid", "token": "t"},
    )
    capsys.readouterr()
    assert ("snap_private.json", 0o600) in open_modes
    assert out_file.is_file()
    if _os.name != "nt":
        assert (out_file.stat().st_mode & 0o777) == 0o600


# ---------------------------------------------------------------------------
# 5. Skill Frontmatter & OSS Cleanliness Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("skill_name", EXPECTED_SKILL_NAMES)
def test_skill_frontmatter_valid_and_concise(skill_name: str):
    skill_md = SKILLS_DIR / skill_name / "SKILL.md"
    assert skill_md.is_file(), f"Missing skill file: {skill_md}"
    meta, _body = _parse_frontmatter(skill_md.read_text(encoding="utf-8"))
    assert meta.get("name") == skill_name
    desc = meta.get("description")
    assert isinstance(desc, str) and desc.strip()
    assert len(desc) <= 200
    assert len(desc) <= 180, (
        f"Skill {skill_name} description is {len(desc)} chars (> 180)"
    )


def test_oss_cleanliness_across_skills_extractor_and_pack():
    # Self-check negative control: ensure scanner detects a planted marker.
    planted = "host=" + "for" + "mm-windows"
    assert _find_forbidden_markers(planted) != []

    targets = [
        *[SKILLS_DIR / name / "SKILL.md" for name in EXPECTED_SKILL_NAMES],
        SKILLS_DIR / "vault-meditate" / "references" / "agents.md",
        EXTRACTOR_PATH,
        PACK_PATH,
    ]
    for path in targets:
        assert path.is_file(), f"Missing target file: {path}"
        hits = _find_forbidden_markers(path.read_text(encoding="utf-8"))
        assert hits == [], f"Forbidden personal/private markers {hits} found in {path}"
