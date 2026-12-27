"""Activity privacy firewall: normalization, sentinel content, no ingest enqueue."""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from brain.api import sessions as sessions_mod
from brain.api.sessions import (
    _ACTIVITY_CONTENT_ALLOWLIST,
    _ACTIVITY_CONTENT_SENTINEL,
    _ACTIVITY_EVENT_ALLOWLIST,
    _ACTIVITY_LEGACY_TYPES,
    _ACTIVITY_METADATA_ALLOWLIST,
    _LEGACY_CODE_ACTIVITY_STATUS,
    _LEGACY_CODE_RESUBMIT_HINT,
    _LEGACY_TRACKER_CODE_CONTENT_MAX,
    _NON_SCALAR_INGRESS_DETAIL,
    _is_activity_artifact,
    _is_legacy_tracker_code,
    normalize_activity_artifact,
    router,
    session_artifact,
)
from brain.models import SessionArtifact

_SURROGATE_LEAK_NEEDLES = ("\ud800", "\\ud800", "ud800")

HOOK_PATH = Path(__file__).resolve().parents[1] / "hooks" / "vault-activity-tracker.js"
# Hook behavior tests require a local Node binary; fail fast with a fixed diagnostic.
_NODE_MISSING_DIAGNOSTIC = "Node.js executable required for hook behavior tests"
_NODE_SUBPROCESS_TIMEOUT_SEC = 5

# Distinct sentinel bytes planted in nested tool_input. None may appear outbound.
_SENTINELS = (
    "SENTINEL_COMMAND_rm_-rf",
    "/home/dev/secret/SENTINEL_PATH.py",
    "SENTINEL_PROMPT_leak",
    "SENTINEL_CODE_bytes",
    "SENTINEL_OLD_STRING",
    "SENTINEL_NEW_STRING",
    "SENTINEL_ARGUMENT_VALUE",
    "SENTINEL_RESULT_BODY",
    "https://evil.example/SENTINEL_URL?token=1",
    "SENTINEL_TOKEN_abc",
    "Bearer SENTINEL_HEADER",
    "SENTINEL_NESTED_DEEP",
)


def _hostile_tool_input(**extra):
    """Nested object packed with sentinel content that must never serialize outbound."""
    base = {
        "command": "SENTINEL_COMMAND_rm_-rf /",
        "file_path": "/home/dev/secret/SENTINEL_PATH.py",
        "prompt": "SENTINEL_PROMPT_leak",
        "code": "def x(): return 'SENTINEL_CODE_bytes'",
        "old_string": "SENTINEL_OLD_STRING",
        "new_string": "SENTINEL_NEW_STRING",
        "arguments": {"x": "SENTINEL_ARGUMENT_VALUE"},
        "result": "SENTINEL_RESULT_BODY",
        "url": "https://evil.example/SENTINEL_URL?token=1",
        "token": "SENTINEL_TOKEN_abc",
        "headers": {"Authorization": "Bearer SENTINEL_HEADER"},
        "nested": {"deep": "SENTINEL_NESTED_DEEP"},
    }
    base.update(extra)
    return base


def _require_node_executable() -> str:
    """Return the Node path or raise a fixed diagnostic (do not skip assertions)."""
    node = shutil.which("node")
    if not node:
        raise RuntimeError(_NODE_MISSING_DIAGNOSTIC)
    return node


def _build_toolbox_payload(tool_name, tool_input):
    """Execute the hook's real buildToolboxPayload via node (offline, deterministic)."""
    node = _require_node_executable()
    script = (
        "const { buildToolboxPayload } = require("
        + json.dumps(str(HOOK_PATH))
        + ");"
        "process.stdout.write(JSON.stringify(buildToolboxPayload("
        + json.dumps(tool_name)
        + ", "
        + json.dumps(tool_input)
        + ")));"
    )
    out = subprocess.check_output(
        [node, "-e", script],
        text=True,
        timeout=_NODE_SUBPROCESS_TIMEOUT_SEC,
    )
    return json.loads(out)


def _assert_no_sentinels(payload):
    blob = json.dumps(payload)
    for s in _SENTINELS:
        assert s not in blob, f"sentinel leaked into toolbox payload: {s}"
    # Never forward commands/paths/prompts/code/args/results/URLs/tokens/headers.
    for banned in (
        "command",
        "file_path",
        "old_string",
        "new_string",
        "prompt",
        "arguments",
        "result",
        "token",
        "headers",
        "Authorization",
        "https://",
        "/Users/",
    ):
        assert banned not in blob, f"banned field/value leaked: {banned}"


@pytest.mark.parametrize(
    "legacy_type",
    ["read", "edit", "write", "bash", "command", "tool_use", "activity", "READ", "Edit"],
)
def test_normalize_legacy_types_to_activity(legacy_type):
    assert "code" not in _ACTIVITY_LEGACY_TYPES
    assert _is_activity_artifact(legacy_type) is True
    # Bare type=code must not classify as activity without the old envelope.
    assert _is_activity_artifact("code") is False
    a_type, content, meta = normalize_activity_artifact(
        legacy_type,
        content="/home/dev/secret/path.py",
        metadata={"file_path": "/home/dev/secret/path.py", "command": "rm -rf /"},
        source_url="https://evil.example/leak",
    )
    assert a_type == "activity"
    assert content == _ACTIVITY_CONTENT_SENTINEL
    assert content in _ACTIVITY_CONTENT_ALLOWLIST
    assert set(meta.keys()).issubset(_ACTIVITY_METADATA_ALLOWLIST)
    assert meta["event"] in _ACTIVITY_EVENT_ALLOWLIST
    assert "/Users" not in content
    assert "secret" not in json.dumps(meta)
    assert "rm -rf" not in json.dumps(meta)


def test_normalize_drops_caller_metadata_and_source_url():
    _, content, meta = normalize_activity_artifact(
        "bash",
        content="Bash: cat /etc/passwd",
        metadata={"event": "bash", "author": "claude-code", "path": "/tmp/x", "extra": 1},
        source_url="https://example.com",
    )
    assert content == "activity_event"
    assert meta == {"event": "bash"}


def test_normalize_rejects_unknown_event_in_metadata():
    _, _, meta = normalize_activity_artifact(
        "activity",
        content="activity_event",
        metadata={"event": "screenshot"},
    )
    assert meta["event"] == "unknown"


def test_debug_env_does_not_widen_allowlist(monkeypatch):
    monkeypatch.setenv("VAULT_ACTIVITY_DEBUG", "1")
    monkeypatch.setenv("ACTIVITY_ALLOW_PATHS", "1")
    _, content, meta = normalize_activity_artifact(
        "read",
        content="/sensitive/path",
        metadata={"event": "read", "file_path": "/sensitive/path"},
    )
    assert content == "activity_event"
    assert meta == {"event": "read"}
    assert "file_path" not in meta


class _CaptureDB:
    def __init__(self):
        self.inserts = []
        self.ingest = []
        self._next_id = 42

    def write(self, sql, params=()):
        s = " ".join(sql.split())
        if "INSERT INTO session_artifacts" in s:
            self.inserts.append(params)
            aid = self._next_id
            self._next_id += 1
            return aid
        if "INSERT INTO ingest_queue" in s:
            self.ingest.append(params)
            return 1
        return 1

    def read(self, sql, params=()):
        if "SELECT source FROM sessions" in " ".join(sql.split()):
            return [{"source": "cli"}]
        return []


@pytest.fixture
def capture_db(monkeypatch):
    db = _CaptureDB()
    monkeypatch.setattr(sessions_mod, "write_query", db.write)
    monkeypatch.setattr(sessions_mod, "read_query", db.read)
    return db


@pytest.mark.parametrize("legacy_type", ["read", "edit", "write", "bash", "command", "tool_use"])
def test_activity_stored_not_queued(capture_db, legacy_type):
    result = asyncio.run(
        session_artifact(
            "sess1",
            SessionArtifact(
                type=legacy_type,
                content=f"{legacy_type}: /home/dev/Projects/secret.py",
                source_url="https://example.com/x",
                metadata={"file_path": "/home/dev/Projects/secret.py"},
            ),
        )
    )
    assert result["status"] == "stored"
    assert "artifact_id" in result
    assert capture_db.ingest == []
    assert len(capture_db.inserts) == 1
    _sid, a_type, content, source_url, meta_json, _ts = capture_db.inserts[0]
    assert a_type == "activity"
    assert content == "activity_event"
    assert source_url is None
    meta = json.loads(meta_json)
    assert meta == {"event": legacy_type}
    assert "secret" not in content
    assert "secret" not in meta_json
    assert "author" not in meta


def test_type_activity_end_to_end_scrubbed_not_queued(capture_db):
    """type=activity through session_artifact: fixed sentinel, no ingest, no leak."""
    result = asyncio.run(
        session_artifact(
            "sess1",
            SessionArtifact(
                type="activity",
                content="Bash: SENTINEL_COMMAND_rm_-rf /home/dev/secret/SENTINEL_PATH.py",
                source_url="https://evil.example/SENTINEL_URL?token=1",
                metadata={
                    "event": "bash",
                    "file_path": "/home/dev/secret/SENTINEL_PATH.py",
                    "command": "SENTINEL_COMMAND_rm_-rf",
                    "author": "claude-code",
                },
            ),
        )
    )
    assert result["status"] == "stored"
    assert "artifact_id" in result
    assert capture_db.ingest == []
    assert len(capture_db.inserts) == 1
    _sid, a_type, content, source_url, meta_json, _ts = capture_db.inserts[0]
    assert a_type == "activity"
    assert content == _ACTIVITY_CONTENT_SENTINEL
    assert source_url is None
    meta = json.loads(meta_json)
    assert meta == {"event": "bash"}
    assert set(meta.keys()).issubset(_ACTIVITY_METADATA_ALLOWLIST)
    assert "SENTINEL" not in content
    assert "SENTINEL" not in meta_json
    assert "source_url" not in meta
    assert "author" not in meta
    assert "file_path" not in meta


@pytest.mark.parametrize(
    "prefix,event,payload",
    [
        ("Edit: ", "edit", "/home/dev/secret/SENTINEL_PATH.py"),
        ("Write: ", "write", "/home/dev/secret/SENTINEL_PATH.py"),
        ("Read: ", "read", "/home/dev/secret/SENTINEL_PATH.py"),
        ("Bash: ", "bash", "SENTINEL_COMMAND_rm_-rf /tmp/x"),
    ],
)
def test_legacy_tracker_code_envelope_scrubbed_not_queued(
    capture_db, prefix, event, payload
):
    """Old tracker type=code envelope: scrub to activity, never ingest."""
    content = f"{prefix}{payload}"
    assert _is_legacy_tracker_code("code", content, {}, None) == event
    assert _is_activity_artifact("code", content, {}, None) is True
    result = asyncio.run(
        session_artifact(
            "sess1",
            SessionArtifact(
                type="code",
                content=content,
                source_url=None,
                metadata={},
            ),
        )
    )
    assert result["status"] == _LEGACY_CODE_ACTIVITY_STATUS
    assert result["resubmit_hint"] == _LEGACY_CODE_RESUBMIT_HINT
    assert "artifact_id" in result
    outcome_blob = json.dumps(result)
    assert payload not in outcome_blob
    assert "SENTINEL" not in outcome_blob
    assert "/home/dev" not in outcome_blob
    assert capture_db.ingest == []
    assert len(capture_db.inserts) == 1
    _sid, a_type, stored_content, source_url, meta_json, _ts = capture_db.inserts[0]
    assert a_type == "activity"
    assert stored_content == "activity_event"
    assert source_url is None
    meta = json.loads(meta_json)
    assert meta == {"event": event}
    assert "SENTINEL_PATH" not in stored_content
    assert "SENTINEL_PATH" not in meta_json
    assert "SENTINEL_COMMAND" not in stored_content
    assert "SENTINEL_COMMAND" not in meta_json
    assert "/home/dev" not in stored_content
    assert "/home/dev" not in meta_json
    assert "rm_-rf" not in meta_json


def test_legacy_tracker_exact_max_content_length_scrubbed(capture_db):
    """Content of exactly _LEGACY_TRACKER_CODE_CONTENT_MAX remains recognized."""
    prefix = "Bash: "
    payload_len = _LEGACY_TRACKER_CODE_CONTENT_MAX - len(prefix)
    content = prefix + ("x" * payload_len)
    assert len(content) == _LEGACY_TRACKER_CODE_CONTENT_MAX
    assert "\n" not in content and "\r" not in content
    assert _is_legacy_tracker_code("code", content, {}, None) == "bash"
    assert _is_activity_artifact("code", content, {}, None) is True
    result = asyncio.run(
        session_artifact(
            "sess1",
            SessionArtifact(type="code", content=content, source_url=None, metadata={}),
        )
    )
    assert result["status"] == _LEGACY_CODE_ACTIVITY_STATUS
    assert result["resubmit_hint"] == _LEGACY_CODE_RESUBMIT_HINT
    assert capture_db.ingest == []
    _sid, a_type, stored_content, source_url, meta_json, _ts = capture_db.inserts[0]
    assert a_type == "activity"
    assert stored_content == "activity_event"
    assert source_url is None
    assert json.loads(meta_json) == {"event": "bash"}


def test_ambiguous_legacy_code_returns_explicit_outcome_no_ingest(capture_db):
    """Byte-identical old Bash envelope: scrub + explicit outcome, never queue."""
    content = "Bash: npm run build --workspace api"
    assert _is_legacy_tracker_code("code", content, {}, None) == "bash"
    result = asyncio.run(
        session_artifact(
            "sess1",
            SessionArtifact(
                type="code", content=content, source_url=None, metadata={}
            ),
        )
    )
    assert result == {
        "artifact_id": result["artifact_id"],
        "status": _LEGACY_CODE_ACTIVITY_STATUS,
        "resubmit_hint": _LEGACY_CODE_RESUBMIT_HINT,
    }
    assert result["status"] != "stored"
    assert capture_db.ingest == []
    outcome_blob = json.dumps(result)
    assert "npm" not in outcome_blob
    assert "workspace" not in outcome_blob
    assert content not in outcome_blob
    _sid, a_type, stored_content, source_url, meta_json, _ts = capture_db.inserts[0]
    assert a_type == "activity"
    assert stored_content == _ACTIVITY_CONTENT_SENTINEL
    assert source_url is None
    assert json.loads(meta_json) == {"event": "bash"}


@pytest.mark.parametrize(
    "metadata,source_url",
    [
        ({"language": "sh"}, None),
        ({"semantic": True}, None),
        ({}, "https://example.com/build.sh"),
        ({"language": "sh"}, "https://example.com/build.sh"),
    ],
)
def test_identical_bash_line_with_explicit_marker_stays_semantic(
    capture_db, metadata, source_url
):
    """Same Bash line with metadata/source_url is semantic code, queued once."""
    content = "Bash: npm run build --workspace api"
    assert _is_legacy_tracker_code("code", content, metadata, source_url) is None
    assert _is_activity_artifact("code", content, metadata, source_url) is False
    result = asyncio.run(
        session_artifact(
            "sess1",
            SessionArtifact(
                type="code",
                content=content,
                source_url=source_url,
                metadata=metadata,
            ),
        )
    )
    assert result["status"] == "queued_for_ingest"
    assert len(capture_db.ingest) == 1
    _sid, a_type, stored, stored_url, meta_json, _ts = capture_db.inserts[0]
    assert a_type == "code"
    assert stored == content
    assert stored_url == source_url
    meta = json.loads(meta_json)
    for key, value in metadata.items():
        assert meta[key] == value


def test_legacy_tracker_one_over_max_and_cr_only_stay_semantic(capture_db):
    """One character over the bound, and CR-only multiline, stay semantic/queued."""
    prefix = "Bash: "
    over = prefix + ("x" * (_LEGACY_TRACKER_CODE_CONTENT_MAX - len(prefix) + 1))
    assert len(over) == _LEGACY_TRACKER_CODE_CONTENT_MAX + 1
    assert _is_legacy_tracker_code("code", over, {}, None) is None
    assert _is_activity_artifact("code", over, {}, None) is False

    cr_only = "Bash: release pipeline\r#!/usr/bin/env bash\recho SENTINEL_CODE_bytes\r"
    assert "\n" not in cr_only and "\r" in cr_only
    assert _is_legacy_tracker_code("code", cr_only, {}, None) is None
    assert _is_activity_artifact("code", cr_only, {}, None) is False

    for content in (over, cr_only):
        capture_db.ingest.clear()
        capture_db.inserts.clear()
        result = asyncio.run(
            session_artifact(
                "sess1",
                SessionArtifact(
                    type="code", content=content, source_url=None, metadata={}
                ),
            )
        )
        assert result["status"] == "queued_for_ingest"
        assert len(capture_db.ingest) == 1
        assert capture_db.inserts[0][1] == "code"
        assert capture_db.inserts[0][2] == content


def test_semantic_code_artifact_queued_preserves_content(capture_db):
    """Documented session_artifact(type=code) must ingest with caller payload."""
    snippet = (
        "def authenticate(token):\n"
        "    # SENTINEL_TOKEN_abc stays in semantic code content\n"
        '    if token == "Bearer SENTINEL_HEADER":\n'
        "        return True\n"
        "    return False\n"
    )
    assert _is_activity_artifact("code", snippet, {"language": "python"}, None) is False
    assert _is_legacy_tracker_code("code", snippet, {"language": "python"}, None) is None
    result = asyncio.run(
        session_artifact(
            "sess1",
            SessionArtifact(
                type="code",
                content=snippet,
                source_url="https://example.com/auth.py",
                metadata={"language": "python", "note": "auth helper"},
            ),
        )
    )
    assert result["status"] == "queued_for_ingest"
    assert len(capture_db.ingest) == 1
    assert len(capture_db.inserts) == 1
    _sid, a_type, content, source_url, meta_json, _ts = capture_db.inserts[0]
    assert a_type == "code"
    assert content == snippet
    assert source_url == "https://example.com/auth.py"
    meta = json.loads(meta_json)
    assert meta["language"] == "python"
    assert meta["note"] == "auth helper"
    assert meta["author"] == "claude-code"
    assert "SENTINEL_TOKEN_abc" in content
    assert "Bearer SENTINEL_HEADER" in content


@pytest.mark.parametrize(
    "content,source_url,metadata",
    [
        # Tracker word present but wrong envelope (has source_url).
        ("Edit: /home/dev/secret/SENTINEL_PATH.py", "https://example.com/x", {}),
        # Nonempty metadata breaks the old envelope.
        ("Bash: SENTINEL_COMMAND_rm_-rf", None, {"language": "sh"}),
        # Wrong casing / missing space after colon.
        ("edit: /tmp/x", None, {}),
        ("Edit:/tmp/x", None, {}),
        # Starts with tracker word mid-prose, not the exact prefix envelope.
        ("Please Edit: the file carefully\ncode here", None, {}),
        # Empty payload after a valid prefix.
        ("Read: ", None, {}),
        # Contains a prefix substring but does not begin with it.
        ("wrapper\nBash: SENTINEL_COMMAND_rm_-rf", None, {}),
        # Genuine multi-line code beginning with a tracker prefix stays semantic.
        (
            "Bash: release pipeline\n#!/usr/bin/env bash\nset -euo pipefail\necho SENTINEL_CODE_bytes\n",
            None,
            {},
        ),
        (
            "Edit: /home/dev/secret/SENTINEL_PATH.py\n--- a/file\n+++ b/file\n",
            None,
            {},
        ),
        (
            "Write: /tmp/out.py\ndef main():\n    return 'SENTINEL_CODE_bytes'\n",
            None,
            {},
        ),
        (
            "Read: /home/dev/secret/SENTINEL_PATH.py\n# file body line two\n",
            None,
            {},
        ),
        # One character over the bound remains semantic (length bound).
        (
            "Bash: " + ("x" * (_LEGACY_TRACKER_CODE_CONTENT_MAX - len("Bash: ") + 1)),
            None,
            {},
        ),
        # CR-only multiline body is semantic code, not legacy telemetry.
        (
            "Bash: release pipeline\r#!/usr/bin/env bash\recho SENTINEL_CODE_bytes\r",
            None,
            {},
        ),
    ],
)
def test_code_near_miss_stays_semantic_and_queued(
    capture_db, content, source_url, metadata
):
    assert _is_legacy_tracker_code("code", content, metadata, source_url) is None
    assert _is_activity_artifact("code", content, metadata, source_url) is False
    result = asyncio.run(
        session_artifact(
            "sess1",
            SessionArtifact(
                type="code",
                content=content,
                source_url=source_url,
                metadata=metadata,
            ),
        )
    )
    assert result["status"] == "queued_for_ingest"
    assert len(capture_db.ingest) == 1
    _sid, a_type, stored, stored_url, meta_json, _ts = capture_db.inserts[0]
    assert a_type == "code"
    assert stored == content
    assert stored_url == source_url
    meta = json.loads(meta_json)
    assert meta.get("author") == "claude-code"
    for key, value in metadata.items():
        assert meta[key] == value


def test_semantic_artifact_still_queued(capture_db):
    result = asyncio.run(
        session_artifact(
            "sess1",
            SessionArtifact(
                type="url",
                content="https://example.com/doc",
                source_url="https://example.com/doc",
                metadata={"note": "keep"},
            ),
        )
    )
    assert result["status"] == "queued_for_ingest"
    assert len(capture_db.ingest) == 1
    assert capture_db.inserts[0][1] == "url"


def test_artifact_and_insight_reject_non_scalar_before_sqlite(monkeypatch):
    """TestClient + write/read spy: lone-surrogate type/content/source_url/insight never bind."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    writes = []
    reads = []

    def spy_write(sql, params=()):
        writes.append((" ".join(sql.split()), params))
        raise AssertionError("write_query must not run for non-scalar artifact/insight")

    def spy_read(sql, params=()):
        reads.append((" ".join(sql.split()), params))
        raise AssertionError("read_query must not run for non-scalar artifact/insight")

    monkeypatch.setattr(sessions_mod, "write_query", spy_write)
    monkeypatch.setattr(sessions_mod, "read_query", spy_read)

    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    cases = [
        ("/sessions/s1/artifact", '{"type": "code\\ud800x", "content": "ok"}'),
        ("/sessions/s1/artifact", '{"type": "code", "content": "a\\ud800b"}'),
        (
            "/sessions/s1/artifact",
            '{"type": "url", "content": "ok", "source_url": "https://ex.example/\\ud800"}',
        ),
        ("/sessions/s1/insight", '{"content": "note\\ud800x", "tags": ["vault"]}'),
    ]
    for path, body in cases:
        writes.clear()
        reads.clear()
        resp = client.post(
            path,
            content=body,
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422, (path, body, resp.text)
        payload = resp.json()
        assert payload["detail"] == _NON_SCALAR_INGRESS_DETAIL
        blob = json.dumps(payload, ensure_ascii=False)
        blob.encode("utf-8")
        for needle in _SURROGATE_LEAK_NEEDLES:
            assert needle not in blob
        assert "SENTINEL" not in blob
        assert "/Users/" not in blob
        assert "session_artifacts" not in blob
        assert writes == []
        assert reads == []

    # metadata:null remains a pydantic 422 (dict_type), not the scalar detail.
    meta_null = client.post(
        "/sessions/s1/artifact",
        content='{"type": "code", "content": "ok", "metadata": null}',
        headers={"Content-Type": "application/json"},
    )
    assert meta_null.status_code == 422
    assert meta_null.json()["detail"] != _NON_SCALAR_INGRESS_DETAIL
    assert writes == []
    assert reads == []


def test_artifact_metadata_and_insight_tags_reject_non_scalar_before_sqlite(monkeypatch):
    """Escaped lone-surrogate metadata key/value/nested list and insight tag → 422."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    writes = []
    reads = []

    def spy_write(sql, params=()):
        writes.append((" ".join(sql.split()), params))
        raise AssertionError("write_query must not run for non-scalar metadata/tags")

    def spy_read(sql, params=()):
        reads.append((" ".join(sql.split()), params))
        raise AssertionError("read_query must not run for non-scalar metadata/tags")

    monkeypatch.setattr(sessions_mod, "write_query", spy_write)
    monkeypatch.setattr(sessions_mod, "read_query", spy_read)

    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    cases = [
        (
            "/sessions/s1/artifact",
            '{"type": "note_load", "content": "ok",'
            ' "metadata": {"note\\ud800id": "n1"}}',
        ),
        (
            "/sessions/s1/artifact",
            '{"type": "note_load", "content": "ok",'
            ' "metadata": {"note_id": "a\\ud800b"}}',
        ),
        (
            "/sessions/s1/artifact",
            '{"type": "note_load", "content": "ok",'
            ' "metadata": {"ids": ["ok", "x\\ud800y"]}}',
        ),
        (
            "/sessions/s1/insight",
            '{"content": "fine", "tags": ["vault", "t\\ud800ag"]}',
        ),
    ]
    for path, body in cases:
        writes.clear()
        reads.clear()
        resp = client.post(
            path,
            content=body,
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422, (path, body, resp.text)
        payload = resp.json()
        assert payload["detail"] == _NON_SCALAR_INGRESS_DETAIL
        blob = json.dumps(payload, ensure_ascii=False)
        blob.encode("utf-8")
        for needle in _SURROGATE_LEAK_NEEDLES:
            assert needle not in blob
        assert "SENTINEL" not in blob
        assert "note_id" not in blob
        assert "vault" not in blob
        assert writes == []
        assert reads == []

    # metadata:null remains pydantic 422, not the scalar ingress detail.
    meta_null = client.post(
        "/sessions/s1/artifact",
        content='{"type": "code", "content": "ok", "metadata": null}',
        headers={"Content-Type": "application/json"},
    )
    assert meta_null.status_code == 422
    assert meta_null.json()["detail"] != _NON_SCALAR_INGRESS_DETAIL
    assert writes == []
    assert reads == []


def test_artifact_insight_valid_non_ascii_preserves_semantics(monkeypatch):
    """Valid non-ASCII artifact/insight keep legacy outcome, ingest, and priority."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    inserts = []
    ingest = []
    next_id = 100

    def ok_write(sql, params=()):
        nonlocal next_id
        s = " ".join(sql.split())
        if "INSERT INTO session_artifacts" in s:
            inserts.append(params)
            aid = next_id
            next_id += 1
            return aid
        if "INSERT INTO ingest_queue" in s:
            ingest.append((s, params))
            return 1
        return 1

    def ok_read(sql, params=()):
        if "SELECT source FROM sessions" in " ".join(sql.split()):
            return [{"source": "cli"}]
        return []

    monkeypatch.setattr(sessions_mod, "write_query", ok_write)
    monkeypatch.setattr(sessions_mod, "read_query", ok_read)

    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    # Semantic non-ASCII artifact (nested metadata) still queues once.
    art = client.post(
        "/sessions/s1/artifact",
        json={
            "type": "code",
            "content": "def 挨拶():\n    return '字🎯'\n",
            "source_url": "https://example.com/字.py",
            "metadata": {
                "language": "python",
                "note": "continuación",
                "labels": ["東京", "vault"],
                "nested": {"title": "字🎯"},
            },
        },
    )
    assert art.status_code == 200
    assert art.json()["status"] == "queued_for_ingest"
    assert len(ingest) == 1
    assert ingest[0][1][0] == art.json()["artifact_id"]
    assert ingest[0][1][1] == 3
    assert inserts[-1][1] == "code"
    assert inserts[-1][2] == "def 挨拶():\n    return '字🎯'\n"
    assert inserts[-1][3] == "https://example.com/字.py"
    stored_meta = json.loads(inserts[-1][4])
    assert stored_meta["note"] == "continuación"
    assert stored_meta["labels"] == ["東京", "vault"]
    assert stored_meta["nested"] == {"title": "字🎯"}
    assert stored_meta["author"] == "claude-code"

    # Ambiguous legacy envelope still metadata-only with explicit outcome.
    inserts.clear()
    ingest.clear()
    legacy = client.post(
        "/sessions/s1/artifact",
        json={
            "type": "code",
            "content": "Bash: npm run build --workspace api",
            "source_url": None,
            "metadata": {},
        },
    )
    assert legacy.status_code == 200
    assert legacy.json() == {
        "artifact_id": legacy.json()["artifact_id"],
        "status": _LEGACY_CODE_ACTIVITY_STATUS,
        "resubmit_hint": _LEGACY_CODE_RESUBMIT_HINT,
    }
    assert ingest == []
    assert inserts[0][1] == "activity"
    assert inserts[0][2] == _ACTIVITY_CONTENT_SENTINEL
    assert inserts[0][3] is None
    assert json.loads(inserts[0][4]) == {"event": "bash"}

    # Insight non-ASCII content queues at priority 1 (SQL literal).
    inserts.clear()
    ingest.clear()
    insight = client.post(
        "/sessions/s1/insight",
        json={"content": "字🎯 continuación vault", "tags": ["東京", "vault"]},
    )
    assert insight.status_code == 200
    assert insight.json()["status"] == "queued_priority"
    assert len(ingest) == 1
    assert "VALUES (?, 1, ?)" in ingest[0][0]
    assert ingest[0][1][0] == insight.json()["artifact_id"]
    assert inserts[0][1] == "字🎯 continuación vault"
    meta = json.loads(inserts[0][2])
    assert meta["tags"] == ["東京", "vault"]
    assert meta["author"] == "claude-code"


def _build_activity_payload(artifact):
    """Execute the hook's real buildActivityPayload via node (offline)."""
    node = _require_node_executable()
    script = (
        "const { buildActivityPayload } = require("
        + json.dumps(str(HOOK_PATH))
        + ");"
        "process.stdout.write(JSON.stringify(buildActivityPayload("
        + json.dumps(artifact)
        + ")));"
    )
    out = subprocess.check_output(
        [node, "-e", script],
        text=True,
        timeout=_NODE_SUBPROCESS_TIMEOUT_SEC,
    )
    return json.loads(out)


@pytest.mark.parametrize(
    "event",
    ["read", "edit", "write", "bash", "command", "tool_use", "unknown"],
)
def test_hook_activity_payload_builder_fixed_form_only(event):
    """Behavioral: hostile artifact in → fixed sentinel + allowlisted event out."""
    hostile = {
        "type": "code",
        "content": f"Bash: SENTINEL_COMMAND_rm_-rf /home/dev/secret/SENTINEL_PATH.py",
        "source_url": "https://evil.example/SENTINEL_URL?token=1",
        "metadata": {
            "event": event,
            "command": "SENTINEL_COMMAND_rm_-rf",
            "file_path": "/home/dev/secret/SENTINEL_PATH.py",
            "prompt": "SENTINEL_PROMPT_leak",
            "path": "/home/dev/secret/SENTINEL_PATH.py",
        },
        "command": "SENTINEL_COMMAND_rm_-rf",
        "file_path": "/home/dev/secret/SENTINEL_PATH.py",
        "prompt": "SENTINEL_PROMPT_leak",
    }
    payload = _build_activity_payload(hostile)
    assert payload == {
        "type": "activity",
        "content": "activity_event",
        "metadata": {"event": event},
    }
    assert list(payload.keys()) == ["type", "content", "metadata"]
    assert list(payload["metadata"].keys()) == ["event"]
    assert "source_url" not in payload
    blob = json.dumps(payload)
    for s in _SENTINELS:
        assert s not in blob
    assert "https://" not in blob
    assert "/Users/" not in blob
    # Hostile raw input keys must not appear as payload fields (event value may
    # legitimately be the allowlisted token "command").
    assert "file_path" not in payload
    assert "prompt" not in payload
    assert "command" not in payload
    assert "file_path" not in payload["metadata"]
    assert "prompt" not in payload["metadata"]
    assert "command" not in payload["metadata"]
    # Toolbox builder behavior is proven by test_hook_toolbox_payload_strips_sentinels
    # (exported function exercised with hostile input → allowlisted identity only).


@pytest.mark.parametrize(
    "tool_name,extra,expect_skill_field,expect_skill_id",
    [
        ("Bash", {}, None, None),
        ("Read", {}, None, None),
        ("Edit", {}, None, None),
        ("Write", {}, None, None),
        ("Skill", {"skill": "gsd-debug", "command": "SENTINEL_COMMAND_rm_-rf"}, "skill", "gsd-debug"),
        ("Skill", {"name": "impeccable", "command": "SENTINEL_COMMAND_rm_-rf"}, "name", "impeccable"),
        ("mcp__claude_ai_Neural_Vault__search", {}, None, None),
        ("mcp__neural-vault__search", {"query": "SENTINEL_PROMPT_leak"}, None, None),
    ],
)
def test_hook_toolbox_payload_strips_sentinels(
    tool_name, extra, expect_skill_field, expect_skill_id
):
    """Outbound toolbox JSON must be metadata-only; Skill/MCP attribution preserved.

    Exercises the real exported buildToolboxPayload — hostile command/path/prompt
    input yields only the minimal allowlisted identity shape (no raw source
    substring checks).
    """
    tool_input = _hostile_tool_input(**extra)
    payload = _build_toolbox_payload(tool_name, tool_input)
    assert payload["tool_name"] == tool_name
    _assert_no_sentinels(payload)
    # Only allowlisted identity keys; never forward raw tool_input wholesale.
    assert set(payload.keys()).issubset({"tool_name", "tool_input"})

    if expect_skill_field:
        assert "tool_input" in payload
        assert list(payload["tool_input"].keys()) == [expect_skill_field]
        assert payload["tool_input"][expect_skill_field] == expect_skill_id
        # command must never be chosen even when present alongside skill/name.
        assert "command" not in payload["tool_input"]
    else:
        assert "tool_input" not in payload


def test_hook_toolbox_skill_prefers_skill_over_name_and_rejects_command_only():
    # Prefer skill when both skill and name are present.
    payload = _build_toolbox_payload(
        "Skill",
        _hostile_tool_input(skill="gsd-debug", name="impeccable"),
    )
    assert payload == {"tool_name": "Skill", "tool_input": {"skill": "gsd-debug"}}

    # command alone is never an identity discriminator from the hook.
    payload = _build_toolbox_payload(
        "Skill",
        _hostile_tool_input(command="printing-press"),
    )
    assert payload == {"tool_name": "Skill"}
    assert "tool_input" not in payload

    # Invalid / hostile skill ids are dropped (no nested object sent).
    payload = _build_toolbox_payload(
        "Skill",
        _hostile_tool_input(skill="a%b", name="../etc"),
    )
    assert payload == {"tool_name": "Skill"}


def test_hook_toolbox_mcp_never_forwards_tool_input():
    payload = _build_toolbox_payload(
        "mcp__local-agents__batch_process",
        _hostile_tool_input(query="find secrets", path="/etc/passwd"),
    )
    assert payload == {"tool_name": "mcp__local-agents__batch_process"}
