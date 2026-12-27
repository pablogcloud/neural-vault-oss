"""Tests for Phase 1 gaps: review queue, provenance usage API, MCP discovery, and selfhost viewer."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from brain import database, migrate
from brain.main import app


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    db_path = tmp_path / "brain.db"
    monkeypatch.setattr(database, "DB_PATH", db_path)
    monkeypatch.setattr(migrate, "DB_PATH", db_path)
    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    monkeypatch.delenv("VAULT_APPROVAL_MODE", raising=False)
    migrate.init_schema()
    # Ensure vec_chunks_v2 exists for ingest/search tests on machines without sqlite-vec.
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE IF NOT EXISTS vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding TEXT)"
    )
    conn.commit()
    conn.close()
    return db_path


def _insert_note(
    db_path: Path,
    note_id: str,
    title: str,
    body: str,
    *,
    category: str = "solution",
    provenance: str = "codex",
    review_status: str = "approved",
    tags: list[str] | None = None,
):
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    tags_list = tags or []
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """INSERT INTO notes
             (id, title, category, body, tags, strength, created_at, updated_at,
              provenance, review_status)
           VALUES (?, ?, ?, ?, ?, 5.0, ?, ?, ?, ?)""",
        (note_id, title, category, body, json.dumps(tags_list), now, now, provenance, review_status),
    )
    conn.execute(
        "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
        (note_id, title, body, " ".join(tags_list)),
    )
    conn.commit()
    conn.close()


def test_review_queue_approve_reject_promote_and_recall_gating(isolated_db, monkeypatch):
    monkeypatch.setenv("VAULT_APPROVAL_MODE", "review")
    monkeypatch.setenv("INGEST_CLASSIFIED_TOKEN", "test-ingest-token")
    monkeypatch.setattr("brain.api.ingest.INGEST_CLASSIFIED_TOKEN", "test-ingest-token")
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _t: [0.1] * 8)
    monkeypatch.setattr("brain.api.search.embed", lambda _t: [0.1] * 8)

    client = TestClient(app)

    # Ingest in review mode -> starts pending EVEN if caller tries to pass review_status="approved".
    r = client.post(
        "/ingest/classified",
        headers={"Authorization": "Bearer test-ingest-token"},
        json={
            "content_hash": "hash_pending_001",
            "title": "Fix quantum widget race condition",
            "body": "Always acquire the quantum_widget_mutex before flushing caches.",
            "primary_tag": "kind:solution",
            "review_status": "approved",
            "metadata": {"provenance": "claude-code"},
        },
    )
    assert r.status_code == 200, r.text
    note_id = r.json()["note_id"]

    # Pending note is hidden from GET /notes/{id} by default, visible with include_pending=1.
    assert client.get(f"/notes/{note_id}").status_code == 404
    inc = client.get(f"/notes/{note_id}?include_pending=true")
    assert inc.status_code == 200
    assert inc.json()["review_status"] == "pending"

    # Pending note is hidden from /search/v2 and /stuck/check.
    s = client.post(
        "/search/v2",
        json={"query": "quantum_widget_mutex race condition", "limit": 5},
    )
    assert s.status_code == 200
    assert all(item["note_id"] != note_id for item in s.json().get("results", []))

    stuck = client.post(
        "/stuck/check",
        json={
            "session_id": "s-review-test",
            "caller_source": "codex-test",
            "events": [
                {"tool_name": "bash", "error_sig": "quantum_widget_mutex", "succeeded": False},
                {"tool_name": "bash", "error_sig": "quantum_widget_mutex", "succeeded": False},
                {"tool_name": "bash", "error_sig": "quantum_widget_mutex", "succeeded": False},
            ],
        },
    )
    assert stuck.status_code == 200
    assert all(item["id"] != note_id for item in stuck.json().get("notes", []))

    # Pending note appears in /review/queue?status=pending.
    q = client.get("/review/queue?status=pending")
    assert q.status_code == 200
    body = q.json()
    assert body["approval_mode"] == "review"
    assert body["counts"]["pending"] == 1
    assert [i["id"] for i in body["items"]] == [note_id]

    # Browser CSRF guard: X-Auth-User without matching Origin -> 403.
    csrf_fail = client.post(
        f"/review/{note_id}/approve",
        json={"promote_to_skill": True},
        headers={"X-Auth-User": "owner", "Origin": "https://evil.example"},
    )
    assert csrf_fail.status_code == 403

    # Approve and promote to skill with matching Origin -> 200.
    ok = client.post(
        f"/review/{note_id}/approve",
        json={"promote_to_skill": True},
        headers={"X-Auth-User": "owner", "Origin": "http://testserver"},
    )
    assert ok.status_code == 200
    assert ok.json()["review_status"] == "approved"
    assert ok.json()["category"] == "skill"
    assert ok.json()["reviewed_by"] == "owner"

    # Now visible in GET /notes/{id} and /search/v2, with conflicting kind:* replaced.
    after_get = client.get(f"/notes/{note_id}")
    assert after_get.status_code == 200
    assert after_get.json()["category"] == "skill"
    assert "kind:skill" in after_get.json()["tags"]
    assert [t for t in after_get.json()["tags"] if t.startswith("kind:")] == ["kind:skill"]

    s2 = client.post(
        "/search/v2",
        json={"query": "quantum_widget_mutex", "limit": 5},
    )
    assert s2.status_code == 200
    assert any(item["note_id"] == note_id for item in s2.json().get("results", []))


def test_reject_soft_retracts_and_blocks_reapproval(isolated_db):
    _insert_note(
        isolated_db,
        "note_reject_1",
        "Noisy scratch note",
        "Temporary debug dump that should not stay in recall.",
        review_status="pending",
    )
    client = TestClient(app)

    rej = client.post(
        "/review/note_reject_1/reject",
        json={"reason": "low signal"},
    )
    assert rej.status_code == 200
    assert rej.json()["review_status"] == "rejected"

    # Row must still exist in notes (never DELETE FROM notes), with retracted_at set.
    conn = sqlite3.connect(str(isolated_db))
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM notes WHERE id = 'note_reject_1'").fetchone()
    chunk = conn.execute("SELECT * FROM chunks WHERE note_id = 'note_reject_1'").fetchone()
    conn.close()
    assert row is not None
    assert row["retracted_at"] is not None
    assert row["retract_reason"] == "low signal"
    assert chunk is None

    # Cannot approve a retracted note (409).
    reapprove = client.post("/review/note_reject_1/approve", json={})
    assert reapprove.status_code == 409


def test_promote_skill_requires_approved_note(isolated_db):
    _insert_note(
        isolated_db,
        "note_pend_skill",
        "Pending procedure",
        "Steps to deploy safely.",
        category="procedure",
        review_status="pending",
    )
    client = TestClient(app)
    assert client.post("/review/note_pend_skill/promote-skill").status_code == 409
    assert client.post("/review/note_pend_skill/approve", json={}).status_code == 200
    prom = client.post("/review/note_pend_skill/promote-skill")
    assert prom.status_code == 200
    assert prom.json()["category"] == "skill"
    assert "kind:skill" in prom.json()["tags"]


def test_provenance_note_usage_and_workspace_activity(isolated_db):
    _insert_note(
        isolated_db,
        "note_prov_1",
        "Caddy redir two-arg pitfall",
        "Always write redir * /viewer/ 302 inside Caddy handle blocks.",
        category="solution",
        provenance="claude-code",
    )
    _insert_note(
        isolated_db,
        "note_prob_1",
        "Caddy root returned empty 200",
        "redir /viewer/ 302 treated /viewer/ as a path matcher.",
        category="problem",
        provenance="codex",
    )
    now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    conn = sqlite3.connect(str(isolated_db))
    conn.execute(
        """INSERT INTO links (source_id, target_id, relation, created_at, provenance)
           VALUES ('note_prov_1', 'note_prob_1', 'solution_to', ?, 'manual')""",
        (now,),
    )
    conn.execute(
        """INSERT INTO recall_ledger
             (session_id, caller_source, trigger_kind, query, matched_ids,
              result_count, no_match, latency_ms, created_at)
           VALUES ('s1', 'codex-laptop', 'search_v2', 'caddy redir', '["note_prov_1"]', 1, 0, 12.5, ?),
                  ('s2', 'cursor-laptop', 'stuck_rescue', 'empty 200 caddy', '["note_prov_1"]', 1, 0, 8.2, ?),
                  ('s3', 'codex-laptop', 'search_v2', 'caddy redir', '["note_prov_1"]', 1, 0, 10.0, ?)""",
        (now, now, now),
    )
    conn.execute(
        """INSERT INTO note_outcomes
             (item_type, item_id, helped, agent_id, session_id, reason, tokens_saved_est, created_at)
           VALUES ('note', 'note_prov_1', 1, 'codex-laptop', 's1', 'prevented bug', 650, ?),
                  ('note', 'note_prov_1', 1, 'cursor-laptop', 's2', 'fixed immediately', 420, ?)""",
        (now, now),
    )
    conn.commit()
    conn.close()

    client = TestClient(app)

    usage = client.get("/review/notes/note_prov_1/usage?days=30")
    assert usage.status_code == 200
    u = usage.json()
    assert u["note"]["provenance"] == "claude-code"
    assert u["recalls"]["total"] == 3
    assert u["recalls"]["distinct_agents"] == 2
    assert u["recalls"]["by_agent"] == {"codex-laptop": 2, "cursor-laptop": 1}
    assert u["outcomes"]["helped_count"] == 2
    assert u["outcomes"]["distinct_helped_agents"] == 2
    assert u["outcomes"]["tokens_saved_est"] == 1070
    assert u["links"]["outgoing"][0]["relation"] == "solution_to"
    assert u["links"]["outgoing"][0]["note_id"] == "note_prob_1"

    act = client.get("/review/activity?days=30")
    assert act.status_code == 200
    a = act.json()
    assert a["notes_by_provenance"]["claude-code"] == 1
    assert a["notes_by_provenance"]["codex"] == 1
    assert a["recall_events"]["total"] == 3
    assert a["recall_events"]["matched"] == 3
    assert a["top_recalled_notes"][0]["note_id"] == "note_prov_1"
    assert a["top_recalled_notes"][0]["recalled_by_agent"] == {
        "codex-laptop": 2,
        "cursor-laptop": 1,
    }
    assert a["outcome_summary"]["helped"] == 2
    assert a["outcome_summary"]["tokens_saved_est"] == 1070


def test_mcp_discovery_endpoint(monkeypatch):
    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    monkeypatch.setenv("NEURAL_VAULT_PUBLIC_URL", "https://vault.example.org")
    client = TestClient(app)
    r = client.get("/.well-known/mcp.json")
    assert r.status_code == 200
    data = r.json()
    assert data["name"] == "Neural Vault"
    assert data["url"] == "https://vault.example.org/mcp"
    assert data["capabilities"]["review_queue"] is True
    assert data["capabilities"]["stuck_rescue"] is True
    assert "token" not in json.dumps(data).lower() or "<token>" in json.dumps(data).lower()


def test_caddyfile_viewer_and_deploy_redir_fixed():
    viewer_caddy = (ROOT / "selfhost" / "Caddyfile.viewer").read_text(encoding="utf-8")
    assert "redir /viewer/ 302" not in viewer_caddy
    assert viewer_caddy.count("{") == viewer_caddy.count("}")
    assert "forward_auth brain:8100" in viewer_caddy
    assert "uri /auth/verify" in viewer_caddy
    assert "handle /viewer-review/*" in viewer_caddy
    assert "rewrite * /review/graph" in viewer_caddy
    assert "path /.well-known/mcp.json" in viewer_caddy
    assert viewer_caddy.rindex('respond "Unauthorized" 401') > viewer_caddy.rindex("reverse_proxy")


def test_personal_app_bearer_auth_gate_protects_api_and_keeps_health_public(isolated_db, monkeypatch):
    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    monkeypatch.setenv("VAULT_API_TOKEN", "oss-app-secret-token-0123456789")
    client = TestClient(app)

    # Public probes stay reachable without Bearer token.
    assert client.get("/health").status_code == 200
    assert client.get("/.well-known/mcp.json").status_code == 200
    assert client.get("/login").status_code == 200

    # Protected endpoints fail closed without Bearer token.
    assert client.post("/search/v2", json={"query": "hello", "limit": 1}).status_code == 401
    assert client.get("/review/queue").status_code == 401

    # Valid Bearer token grants access.
    ok = client.get(
        "/review/queue",
        headers={"Authorization": "Bearer oss-app-secret-token-0123456789"},
    )
    assert ok.status_code == 200


def test_review_endpoints_require_bearer_when_vault_api_token_set(isolated_db, monkeypatch):
    monkeypatch.setenv("VAULT_API_TOKEN", "secret-personal-token-0123456789")
    client = TestClient(app)
    assert client.get("/review/queue").status_code == 401
    assert client.get("/review/activity").status_code == 401
    assert client.get("/review/graph").status_code == 401
    ok = client.get(
        "/review/queue",
        headers={"Authorization": "Bearer secret-personal-token-0123456789"},
    )
    assert ok.status_code == 200


def test_pending_note_does_not_crowd_out_approved_search_hit(isolated_db, monkeypatch):
    monkeypatch.setattr("brain.api.search.embed", lambda _t: [0.1] * 8)
    # Insert 5 pending notes (more than pool_size = limit * 3 = 3) ahead of 1 approved hit
    # in BOTH BM25 and vector channels.
    for idx in range(5):
        _insert_note(
            isolated_db,
            f"note_pending_top_{idx}",
            "Zirconium cache flush zirconium cache flush",
            "zirconium_token zirconium_token zirconium_token",
            review_status="pending",
        )
    _insert_note(
        isolated_db,
        "note_approved_hit",
        "Zirconium cache flush procedure",
        "Use zirconium_token safely.",
        review_status="approved",
    )
    vec_candidates = [
        (f"note_pending_top_{idx}", 0.1 + idx * 0.01) for idx in range(5)
    ] + [("note_approved_hit", 0.8)]
    monkeypatch.setattr(
        "brain.api.search._vec_knn",
        lambda _conn, _emb, k: vec_candidates[:k],
    )
    client = TestClient(app)
    r = client.post("/search/v2", json={"query": "zirconium_token", "limit": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["no_match"] is False
    results = body.get("results", [])
    assert len(results) == 1
    assert results[0]["note_id"] == "note_approved_hit"
    # Raw vector diagnostic must reflect the approved hit (1 - 0.8^2/2 = 0.68), not pending hits (~0.995).
    assert body["top_raw_vec_sim"] == pytest.approx(0.68, abs=1e-4)


def test_unicode_note_id_usage_and_live_viewer_graph(isolated_db):
    uid = "note_caf\u00e9_1"
    _insert_note(
        isolated_db,
        uid,
        "Caf\u00e9 deployment guide",
        "Steps for caf\u00e9 service.",
        provenance="codex",
        review_status="approved",
    )
    _insert_note(
        isolated_db,
        "note_hidden_pending",
        "Pending draft",
        "Should not appear in live viewer graph.",
        review_status="pending",
    )
    now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    conn = sqlite3.connect(str(isolated_db))
    conn.execute(
        """INSERT INTO recall_ledger
             (session_id, caller_source, trigger_kind, query, matched_ids,
              result_count, no_match, latency_ms, created_at)
           VALUES ('s-u', 'claude-code', 'search_v2', 'cafe', ?, 1, 0, 5.0, ?)""",
        (json.dumps([uid]), now),
    )
    conn.commit()
    conn.close()

    client = TestClient(app)
    usage = client.get(f"/review/notes/{uid}/usage?days=30")
    assert usage.status_code == 200
    assert usage.json()["recalls"]["total"] == 1
    assert usage.json()["recalls"]["by_agent"] == {"claude-code": 1}

    graph = client.get("/review/graph")
    assert graph.status_code == 200
    g = graph.json()
    node_ids = {n["id"] for n in g["nodes"]}
    assert uid in node_ids
    assert "note_hidden_pending" not in node_ids
    assert g["meta"]["schema_version"] == 1
    assert g["meta"]["categories"] == {"solution": 1}
    node_u = next(n for n in g["nodes"] if n["id"] == uid)
    assert node_u["created"] is not None
    assert "expiry" in node_u

    viewer = (ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
    assert "escapeHtml(String(data.label || ''))" in viewer


def test_lesson_capture_review_mode_defers_and_materializes_pattern_once(isolated_db, monkeypatch):
    from fastapi import FastAPI
    from brain.api import lessons, patterns, review
    from brain.auth_company import AuthContext

    monkeypatch.setenv("VAULT_APPROVAL_MODE", "review")
    monkeypatch.delenv("COMPANY_VAULT", raising=False)
    monkeypatch.delenv("VAULT_API_TOKEN", raising=False)
    monkeypatch.setattr(
        lessons, "require_auth", lambda _req: AuthContext(role="admin", profile=None)
    )
    mini = FastAPI()
    mini.include_router(lessons.router)
    mini.include_router(patterns.router)
    mini.include_router(review.router)
    client = TestClient(mini)

    cap = client.post(
        "/lessons/capture",
        json={
            "kind": "lesson",
            "title": "Check migrations first",
            "content": "Always verify alembic migrations before deploying brain services.",
            "applies_to": "deploy",
            "confidence": 0.85,
            "tags": ["provenance:codex"],
        },
    )
    assert cap.status_code == 200
    note_id = cap.json()["note_id"]

    # While pending, the lesson_rule pattern is not active yet.
    pats_pending = client.get("/patterns/", params={"type": "lesson_rule"}).json()
    assert not any("alembic migrations" in p["description"] for p in pats_pending)

    # First approval materializes the deferred pattern with the requested confidence.
    app1 = client.post(f"/review/{note_id}/approve", json={})
    assert app1.status_code == 200
    pats_after = client.get("/patterns/", params={"type": "lesson_rule"}).json()
    matched = [p for p in pats_after if "alembic migrations" in p["description"]]
    assert len(matched) == 1
    assert matched[0]["confidence"] == 0.85
    ev1 = json.loads(matched[0]["evidence"])
    assert len(ev1) == 1
    assert ev1[0]["applies_to"] == "deploy"

    # Retrying approve must not duplicate evidence or bump confidence.
    app2 = client.post(f"/review/{note_id}/approve", json={})
    assert app2.status_code == 200
    pats_retry = client.get("/patterns/", params={"type": "lesson_rule"}).json()
    matched_retry = [p for p in pats_retry if "alembic migrations" in p["description"]]
    assert len(matched_retry) == 1
    assert matched_retry[0]["confidence"] == 0.85
    assert len(json.loads(matched_retry[0]["evidence"])) == 1

    # Rejecting a pending lesson deletes its deferred row and never creates a pattern.
    cap2 = client.post(
        "/lessons/capture",
        json={
            "kind": "lesson",
            "title": "Bad rule",
            "content": "Never run unit tests before shipping production images.",
            "confidence": 0.9,
        },
    )
    assert cap2.status_code == 200
    rej_id = cap2.json()["note_id"]
    rej = client.post(f"/review/{rej_id}/reject", json={"reason": "unsafe"})
    assert rej.status_code == 200
    pats_rej = client.get("/patterns/", params={"type": "lesson_rule"}).json()
    assert not any("Never run unit tests" in p["description"] for p in pats_rej)
    conn = sqlite3.connect(str(isolated_db))
    rem = conn.execute(
        "SELECT COUNT(*) FROM pending_lesson_rules WHERE note_id = ?", (rej_id,)
    ).fetchone()[0]
    conn.close()
    assert rem == 0


def test_vec_knn_preferred_fallback_preserves_unpadded_pool_size():
    from brain.utils.vec_knn import vec_knn

    attempted_k: list[int] = []

    class _FakeCursor:
        def __init__(self, rows):
            self._rows = rows

        def fetchall(self):
            return self._rows

    class _FakeConn:
        def execute(self, _sql, params):
            kk = params[1]
            attempted_k.append(kk)
            if kk > 9:
                raise sqlite3.OperationalError("unknown error")
            return _FakeCursor([(f"n{i}", 0.1 * i) for i in range(1, kk + 1)])

    rows = vec_knn(_FakeConn(), [0.1] * 8, 11, preferred_fallbacks=(9,))
    assert attempted_k == [11, 9]
    assert len(rows) == 9
    assert rows[-1][0] == "n9"


def test_viewer_provenance_review_panel_and_dither_contract():
    viewer = (ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
    for required in (
        "OutputPass",
        "ShaderPass",
        "BayerDitherShader",
        'id="dp-dither"',
        'id="review-btn"',
        'id="review-drawer"',
        'id="detail-provenance"',
        "openDetachedNoteDetail",
        "include_pending=true",
        "inFlightReviewIds",
        "reviewLoadSeq",
        "/viewer-review/queue",
        "/viewer-review/activity",
        "/viewer-review/notes/",
        "/promote-skill",
        "data-rev-act",
        "data-page-dir",
        "escapeHtml(",
    ):
        assert required in viewer, f"Missing {required} in viewer/index.html"


def test_review_note_detail_reads_rejected_while_ordinary_note_read_stays_404(isolated_db, monkeypatch):
    monkeypatch.setenv("VAULT_APPROVAL_MODE", "review")
    _insert_note(
        isolated_db,
        "note-rejected-detail",
        title="Rejected draft note",
        body="Full body text of the rejected note for audit.",
        category="findings",
        review_status="pending",
    )
    client = TestClient(app)

    # Reject via review endpoint (sets retracted_at + review_status='rejected').
    rej = client.post(
        "/review/note-rejected-detail/reject",
        json={"reason": "off_topic_test", "reviewed_by": "reviewer-a"},
    )
    assert rej.status_code == 200

    # Ordinary note read stays 404 for retracted notes even with include_pending=true.
    ordinary = client.get("/notes/note-rejected-detail", params={"include_pending": "true"})
    assert ordinary.status_code == 404

    # Review-scoped detail read returns full body + rejection metadata.
    detail = client.get("/review/notes/note-rejected-detail")
    assert detail.status_code == 200
    body = detail.json()
    assert body["id"] == "note-rejected-detail"
    assert body["body"] == "Full body text of the rejected note for audit."
    assert body["review_status"] == "rejected"
    assert body["retract_reason"] == "off_topic_test"
    assert body["reviewed_by"] == "reviewer-a"
    assert body["retracted_at"] is not None

    # A note withdrawn outside review (retracted_at set, review_status != 'rejected') stays 404.
    _insert_note(
        isolated_db,
        "note-withdrawn-outside-review",
        title="Withdrawn note",
        body="Secret body withdrawn outside review.",
        category="findings",
        review_status="approved",
    )
    conn = sqlite3.connect(str(isolated_db))
    conn.execute(
        "UPDATE notes SET retracted_at = '2026-12-24T00:00:00Z', retract_reason = 'withdrawn_by_admin' WHERE id = ?",
        ("note-withdrawn-outside-review",),
    )
    conn.commit()
    conn.close()
    assert client.get("/review/notes/note-withdrawn-outside-review").status_code == 404
    assert client.get("/review/notes/note-withdrawn-outside-review/usage").status_code == 404
