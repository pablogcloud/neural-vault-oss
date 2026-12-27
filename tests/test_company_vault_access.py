"""Company-vault read rule: one rule, every read path, fail closed."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import time
import uuid
from datetime import date
from pathlib import Path

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from brain.access import (
    Identity,
    clear_jti_cache,
    note_visible,
    set_today,
    verify_identity,
    visible_notes_sql,
)
from brain.auth_company import configure_company_vault
from brain.profiles import hash_api_key
from tests.test_company_vault_repair import (
    ADMIN,
    _bind_db,
    _company,
    _init_db,
)

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "tests" / "fixtures" / "read-rule-cases.json"
PORTAL = "portal-test-token"
PROFILE = "cvk_profile_reader"
DEAD = "cvk_deactivated_old"
CLOCK = date(2026, 11, 2)
VISIBLE = "noteinternal"
HIDDEN = "notequarantine"

# Routes the card names as note content. The live probe adds any other route
# whose response carries a sentinel.
CONTENT_PATHS = {
    ("POST", "/search"),
    ("GET", "/notes/{note_id}"),
    ("GET", "/search/neighbors/{note_id}"),
    ("GET", "/memory/recall-path/{name}"),
    ("GET", "/memory/notes-by-category"),
    ("GET", "/memory/working-memory"),
    ("GET", "/memory/list-paths"),
    ("POST", "/memory/resolve-context"),
    ("GET", "/links/hubs"),
    ("GET", "/graph"),
    ("POST", "/sessions/start"),
}
NOTE_TOOLS = {
    "search",
    "read_note",
    "preview_notes",
    "graph_neighbors",
    "recall_path",
    "working_memory",
    "list_paths",
}


def _pem_pair():
    private = Ed25519PrivateKey.generate()
    private_pem = private.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    public_pem = private.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return private_pem, public_pem.decode("ascii")


def _claims(identity: dict, *, iat: int, exp: int, aud="neural-vault-org", iss="neural-vault-auth", jti=None):
    body = {
        "iss": iss,
        "aud": aud,
        "sub": identity["sub"],
        "uid": identity.get("uid") or identity["sub"],
        "email": identity.get("email") or (identity["sub"] + "@example.com"),
        "iat": iat,
        "exp": exp,
        "jti": jti or str(uuid.uuid4()),
        "owner": identity["owner"],
        "confidential": identity["confidential"],
        "internal": identity["internal"],
        "projects": identity.get("projects") or [],
        "divisions": identity.get("divisions") or [],
        "reviewProjects": identity.get("reviewProjects") or [],
        "reviewDivisions": identity.get("reviewDivisions") or [],
    }
    return body


def _sign(private_pem, identity, **extra):
    now = int(time.time())
    iat = extra.pop("iat", now)
    exp = extra.pop("exp", now + 60)
    kid = extra.pop("kid", "current")
    alg = extra.pop("alg", "EdDSA")
    claims = _claims(identity, iat=iat, exp=exp, **extra)
    return jwt.encode(claims, private_pem, algorithm=alg, headers={"kid": kid})


def _unsigned(identity):
    now = int(time.time())
    claims = _claims(identity, iat=now, exp=now + 60)
    header = json.dumps({"alg": "none", "kid": "current"}).encode()
    body = json.dumps(claims).encode()

    def pack(raw: bytes) -> str:
        import base64

        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    return pack(header) + "." + pack(body) + "."


def _identity(**flags):
    base = {
        "sub": "emp",
        "uid": "user-emp",
        "email": "emp@example.com",
        "owner": False,
        "confidential": False,
        "internal": True,
        "projects": [],
        "divisions": [],
        "reviewProjects": [],
        "reviewDivisions": [],
    }
    base.update(flags)
    return base


OWNER = _identity(sub="emp-owner", owner=True, confidential=True, internal=True, projects=["A", "B"], divisions=["construction"])
SENIOR = _identity(sub="emp-senior", confidential=True, internal=True, projects=[], divisions=["construction"])
LEAD = _identity(sub="emp-lead", projects=["A", "B"], reviewProjects=["A"], divisions=["construction"], reviewDivisions=["construction"])
MEMBER_A = _identity(sub="emp-a", projects=["A"], divisions=["construction"])
MEMBER_B = _identity(sub="emp-b", projects=["B"], divisions=["construction"])
INTERNAL = _identity(sub="emp-internal", divisions=["construction"])
OUTSIDE = _identity(sub="emp-outside", projects=["Z"], divisions=["construction"])


def _note(note_id, *, state="published", sensitivity="internal", projects=None, division=None, grants=None, valid_until=None, retracted=None):
    title = f"NVTITLE-{note_id}-ZZ"
    body = f"NVBODY-{note_id}-ZZ"
    return {
        "id": note_id,
        "title": title,
        "body": body,
        "publication_state": state,
        "sensitivity": sensitivity,
        "project_ids": json.dumps(projects or []),
        "division": division,
        "reader_grants": json.dumps(grants or []),
        "valid_until": valid_until,
        "retracted_at": retracted,
    }


NOTES = [
    _note(VISIBLE),
    _note(HIDDEN, state="quarantine"),
    _note("noterestricteda", sensitivity="restricted", projects=["A"], division="construction"),
    _note("noterestrictedb", sensitivity="restricted", projects=["B"], division="construction"),
    _note("noteconfidential", sensitivity="confidential", projects=["A"]),
    _note("noteunknown", sensitivity="unknown"),
    _note("notepending", state="pending_veto"),
    _note("notevetoed", state="vetoed"),
    _note("noteexpired", valid_until="2026-11-01"),
    _note("notehr", sensitivity="unknown"),
    _note("notecontract", sensitivity="restricted"),
    _note("noteprojecta", projects=["A"], division="construction"),
    _note("noteseniorother", sensitivity="confidential", projects=["OTHER"]),
    _note("noterettracted", retracted="2026-01-01T00:00:00+00:00"),
]


def _seed(path: Path):
    conn = sqlite3.connect(path)
    now = "2026-11-02T00:00:00+00:00"
    for note in NOTES:
        conn.execute(
            """INSERT INTO notes
                 (id, title, category, body, tags, strength, created_at, updated_at,
                  sensitivity, publication_state, project_ids, division, reader_grants,
                  valid_until, retracted_at)
               VALUES (?, ?, 'general', ?, '[]', 6.0, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                note["id"], note["title"], note["body"], now, now,
                note["sensitivity"], note["publication_state"], note["project_ids"],
                note["division"], note["reader_grants"], note["valid_until"], note["retracted_at"],
            ),
        )
        conn.execute(
            "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, '[]')",
            (note["id"], note["title"], note["body"]),
        )
    conn.execute(
        """INSERT INTO links (source_id, target_id, relation, created_at, effective_strength)
           VALUES (?, ?, 'related_to', ?, 1.0)""",
        (VISIBLE, "noteprojecta", now),
    )
    conn.execute(
        """INSERT INTO paths (name, note_ids, search_query, created_at, last_recalled)
           VALUES ('matrixpath', ?, 'matrix', ?, ?)""",
        (json.dumps([VISIBLE, HIDDEN]), now, now),
    )
    for raw, active, slug in ((PROFILE, 1, "reader"), (DEAD, 0, "gone")):
        conn.execute(
            """INSERT INTO agent_profiles
                 (id, slug, display_name, surface, api_key_hash, key_prefix, active, service, created_at, updated_at)
               VALUES (?, ?, ?, 'chatgpt', ?, ?, ?, 0, ?, ?)""",
            (slug, slug, slug, hash_api_key(raw), raw[:12], active, now, now),
        )
    conn.execute(
        """INSERT INTO sessions (id, source, started_at, ended_at, topics, summary)
           VALUES ('sess-matrix', 'matrix', ?, ?, '[]', 'SESSION-SUMMARY-SENTINEL')""",
        (now, now),
    )
    conn.execute(
        """INSERT INTO session_artifacts (session_id, type, content, created_at)
           VALUES ('sess-matrix', 'url', 'ARTIFACT-BODY-SENTINEL', ?)""",
        (now,),
    )
    conn.commit()
    conn.close()


def _app(monkeypatch, db):
    monkeypatch.setenv("COMPANY_VAULT", "1")
    monkeypatch.setenv("VAULT_API_TOKEN", ADMIN)
    monkeypatch.setenv("COMPANY_VAULT_PORTAL_TOKEN", PORTAL)
    monkeypatch.setattr("brain.api.search.embed", lambda _text: [0.0])
    monkeypatch.setattr("brain.api.search._vec_knn", lambda _conn, _emb, _k: [])
    monkeypatch.setattr("brain.utils.embeddings.embed", lambda _text: [0.0])
    _bind_db(monkeypatch, db)
    from brain.api import (
        admin_notes,
        ingest,
        links,
        lint,
        memory,
        notes,
        patterns,
        personality,
        search,
        sessions,
        taxonomy,
        toolbox,
        workers,
    )

    app = FastAPI()
    for module in (
        search, notes, memory, links, sessions, ingest, admin_notes,
        personality, toolbox, lint, patterns, taxonomy, workers,
    ):
        app.include_router(module.router)
    configure_company_vault(app)
    return app


def _fill(path: str) -> str:
    path = path.replace("{note_id}", VISIBLE).replace("{name}", "matrixpath")
    while "{" in path:
        start = path.index("{")
        end = path.index("}", start)
        path = path[:start] + "matrix" + path[end + 1:]
    return path


def _call(client, method, path, headers=None):
    url = _fill(path)
    if method == "GET":
        return client.get(url, params={"category": "general"}, headers=headers)
    if path.rstrip("/").endswith("/search") and "neighbors" not in path:
        return client.post(url, json={"query": "NVTITLE", "limit": 20}, headers=headers)
    if path.rstrip("/").endswith("/sessions/start"):
        return client.post(url, json={"source": "matrix"}, headers=headers)
    if path.rstrip("/").endswith("/resolve-context"):
        return client.post(url, json={"query": "NVTITLE-noteinternal-ZZ"}, headers=headers)
    return client.post(url, json={}, headers=headers)


def _tokens(note_id: str) -> tuple[str, str]:
    return f"NVTITLE-{note_id}-ZZ", f"NVBODY-{note_id}-ZZ"


@pytest.fixture
def client(tmp_path, monkeypatch):
    set_today(CLOCK)
    clear_jti_cache()
    private, public = _pem_pair()
    monkeypatch.setenv("VAULT_IDENTITY_PUBLIC_KEY", public)
    monkeypatch.setenv("VAULT_IDENTITY_KID", "current")
    db = tmp_path / "brain.db"
    _init_db(db)
    _seed(db)
    app = _app(monkeypatch, db)
    test_client = TestClient(app)
    test_client.private_pem = private
    test_client.db_path = db
    yield test_client
    set_today(None)
    clear_jti_cache()
    from brain.database import _invalidate_connection

    _invalidate_connection()


def _portal_headers(client, identity):
    token = _sign(client.private_pem, identity)
    return {
        "Authorization": f"Bearer {PORTAL}",
        "X-Vault-Identity": token,
    }


def _visible_ids(identity: Identity) -> set[str]:
    return {note["id"] for note in NOTES if note_visible(identity, note, CLOCK)}


def test_access_matrix(client):
    """Every content route is marked, and every identity sees only its notes."""
    admin = {"Authorization": f"Bearer {ADMIN}"}
    leaked = []
    for route in client.app.routes:
        if not isinstance(route, APIRoute):
            continue
        for method in route.methods:
            if method not in {"GET", "POST"}:
                continue
            response = _call(client, method, route.path, admin)
            text = response.text
            sentinels = [
                token
                for note in NOTES
                for token in _tokens(note["id"])
                if token in text
            ]
            marked = getattr(route.endpoint, "__access_mark__", None) == "note_visible"
            if sentinels and not marked:
                leaked.append((method, route.path, sentinels[:2]))
            key = (method, route.path)
            if key in CONTENT_PATHS:
                assert marked, key
    assert leaked == []

    from brain import mcp_server

    for name in NOTE_TOOLS:
        assert name in mcp_server._REGISTERED_TOOL_NAMES
        assert getattr(getattr(mcp_server, name), "__access_mark__", None) == "note_visible"

    readers = [
        ("owner", Identity.from_mapping(OWNER), OWNER),
        ("senior", Identity.from_mapping(SENIOR), SENIOR),
        ("lead", Identity.from_mapping(LEAD), LEAD),
        ("member-a", Identity.from_mapping(MEMBER_A), MEMBER_A),
        ("member-b", Identity.from_mapping(MEMBER_B), MEMBER_B),
        ("internal", Identity.from_mapping(INTERNAL), INTERNAL),
        ("outside", Identity.from_mapping(OUTSIDE), OUTSIDE),
    ]
    content_routes = [
        route
        for route in client.app.routes
        if isinstance(route, APIRoute)
        and getattr(route.endpoint, "__access_mark__", None) == "note_visible"
    ]
    for label, identity, raw in readers:
        allowed = _visible_ids(identity)
        for route in content_routes:
            for method in route.methods:
                if method not in {"GET", "POST"}:
                    continue
                response = _call(client, method, route.path, _portal_headers(client, raw))
                text = response.text
                for note in NOTES:
                    if note["id"] in allowed:
                        continue
                    for token in _tokens(note["id"]):
                        assert token not in text, (label, method, route.path, token)

    blocked = [
        {},
        {"Authorization": f"Bearer {PROFILE}"},
        {"Authorization": f"Bearer {DEAD}"},
        {"Authorization": f"Bearer {PROFILE}", "X-Vault-Identity": _sign(client.private_pem, MEMBER_A)},
    ]
    session_and_memory = [
        ("GET", "/sessions/"),
        ("GET", "/sessions/sess-matrix"),
        ("POST", "/sessions/start"),
        ("POST", "/sessions/continuation/query"),
        ("GET", "/memory/working-memory"),
        ("GET", "/memory/list-paths"),
        ("POST", "/memory/resolve-context"),
    ]
    for headers in blocked:
        response = client.get(f"/notes/{VISIBLE}", headers=headers)
        assert response.status_code == 401
        assert "NVBODY-" not in response.text
        assert "NVTITLE-" not in response.text
        search = client.post("/search/", headers=headers, json={"query": "NVTITLE", "limit": 5})
        assert search.status_code == 401
        assert "NVBODY-" not in search.text
        for method, path in session_and_memory:
            probed = _call(client, method, path, headers)
            assert probed.status_code == 401, (method, path, probed.status_code)
            assert "NVBODY-" not in probed.text
            assert "NVTITLE-" not in probed.text
            assert "SESSION-SUMMARY-SENTINEL" not in probed.text
            assert "ARTIFACT-BODY-SENTINEL" not in probed.text


def test_unlabeled_hr_note_denied_to_lead_on_all_paths(client):
    note = client.get("/notes/notehr", headers=_portal_headers(client, LEAD))
    assert note.status_code == 404
    assert "NVBODY-notehr-ZZ" not in note.text
    search = client.post(
        "/search/",
        headers=_portal_headers(client, LEAD),
        json={"query": "NVTITLE-notehr-ZZ", "limit": 5},
    )
    assert search.status_code == 200
    assert "NVTITLE-notehr-ZZ" not in search.text
    graph = client.get("/graph", headers=_portal_headers(client, LEAD))
    assert graph.status_code == 200
    assert "notehr" not in graph.text


def test_client_contract_denied_to_lead_without_manage(client):
    headers = _portal_headers(client, LEAD)
    response = client.get("/notes/notecontract", headers=headers)
    assert response.status_code == 404
    assert "NVBODY-notecontract-ZZ" not in response.text


def test_project_a_division_construction_denied_to_construction_member_outside_a(client):
    headers = _portal_headers(client, OUTSIDE)
    response = client.get("/notes/noteprojecta", headers=headers)
    assert response.status_code == 404
    assert "NVBODY-noteprojecta-ZZ" not in response.text


def test_lead_a_contributor_b_denied_restricted_b(client):
    denied = client.get("/notes/noterestrictedb", headers=_portal_headers(client, LEAD))
    assert denied.status_code == 404
    assert "NVBODY-noterestrictedb-ZZ" not in denied.text
    # Membership of A is not what lets the lead read restricted A; review is.
    allowed = client.get("/notes/noterestricteda", headers=_portal_headers(client, LEAD))
    assert allowed.status_code == 200
    assert "NVBODY-noterestricteda-ZZ" in allowed.text


def test_pending_veto_and_vetoed_invisible(client):
    for note_id in ("notepending", "notevetoed"):
        response = client.get(f"/notes/{note_id}", headers=_portal_headers(client, OWNER))
        assert response.status_code == 404
        assert f"NVBODY-{note_id}-ZZ" not in response.text


def test_expired_note_hidden(client):
    headers = _portal_headers(client, OWNER)
    response = client.get("/notes/noteexpired", headers=headers)
    assert response.status_code == 404
    assert "NVBODY-noteexpired-ZZ" not in response.text


def test_graph_requires_admin_or_identity_and_is_filtered(client):
    assert client.get("/graph").status_code == 401
    assert client.get("/graph", headers={"Authorization": f"Bearer {PORTAL}"}).status_code == 401
    employee = client.get("/graph", headers=_portal_headers(client, MEMBER_A))
    assert employee.status_code == 200
    ids = {node["id"] for node in employee.json()["nodes"]}
    assert "noteprojecta" in ids
    assert "noterestrictedb" not in ids
    assert "noterettracted" not in ids
    admin = client.get("/graph", headers={"Authorization": f"Bearer {ADMIN}"})
    assert admin.status_code == 200
    admin_ids = {node["id"] for node in admin.json()["nodes"]}
    assert HIDDEN in admin_ids
    assert "noterettracted" not in admin_ids


def test_portal_service_without_identity_401(client):
    response = client.post(
        "/search/",
        headers={"Authorization": f"Bearer {PORTAL}"},
        json={"query": "NVTITLE", "limit": 5},
    )
    assert response.status_code == 401


def test_portal_service_cannot_write(client):
    targets = [
        ("POST", "/memory/save-path", {"name": "x", "note_ids": [VISIBLE]}),
        ("POST", "/ingest/classified", {"title": "t", "body": "b"}),
        ("POST", "/admin/notes/retract", {"note_ids": [VISIBLE], "source_refs": [], "reason": "no"}),
        ("POST", "/sessions/start", {"source": "matrix"}),
        ("POST", "/sessions/insight", {"text": "nope"}),
    ]
    for method, path, body in targets:
        response = client.request(method, path, headers=_portal_headers(client, OWNER), json=body)
        assert response.status_code == 401, path


def test_identity_header_with_profile_bearer_401(client):
    response = client.get(
        f"/notes/{VISIBLE}",
        headers={
            "Authorization": f"Bearer {PROFILE}",
            "X-Vault-Identity": _sign(client.private_pem, OWNER),
        },
    )
    assert response.status_code == 401
    assert "NVBODY-" not in response.text


def test_forged_signature_wrong_aud_wrong_iss_unknown_kid_alg_none_refused(client):
    other, _public = _pem_pair()
    now = int(time.time())
    forged = _sign(other, OWNER)
    with pytest.raises(Exception):
        verify_identity(forged, now)
    for token in (
        _sign(client.private_pem, OWNER, aud="other"),
        _sign(client.private_pem, OWNER, iss="other"),
        _sign(client.private_pem, OWNER, kid="missing"),
        _unsigned(OWNER),
    ):
        with pytest.raises(Exception):
            verify_identity(token, now)


def test_replayed_jti_refused(client):
    clear_jti_cache()
    now = int(time.time())
    jti = "replay-jti"
    token = _sign(client.private_pem, OWNER, jti=jti)
    verify_identity(token, now)
    with pytest.raises(Exception):
        verify_identity(token, now + 1)


def test_senior_non_member_denied_other_project_note(client):
    response = client.get("/notes/noteseniorother", headers=_portal_headers(client, SENIOR))
    assert response.status_code == 404
    assert "NVBODY-noteseniorother-ZZ" not in response.text


def test_member_reads_published_internal_project_note(client):
    response = client.get("/notes/noteprojecta", headers=_portal_headers(client, MEMBER_A))
    assert response.status_code == 200
    assert "NVBODY-noteprojecta-ZZ" in response.text


def test_token_skew_20s_ok_31s_expired_refused(client):
    now = int(time.time())
    future = _sign(client.private_pem, OWNER, iat=now + 20, exp=now + 80)
    verify_identity(future, now)
    expired = _sign(client.private_pem, OWNER, iat=now - 90, exp=now - 31)
    with pytest.raises(Exception):
        verify_identity(expired, now)


def test_ingest_missing_portal_field_422(client):
    portal = {
        "source_ref": "pm-knowledge:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "generation": 1,
        "project_ids": [],
        "division": None,
        "reader_grants": [],
        "rights": "staff_work",
        "owner": "owner-1",
        "approved_by": "approver-1",
        "approval_digest": "digest-1",
    }
    response = client.post(
        "/ingest/classified",
        headers={"Authorization": f"Bearer {ADMIN}"},
        json={
            "title": "Missing sensitivity",
            "body": "body",
            "content_hash": "0123456789abcdef",
            "primary_tag": "subject:obra",
            "portal": portal,
            "strength": 6.0,
        },
    )
    assert response.status_code == 422


def test_ingest_supersedes_native_note_atomically(client):
    ref = "pm-knowledge:bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    conn = sqlite3.connect(client.db_path)
    now = "2026-11-02T00:00:00+00:00"
    conn.execute(
        """INSERT INTO notes (id, title, category, body, tags, strength, created_at, updated_at)
           VALUES ('native-kept', 'Native', 'general', 'native body', '[]', 6.0, ?, ?)""",
        (now, now),
    )
    conn.commit()
    conn.close()
    portal = {
        "source_ref": ref,
        "generation": 1,
        "sensitivity": "internal",
        "project_ids": [],
        "division": None,
        "reader_grants": [],
        "rights": "staff_work",
        "owner": "owner-1",
        "approved_by": "approver-1",
        "approval_digest": "digest-1",
        "replaces_native_note_id": "native-kept",
    }
    ok = client.post(
        "/ingest/classified",
        headers={"Authorization": f"Bearer {ADMIN}"},
        json={
            "title": "Portal replacement",
            "body": "replacement body",
            "content_hash": "fedcba9876543210",
            "primary_tag": "subject:obra",
            "portal": portal,
            "strength": 6.0,
        },
    )
    assert ok.status_code == 200, ok.text
    row = sqlite3.connect(client.db_path).execute(
        "SELECT publication_state, superseded_by FROM notes WHERE id = 'native-kept'"
    ).fetchone()
    assert row == ("superseded", ref)

    missing = dict(portal)
    missing["replaces_native_note_id"] = "does-not-exist"
    missing["source_ref"] = "pm-knowledge:cccccccc-cccc-4ccc-8ccc-cccccccccccc"
    before = sqlite3.connect(client.db_path).execute("SELECT COUNT(*) FROM notes").fetchone()[0]
    bad = client.post(
        "/ingest/classified",
        headers={"Authorization": f"Bearer {ADMIN}"},
        json={
            "title": "Should roll back",
            "body": "rollback body",
            "content_hash": "0011223344556677",
            "primary_tag": "subject:obra",
            "portal": missing,
            "strength": 6.0,
        },
    )
    assert bad.status_code == 422
    after = sqlite3.connect(client.db_path).execute("SELECT COUNT(*) FROM notes").fetchone()[0]
    assert after == before


def test_backfill_portal_notes_published_native_quarantine():
    from brain.portal_contract import backfill_access_columns

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE notes (
            id TEXT PRIMARY KEY, tags TEXT, retracted_at TEXT, portal_source_ref TEXT
        )"""
    )
    conn.execute(
        """INSERT INTO notes (id, tags, portal_source_ref)
           VALUES ('portal', ?, 'pm-knowledge:item')""",
        (json.dumps(["sensitivity:internal", "project:A"]),),
    )
    conn.execute("INSERT INTO notes (id, tags) VALUES ('native', '[]')")
    conn.execute(
        """INSERT INTO notes (id, tags, retracted_at, portal_source_ref)
           VALUES ('pulled', '[]', '2026-01-01T00:00:00+00:00', 'pm-knowledge:old')"""
    )
    conn.execute(
        """INSERT INTO notes (id, tags, portal_source_ref)
           VALUES ('already', '[]', 'pm-knowledge:stay')"""
    )
    first = backfill_access_columns(conn)
    published = conn.execute(
        "SELECT sensitivity, project_ids FROM notes WHERE id = 'portal'"
    ).fetchone()
    assert published["sensitivity"] == "internal"
    assert json.loads(published["project_ids"]) == ["A"]
    conn.execute("UPDATE notes SET publication_state = 'superseded' WHERE id = 'portal'")
    second = backfill_access_columns(conn)
    portal = conn.execute(
        "SELECT publication_state, sensitivity, project_ids FROM notes WHERE id = 'portal'"
    ).fetchone()
    native = conn.execute(
        "SELECT publication_state FROM notes WHERE id = 'native'"
    ).fetchone()
    pulled = conn.execute(
        "SELECT publication_state FROM notes WHERE id = 'pulled'"
    ).fetchone()
    assert first["published"] >= 1
    assert second["published"] == 0
    assert portal["publication_state"] == "superseded"
    assert native["publication_state"] == "quarantine"
    assert pulled["publication_state"] == "vetoed"


def test_read_rule_cases():
    set_today(CLOCK)
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    assert len(cases) >= 40
    conn = sqlite3.connect(":memory:")
    from brain.note_visibility import resolved_valid_until

    conn.create_function("resolved_valid_until", 2, resolved_valid_until, deterministic=True)
    conn.execute(
        """CREATE TABLE notes (
            id TEXT PRIMARY KEY,
            publication_state TEXT,
            retracted_at TEXT,
            valid_until TEXT,
            sensitivity TEXT,
            project_ids TEXT,
            division TEXT,
            reader_grants TEXT,
            tags TEXT
        )"""
    )
    try:
        for index, case in enumerate(cases):
            identity = Identity.from_mapping(case["identity"])
            note = case["note"]
            assert note_visible(identity, note, CLOCK) is case["expected"], case["name"]
            sql, params = visible_notes_sql(identity, CLOCK)
            conn.execute("DELETE FROM notes")
            conn.execute(
                """INSERT INTO notes
                     (id, publication_state, retracted_at, valid_until, sensitivity,
                      project_ids, division, reader_grants, tags)
                   VALUES ('row', ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    note.get("publication_state"),
                    note.get("retracted_at"),
                    note.get("valid_until"),
                    note.get("sensitivity"),
                    json.dumps(note.get("project_ids") or []),
                    note.get("division"),
                    json.dumps(note.get("reader_grants") or []),
                    json.dumps(note.get("tags") or []),
                ),
            )
            found = conn.execute(f"SELECT id FROM notes WHERE {sql}", params).fetchone()
            assert bool(found) is case["expected"], case["name"]
            assert index >= 0
    finally:
        set_today(None)
        conn.close()


def test_mcp_note_tools_hide_content_from_profile(client, monkeypatch):
    _company(monkeypatch)
    from brain import mcp_server as _mcp_mod
    from brain.mcp_server import _mcp_bearer, mcp

    monkeypatch.setattr(_mcp_mod, "_sdk_request_bearer", lambda: None)
    from brain.profiles import AgentProfile

    monkeypatch.setattr(
        "brain.profiles.resolve_profile_by_key",
        lambda raw: AgentProfile(
            id="reader", slug="reader", display_name="Reader",
            employee_email=None, surface="reader", key_prefix=PROFILE[:12],
            active=True,
        )
        if raw == PROFILE
        else None,
    )

    tool = _mcp_mod.read_note
    token = _mcp_bearer.set(PROFILE)
    try:
        denied = asyncio.run(tool(VISIBLE))
    finally:
        _mcp_bearer.reset(token)
    body = json.loads(denied)
    assert body["error"] == "connector_replaced"
    assert "NVBODY-" not in denied
    admin = _mcp_bearer.set(ADMIN)
    try:
        allowed = asyncio.run(tool(VISIBLE))
    finally:
        _mcp_bearer.reset(admin)
    assert "NVBODY-noteinternal-ZZ" in allowed


def test_profile_key_401_on_session_and_working_memory(client, monkeypatch):
    """D4: a non-service profile key cannot read sessions or working memory."""
    headers = {"Authorization": f"Bearer {PROFILE}"}
    checks = [
        ("GET", "/sessions/"),
        ("GET", "/sessions/sess-matrix"),
        ("POST", "/sessions/start"),
        ("POST", "/sessions/continuation/query"),
        ("GET", "/memory/working-memory"),
        ("GET", "/memory/list-paths"),
        ("POST", "/memory/resolve-context"),
    ]
    for method, path in checks:
        response = _call(client, method, path, headers)
        assert response.status_code == 401, (method, path, response.status_code)
        assert "SESSION-SUMMARY-SENTINEL" not in response.text
        assert "ARTIFACT-BODY-SENTINEL" not in response.text
        assert "NVBODY-" not in response.text
    write = client.post(
        "/sessions/sess-matrix/insight",
        headers=headers,
        json={"content": "a lesson", "tags": ["ops"]},
    )
    assert write.status_code != 401

    from brain import mcp_server as _mcp_mod
    from brain.mcp_server import _mcp_bearer, mcp

    monkeypatch.setattr(_mcp_mod, "_sdk_request_bearer", lambda: None)
    from brain.profiles import AgentProfile

    monkeypatch.setattr(
        "brain.profiles.resolve_profile_by_key",
        lambda raw: AgentProfile(
            id="reader", slug="reader", display_name="Reader",
            employee_email=None, surface="reader", key_prefix=PROFILE[:12],
            active=True,
        )
        if raw == PROFILE
        else None,
    )

    for name in ("session_start", "continuation_query", "resolve_context"):
        tool = getattr(_mcp_mod, name)
        token = _mcp_bearer.set(PROFILE)
        try:
            if name == "continuation_query":
                denied = asyncio.run(tool(limit=1))
            elif name == "resolve_context":
                denied = asyncio.run(tool(query="NVTITLE"))
            else:
                denied = asyncio.run(tool(source="matrix"))
        finally:
            _mcp_bearer.reset(token)
        assert json.loads(denied)["error"] == "connector_replaced"
        assert "SESSION-SUMMARY-SENTINEL" not in denied
        assert "NVBODY-" not in denied


def test_no_static_graph_export_writer():
    """The company vault must not write or mount public/graph.json."""
    root = Path(__file__).resolve().parents[1]
    worker = (root / "brain" / "workers" / "link_worker.py").read_text(encoding="utf-8")
    assert "_regenerate_graph" not in worker
    assert "graph.json" not in worker
    compose_path = root / "deploy" / "company-vault" / "docker-compose.yml"
    if compose_path.exists():
        compose = compose_path.read_text(encoding="utf-8")
        assert "/opt/company-vault/public" not in compose
        assert "/srv/public" not in compose
    dockerfile = (root / "brain" / "Dockerfile").read_text(encoding="utf-8")
    assert "graph.json" not in dockerfile
    for path in (root / "brain").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "public/graph.json" not in text
        assert 'public" / "graph.json' not in text and "public' / 'graph.json" not in text
    exported = root / "viewer" / "graph.json"
    if exported.exists():
        payload = json.loads(exported.read_text(encoding="utf-8"))
        nodes = payload.get("nodes") if isinstance(payload, dict) else payload
        assert len(nodes) == 0


def test_token_lifetime_capped_and_old_iat_refused(client):
    """exp - iat may not exceed 60s, and iat older than 90s is refused."""
    now = int(time.time())
    clear_jti_cache()
    ok = _sign(client.private_pem, OWNER, iat=now, exp=now + 60)
    verify_identity(ok, now)
    too_long = _sign(client.private_pem, OWNER, iat=now, exp=now + 61)
    with pytest.raises(Exception, match="lifetime"):
        verify_identity(too_long, now)
    day = _sign(client.private_pem, OWNER, iat=now, exp=now + 86400)
    with pytest.raises(Exception, match="lifetime"):
        verify_identity(day, now)
    stale = _sign(client.private_pem, OWNER, iat=now - 91, exp=now - 31)
    with pytest.raises(Exception, match="iat"):
        verify_identity(stale, now)
    # The acceptance window is 120s, so a jti seen at the first legal instant
    # is still a replay at the last legal instant.
    clear_jti_cache()
    issued = now
    jti = "window-jti"
    token = _sign(client.private_pem, OWNER, iat=issued, exp=issued + 60, jti=jti)
    verify_identity(token, issued - 30)
    with pytest.raises(Exception, match="replayed jti"):
        verify_identity(token, issued + 90)


def test_working_memory_hides_invisible_path_ids(client):
    response = client.get("/memory/working-memory", headers=_portal_headers(client, MEMBER_A))
    assert response.status_code == 200, response.text
    body = response.json()
    dumped = json.dumps(body["active_paths"])
    assert "notequarantine" not in dumped
    assert VISIBLE in dumped


def test_resolve_context_hides_invisible_note_ids(client):
    from starlette.requests import Request

    from brain.api.memory import build_resolve_context
    from brain.auth_company import AuthContext, _current_request

    request = Request({
        "type": "http",
        "method": "POST",
        "path": "/memory/resolve-context",
        "headers": [],
    })
    request.state.auth = AuthContext(role="portal_service")
    request.state.identity = Identity.from_mapping(MEMBER_A)
    token = _current_request.set(request)
    try:
        hidden = asyncio.run(build_resolve_context("NVTITLE-notequarantine-ZZ"))
        visible = asyncio.run(build_resolve_context("NVTITLE-noteprojecta-ZZ"))
    finally:
        _current_request.reset(token)
    assert all(row["id"] != HIDDEN for row in hidden["notes"])
    assert any(row["id"] == "noteprojecta" for row in visible["notes"])


# Non-service profile keys may touch only these routes. A new route that is
# not listed here must 401, including one that returns lessons, links, or ids.
PROFILE_OPEN = {
    ("GET", "/sessions/continuation/status"),
    ("GET", "/sessions/{session_id}/capture-status"),
    ("GET", "/toolbox/lookup"),
    ("GET", "/toolbox/status"),
    ("GET", "/toolbox/suggest"),
    ("POST", "/toolbox/update"),
    ("POST", "/toolbox/report-failure"),
    ("POST", "/toolbox/record-use"),
    ("POST", "/toolbox/record-use-by-tool"),
    ("POST", "/sessions/{session_id}/insight"),
    ("POST", "/sessions/{session_id}/artifact"),
    ("POST", "/sessions/{session_id}/end"),
    ("POST", "/lessons/capture"),
    ("POST", "/patterns/record"),
}
MCP_PROFILE_ALLOW = {
    "connect_org_portal",
    "session_insight",
    "session_artifact",
    "session_end",
    "continuation_status",
    "toolbox_lookup",
    "toolbox_status",
    "toolbox_suggest",
    "toolbox_report_failure",
    "record_lesson",
    "record_pattern",
    "save_path",
}


def test_profile_key_default_deny_on_unlisted_routes(client, monkeypatch):
    """D4: a non-service profile key is 401 unless the route is allowlisted."""
    headers = {"Authorization": f"Bearer {PROFILE}"}
    named = (
        ("GET", "/links/training"),
        ("GET", "/patterns/"),
        ("GET", "/patterns/quarantined"),
        ("GET", "/taxonomy/proposals"),
    )
    for method, path in named:
        response = _call(client, method, path, headers)
        assert response.status_code == 401, (method, path, response.status_code)
        assert "notequarantine" not in response.text
        assert "noteconfidential" not in response.text
    opened = []
    for route in client.app.routes:
        if not isinstance(route, APIRoute):
            continue
        for method in route.methods:
            if method not in {"GET", "POST", "HEAD"}:
                continue
            if (method, route.path) in PROFILE_OPEN:
                continue
            response = _call(client, method, route.path, headers)
            if 200 <= response.status_code < 300:
                opened.append((method, route.path, response.status_code))
    assert opened == []

    from brain import mcp_server as _mcp_mod
    from brain.mcp_server import _mcp_bearer, mcp

    monkeypatch.setattr(_mcp_mod, "_sdk_request_bearer", lambda: None)
    from brain.profiles import AgentProfile

    monkeypatch.setattr(
        "brain.profiles.resolve_profile_by_key",
        lambda raw: AgentProfile(
            id="reader", slug="reader", display_name="Reader",
            employee_email=None, surface="reader", key_prefix=PROFILE[:12],
            active=True,
        )
        if raw == PROFILE
        else None,
    )

    for name in ("get_patterns", "list_taxonomy_proposals"):
        assert name in _mcp_mod._REGISTERED_TOOL_NAMES
    leaked = []
    for name in _mcp_mod._REGISTERED_TOOL_NAMES:
        if name in MCP_PROFILE_ALLOW:
            continue
        tool = getattr(_mcp_mod, name)
        token = _mcp_bearer.set(PROFILE)
        try:
            try:
                raw = asyncio.run(tool())
            except Exception as exc:
                raw = f"{type(exc).__name__}: {exc}"
        finally:
            _mcp_bearer.reset(token)
        if (
            "unauthorized" not in raw
            and "profile key cannot call" not in raw
            and "connector_replaced" not in raw
        ):
            leaked.append(name)
    assert leaked == []


def test_connect_org_portal_returns_only_the_static_object(client, monkeypatch):
    """RC-A: the reconnect tool returns exactly the static object, no content."""
    _company(monkeypatch)
    from brain import mcp_server as _mcp_mod
    from brain.mcp_server import _mcp_bearer, mcp

    monkeypatch.setattr(_mcp_mod, "_sdk_request_bearer", lambda: None)
    from brain.profiles import AgentProfile

    monkeypatch.setattr(
        "brain.profiles.resolve_profile_by_key",
        lambda raw: AgentProfile(
            id="reader", slug="reader", display_name="Reader",
            employee_email=None, surface="reader", key_prefix=PROFILE[:12],
            active=True,
        )
        if raw == PROFILE
        else None,
    )

    tool = _mcp_mod.connect_org_portal
    token = _mcp_bearer.set(PROFILE)
    try:
        raw = asyncio.run(tool())
    finally:
        _mcp_bearer.reset(token)
    body = json.loads(raw)
    assert set(body) == {"error", "message", "new_connector_url", "guide_url"}
    assert body["error"] == "connector_replaced"
    assert "NVBODY-" not in raw
    assert "NVTITLE-" not in raw


def test_backfill_empty_retracted_at_is_not_published():
    """A blank retracted_at is a tombstone, so backfill must not publish it."""
    from brain.portal_contract import backfill_access_columns

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE notes (
            id TEXT PRIMARY KEY, tags TEXT, retracted_at TEXT, portal_source_ref TEXT
        )"""
    )
    conn.execute(
        """INSERT INTO notes (id, tags, retracted_at, portal_source_ref)
           VALUES ('blank', ?, '', 'pm-knowledge:blank')""",
        (json.dumps(["sensitivity:internal", "project:A"]),),
    )
    backfill_access_columns(conn)
    row = conn.execute(
        "SELECT publication_state, sensitivity FROM notes WHERE id = 'blank'"
    ).fetchone()
    assert row["publication_state"] == "vetoed"
    assert row["publication_state"] != "published"


def test_working_memory_hides_other_sessions_topics(client):
    conn = sqlite3.connect(client.db_path)
    conn.execute(
        "UPDATE sessions SET topics = ? WHERE id = 'sess-matrix'",
        (json.dumps(["confidential-subject-sentinel"]),),
    )
    conn.commit()
    conn.close()
    from brain.database import _invalidate_connection

    _invalidate_connection()
    response = client.get("/memory/working-memory", headers=_portal_headers(client, MEMBER_A))
    assert response.status_code == 200, response.text
    assert "confidential-subject-sentinel" not in response.text
    assert response.json()["recent_topics"] == []


