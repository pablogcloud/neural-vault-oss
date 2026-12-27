# tests/test_brain_api.py
"""Exercise the API and its startup migrations without touching a running vault."""
import pytest
from fastapi.testclient import TestClient

from brain import database, migrate
from brain.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    database._invalidate_connection()
    for module in (database, migrate):
        monkeypatch.setattr(module, "DB_PATH", tmp_path / "brain.db")
    for key in ("COMPANY_VAULT", "NEURAL_VAULT_API_TOKEN", "VAULT_API_TOKEN", "BRAIN_INPROCESS_WORKERS"):
        monkeypatch.delenv(key, raising=False)
    # The search here has no notes. Do not download a model during a smoke test.
    monkeypatch.setattr("brain.api.search.embed", lambda _: [0.0] * 384)
    try:
        with TestClient(app) as local:
            yield local
    finally:
        database._invalidate_connection()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["version"] == "3.0.0"


def test_search(client):
    r = client.post("/search/", json={"query": "neural vault", "limit": 5})
    assert r.status_code == 200
    results = r.json()
    assert isinstance(results, list)


def test_personality_crud(client):
    invalid = client.post("/personality/update", json={
        "domain": "test", "key": "test_key", "value": "test_value"
    })
    assert invalid.status_code == 400
    # Create
    r = client.post("/personality/update", json={
        "domain": "preferences", "key": "test_key", "value": "test_value"
    })
    assert r.status_code == 200

    # Read
    r = client.get("/personality/", params={"domain": "preferences"})
    assert r.status_code == 200
    facets = r.json()
    assert any(f["key"] == "test_key" and f["value"] == "test_value" for f in facets)


def test_session_start_lean(client):
    """session_start must be lean: no duplicated personality, no junk priorities,
    no trailing instruction, and safely under the tool-result cap."""
    import json as _json

    r = client.post("/sessions/start", json={"source": "test"})
    assert r.status_code == 200
    data = r.json()

    # personality returned once, NOT duplicated inside working_memory
    assert "personality" in data
    assert "personality" not in data.get("working_memory", {})

    # trailing instruction field dropped
    assert "instruction" not in data

    # priorities filtered + capped
    priorities = data.get("personality", {}).get("priorities", [])
    assert len(priorities) <= 10
    for p in priorities:
        topic = p["key"].replace("active_topic_", "")
        assert len(topic) >= 4 and "__" not in topic and "/" not in topic

    # under the hard server-side cap (worst-case indent=2 serialization)
    assert len(_json.dumps(data, ensure_ascii=False, indent=2)) <= 15000


def test_session_lifecycle(client):
    # Start
    r = client.post("/sessions/start", json={"source": "test"})
    assert r.status_code == 200
    session_id = r.json()["session_id"]

    # Artifact
    r = client.post(f"/sessions/{session_id}/artifact", json={
        "type": "url", "content": "https://example.com", "source_url": "https://example.com"
    })
    assert r.status_code == 200

    # End
    r = client.post(f"/sessions/{session_id}/end", json={
        "summary": "Test session", "topics": ["testing"]
    })
    assert r.status_code == 200


def test_toolbox(client):
    r = client.get("/toolbox/status")
    assert r.status_code == 200


def test_paths(client):
    # Save
    r = client.post("/memory/save-path", json={
        "name": "test-path", "note_ids": [], "search_query": "test"
    })
    assert r.status_code == 200

    # List
    r = client.get("/memory/list-paths")
    assert r.status_code == 200
    assert any(p["name"] == "test-path" for p in r.json())


def test_working_memory(client):
    r = client.get("/memory/working-memory")
    assert r.status_code == 200
    wm = r.json()
    assert "personality" in wm
    assert "hub_nodes" in wm


def test_lint_health(client):
    r = client.get("/lint/health")
    assert r.status_code == 200
    health = r.json()
    assert "score" in health
    assert "total_notes" in health


def test_vault_graph(client):
    r = client.get("/links/hubs", params={"limit": 5})
    assert r.status_code == 200
