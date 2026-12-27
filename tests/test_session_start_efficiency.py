# tests/test_session_start_efficiency.py
"""session_start / build_working_memory: personality once + hub bulk fetch."""
from __future__ import annotations

import asyncio
import json

from brain.api import memory as memory_mod


def test_build_working_memory_reuses_personality(monkeypatch):
    calls = {"personality": 0, "note_lookups": 0, "queries": []}

    async def fake_personality():
        calls["personality"] += 1
        return {"identity": [{"key": "name", "value": "Owner"}]}

    def fake_read(sql, params=()):
        s = " ".join(sql.split())
        calls["queries"].append(s)
        if "FROM paths" in s:
            return []
        if "GROUP BY l.target_id" in s or "GROUP BY target_id" in s:
            return [
                {"note_id": "hub_a", "hub_score": 10.0},
                {"note_id": "hub_b", "hub_score": 5.0},
            ]
        if "FROM notes WHERE id IN" in s:
            calls["note_lookups"] += 1
            assert params == ("hub_a", "hub_b")
            return [
                {"id": "hub_a", "title": "A", "category": "entity"},
                {"id": "hub_b", "title": "B", "category": "entity"},
            ]
        if "FROM notes WHERE id = ?" in s:
            # Should not happen after the bulk-fetch fix
            calls["note_lookups"] += 10
            return []
        if "FROM sessions" in s or "FROM toolbox" in s or "FROM patterns" in s:
            return []
        return []

    monkeypatch.setattr(memory_mod, "read_query", fake_read)
    import brain.api.personality as pmod

    monkeypatch.setattr(pmod, "personality_summary", fake_personality)

    precomputed = {"identity": [{"key": "name", "value": "Passed-In"}]}
    mem = asyncio.run(memory_mod.build_working_memory(personality=precomputed))

    assert calls["personality"] == 0  # not recomputed
    assert mem["personality"] is precomputed
    assert calls["note_lookups"] == 1  # one IN query, not N
    assert [h["id"] for h in mem["hub_nodes"]] == ["hub_a", "hub_b"]
    assert mem["hub_nodes"][0]["title"] == "A"
    assert mem["hub_nodes"][0]["hub_score"] == 10.0
    assert [h["id"] for h in mem["context_index"]["hubs"]] == ["hub_a", "hub_b"]
    assert "body" not in json.dumps(mem["context_index"])


def test_build_working_memory_fetches_personality_when_absent(monkeypatch):
    calls = {"personality": 0}

    async def fake_personality():
        calls["personality"] += 1
        return {"identity": []}

    def fake_read(sql, params=()):
        s = " ".join(sql.split())
        if "GROUP BY target_id" in s:
            return []
        return []

    monkeypatch.setattr(memory_mod, "read_query", fake_read)
    import brain.api.personality as pmod

    monkeypatch.setattr(pmod, "personality_summary", fake_personality)

    mem = asyncio.run(memory_mod.build_working_memory())
    assert calls["personality"] == 1
    assert "hub_nodes" in mem
    assert "active_paths" in mem
