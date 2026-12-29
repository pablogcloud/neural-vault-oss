"""Recorder tests run in disposable profiles, including real process termination."""
from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bin"))
from vault_agents import learning as cli
from brain.learning_contract import InvalidLesson, normalize, receipt_digest, render, rule_id

ITEM = normalize({
    "problem": "A cached atlas still used the old river names.",
    "rule": "Refresh the café map after changing the river labels.",
    "evidence_kind": "test",
    "evidence": "The test kept the labels 雨 and café after a new import.",
    "polarity": "worked",
})
CONFIG = {"base_url": "https://vault.example.org", "token": "stand-in-for-device"}


@pytest.fixture
def profile(tmp_path, monkeypatch):
    home = tmp_path / "profile folder"
    home.mkdir()
    for var in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA"):
        monkeypatch.setenv(var, str(home))
    for var in ("NEURAL_VAULT_URL", "VAULT_API_TOKEN", "NEURAL_VAULT_API_TOKEN", "NEURAL_VAULT_CONFIG"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setenv("PYTHONUTF8", "1")
    assert Path.home() == home
    return home


def call(*args, item=None, success=True):
    p = subprocess.run([sys.executable, "-B", str(ROOT / "bin/vault"), "learning", *args],
                       input=json.dumps(item).encode() if item is not None else b"",
                       capture_output=True, timeout=25)
    assert (p.returncode == 0) == success, p.stderr[:200]
    return json.loads(p.stdout) if success else p.stderr.decode()


def acknowledged(item=ITEM):
    sid = "abc12345-678"
    return dict(session_id=sid, rule_id=rule_id(item), artifact_id=19, state="queued",
                digest=receipt_digest(*render(item, sid)))


def test_local_only_never_uses_target(profile, monkeypatch):
    monkeypatch.setenv("NEURAL_VAULT_URL", "http://vault.example.org")
    result = call("record", "--local-only", item=ITEM)
    assert result == call("record", "--local-only", item=ITEM)
    assert call("local") == {"local": [ITEM]}
    monkeypatch.setenv("NEURAL_VAULT_URL", CONFIG["base_url"])
    assert "local-only" in call("record", item=ITEM, success=False)
    assert call("retry") == {"confirmed": 0, "pending": 0}
    path = next(profile.rglob("recorder.sqlite3"))
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600
        assert path.parent.stat().st_mode & 0o777 == 0o700


def test_documented_examples_are_valid_and_do_not_need_an_account(profile):
    guide = (ROOT / "docs/learning.md").read_text(encoding="utf-8")
    manual, linked = [json.loads(s) for s in re.findall(r"\x60\x60\x60json\n(.*?)\n\x60\x60\x60", guide, re.S)]
    assert call("record", "--local-only", item=manual)["state"] == "local"
    assert normalize(linked, review=True) == linked
    assert guide.count(linked["evidence"]) >= 2


@pytest.mark.parametrize("url", ["http://vault.example.org", "https://user@example.org",
                                   "https://example.org/?token=sample", "file:///example"])
def test_unsafe_target_is_refused(profile, url):
    with pytest.raises(ValueError):
        cli._target(dict(CONFIG, base_url=url))


def test_target_change_and_bad_input_do_not_disclose_data(profile):
    sentinel = "invalid-sample@example.test"
    error = call("record", item=dict(ITEM, rule="Send the atlas to " + sentinel), success=False)
    assert sentinel not in error and not list(profile.rglob("recorder.sqlite3"))
    target = cli._target(CONFIG)
    with closing(cli._store()) as store:
        key = cli._queue(store, target, ITEM)
        for new in (dict(CONFIG, token="second"), dict(CONFIG, base_url="https://other.example.org")):
            assert cli._retry(store, cli._target(new), pytest.fail, pytest.fail)["confirmed"] == 0
        with pytest.raises(InvalidLesson):
            cli._queue(store, "local", ITEM)
        assert store.execute("SELECT state FROM lessons WHERE rule_id=?", (key,)).fetchone()[0] == "pending"
    data = next(profile.rglob("recorder.sqlite3")).read_bytes()
    assert CONFIG["token"].encode() not in data and CONFIG["base_url"].encode() not in data


def test_feedback_requires_the_stored_result(profile):
    args = SimpleNamespace(learning_command="feedback", session="abc12345-678",
                           event=42, note="example", helped=True)
    reply = dict(session_id=args.session, event=args.event, note=args.note, helped=True, outcome_id=7)
    with pytest.raises(InvalidLesson):
        cli.execute(args, CONFIG, lambda _: dict(reply, helped=False), lambda *_: reply)
    assert cli.execute(args, CONFIG, lambda _: reply, lambda *_: reply) == reply


@pytest.mark.parametrize("bad", [
    {"artifact_id": 20}, {"artifact_id": True}, {"session_id": "def12345-678"},
    {"digest": "different"}, {"rule_id": "0" * 16}, {"state": "failed"},
])
def test_wrong_readback_is_never_accepted(profile, bad):
    with closing(cli._store()) as store:
        target = cli._target(CONFIG)
        key = cli._queue(store, target, ITEM)
        assert not cli._deliver(store, target, key, lambda _: {**acknowledged(), **bad},
                                lambda *_: acknowledged())
        assert store.execute("SELECT state FROM lessons").fetchone()[0] == "sending"
    with closing(cli._store()) as store:
        assert cli._retry(store, target, lambda _: acknowledged(), pytest.fail) == {"confirmed": 1, "pending": 0}


@pytest.mark.parametrize("committed", [True, False])
@pytest.mark.parametrize("bad", [{}, {"digest": "altered"}, {"artifact_id": True}])
def test_invalid_post_receipt_can_recover_after_restart(profile, committed, bad):
    target = cli._target(CONFIG)
    ack = acknowledged()
    invalid = {**ack, **bad} if bad else {}
    with closing(cli._store()) as store:
        key = cli._queue(store, target, ITEM)
        assert not cli._deliver(store, target, key, pytest.fail, lambda *_: invalid)
        assert tuple(store.execute("SELECT state,ack FROM lessons").fetchone()) == ("sending", None)

    posted = []

    def read(_):
        if committed or posted:
            return ack
        missing = RuntimeError("not stored")
        missing.status_code = 404
        raise missing

    def post(_, item):
        posted.append(item)
        return ack

    with closing(cli._store()) as store:
        assert cli._retry(store, target, read, post) == {"confirmed": 1, "pending": 0}
        assert posted == ([] if committed else [ITEM])
        assert cli._retry(store, target, pytest.fail, pytest.fail)["confirmed"] == 0


def test_acknowledgment_is_binding_after_restart(profile):
    target = cli._target(CONFIG)
    with closing(cli._store()) as store:
        key = cli._queue(store, target, ITEM)
        with pytest.raises(TimeoutError):
            cli._deliver(store, target, key, lambda _: (_ for _ in ()).throw(TimeoutError()),
                         lambda *_: dict(acknowledged(), artifact_id=25))
    with closing(cli._store()) as store:
        assert cli._retry(store, target, lambda _: acknowledged(), pytest.fail) == {"confirmed": 0, "pending": 1}
        assert cli._retry(store, target, lambda _: dict(acknowledged(), artifact_id=25), pytest.fail)["pending"] == 0


def test_process_dies_after_post_then_restart_recovers_without_another_post(profile):
    receipt = profile / "server.json"
    code = """
from pathlib import Path
import os,sys,json
sys.path[:0] = [str(Path.cwd()/'bin'), str(Path.cwd())]
from vault_agents import learning as c
item,ack,config = json.load(sys.stdin)
def send(path,data):
    assert data==item
    (Path.home()/'server.json').write_text(json.dumps(ack))
    os._exit(37)
with c._store() as conn:
    k=c._queue(conn,c._target(config),item)
    c._deliver(conn,c._target(config),k,None,send)
"""
    p = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, timeout=20,
                       input=json.dumps([ITEM, acknowledged(), CONFIG]).encode())
    assert p.returncode == 37
    with closing(cli._store()) as conn:
        result = cli._retry(conn, cli._target(CONFIG), lambda _: json.loads(receipt.read_text()), pytest.fail)
        assert result == {"confirmed": 1, "pending": 0}
        assert cli._retry(conn, cli._target(CONFIG), pytest.fail, pytest.fail)["confirmed"] == 0


def test_unreadable_pending_row_does_not_block_another_lesson(profile):
    target = cli._target(CONFIG)
    with closing(cli._store()) as conn:
        other = normalize(dict(ITEM, rule="Run the atlas integrity check on the output folder."))
        key = cli._queue(conn, target, other)
        cli._queue(conn, target, ITEM)
        with conn:
            conn.execute("UPDATE lessons SET payload='{' WHERE rule_id=?", (key,))
        assert cli._retry(conn, target, lambda _: acknowledged(), lambda *_: acknowledged()) == {
            "confirmed": 1, "pending": 1,
        }


@pytest.mark.parametrize("platform", ["windows", "posix"])
def test_hourly_setup_is_explicit_reversible_and_preserved(profile, tmp_path, platform):
    windows = platform == "windows"
    if windows != (os.name == "nt"):
        pytest.skip("run on matching host")
    checkout = tmp_path / "fresh installer"
    for part in ("bin", "selfhost"):
        shutil.copytree(ROOT / part, checkout / part, ignore=shutil.ignore_patterns(".env", "data", "__pycache__"))
    (checkout / "scripts").mkdir()
    shutil.copy2(ROOT / "scripts/setup_vault.py", checkout / "scripts")
    if windows:
        cmd = ["powershell", "-NoProfile", "-NonInteractive", "-File", "selfhost/setup.ps1",
               "-NonInteractive", "-NoStart"]
        on, off = "-HourlyLearning", "-NoHourlyLearning"
    else:
        cmd = ["sh", "selfhost/setup.sh", "--non-interactive", "--no-start"]
        on, off = "--hourly-learning", "--no-hourly-learning"
    for switches, expected in [([], "0"), ([on], "1"), ([], "1"), ([off], "0")]:
        p = subprocess.run(cmd + switches, capture_output=True, cwd=checkout, timeout=45)
        assert p.returncode == 0, p.stderr[:160]
        settings = (checkout / "selfhost/.env").read_text(encoding="utf-8-sig").splitlines()
        assert [r for r in settings if r.startswith("VAULT_LEARNING_ENABLED=")] == [
            "VAULT_LEARNING_ENABLED=" + expected
        ]
        assert not list(profile.rglob("recorder.sqlite3"))
