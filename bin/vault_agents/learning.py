"""Client-side lesson outbox. No profile, session cache, or provider discovery."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
from contextlib import closing
from urllib.parse import urlsplit


def register(sub, handler):
    cmd = sub.add_parser("learning", help="Record and review evidence-backed personal lessons")
    cmd.set_defaults(func=handler)
    verbs = cmd.add_subparsers(dest="learning_command", required=True)
    add = verbs.add_parser("record", help="Read one lesson as JSON from standard input")
    add.add_argument("--local-only", action="store_true", help="Keep it on this device and never upload it")
    verbs.add_parser("local", help="List local rules without contacting a Vault")
    verbs.add_parser("retry", help="Retry queued submissions to this Vault")
    verbs.add_parser("run", help="Retry local submissions and audit closed sessions now")
    verbs.add_parser("status", help="Show local counts and the last completed server audit")
    digest = verbs.add_parser("digest", help="Read approved rules ranked by confirmed feedback")
    digest.add_argument("--limit", type=int, default=10)
    reviews = verbs.add_parser("reviews", help="List cases for human review without returning session text")
    reviews.add_argument("--limit", type=int, default=20)
    reviews.add_argument("--offset", type=int, default=0)
    for name, help_text in (("approve", "Approve a reviewed lesson from JSON on standard input"),
                            ("dismiss", "Dismiss a review without creating a lesson")):
        verbs.add_parser(name, help=help_text).add_argument("session")
    rate = verbs.add_parser("feedback", help="Rate a result from an actual search in this session")
    rate.add_argument("--session", required=True)
    rate.add_argument("--event", type=int, required=True)
    rate.add_argument("--note", required=True)
    group = rate.add_mutually_exclusive_group(required=True)
    group.add_argument("--helped", action="store_true")
    group.add_argument("--hurt", action="store_true")


def _target(cfg):
    raw = cfg["base_url"].rstrip("/")
    url = urlsplit(raw)
    if (not url.hostname or url.username is not None or url.password is not None or url.fragment or url.query
            or "\\" in raw or any(ch.isspace() for ch in raw)
            or (url.scheme != "https" and not (url.scheme == "http" and url.hostname in
                                                {"localhost", "127.0.0.1", "::1"}))):
        raise ValueError("Use HTTPS or a loopback Vault URL without credentials.")
    # A changed endpoint or account must not inherit another user's pending uploads.
    return hashlib.sha256(json.dumps([raw, cfg.get("token", "")]).encode()).hexdigest()


def _store():
    folder = Path.home() / ".local/share/neural-vault/learning"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / "recorder.sqlite3"
    if folder.is_symlink() or path.is_symlink():
        raise ValueError("Unexpected link in the lesson store.")
    if os.name != "nt":
        folder.chmod(0o700)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        if os.name != "nt":
            path.chmod(0o600)
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("""CREATE TABLE IF NOT EXISTS lessons(
            target TEXT NOT NULL, rule_id TEXT NOT NULL, payload TEXT NOT NULL,
            state TEXT NOT NULL CHECK(state IN ('local','pending','sending','confirmed')),
            ack TEXT, PRIMARY KEY(target,rule_id))""")
    except Exception:
        conn.close()
        raise
    return conn


def _queue(conn, target, item):
    from brain.learning_contract import InvalidLesson, rule_id

    key = rule_id(item)
    payload = json.dumps(item, sort_keys=True)
    # The verified body and delivery intent are one durable transaction.
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        if target != "local" and conn.execute(
            "SELECT 1 FROM lessons WHERE target='local' AND rule_id=?", (key,)
        ).fetchone():
            raise InvalidLesson("This rule was saved as local-only.")
        if target == "local" and conn.execute(
            "SELECT 1 FROM lessons WHERE target<>'local' AND rule_id=?", (key,)
        ).fetchone():
            raise InvalidLesson("This rule was already submitted for delivery.")
        conn.execute("INSERT OR IGNORE INTO lessons VALUES (?,?,?,?,NULL)",
                     (target, key, payload, "local" if target == "local" else "pending"))
        saved = conn.execute("SELECT payload FROM lessons WHERE target=? AND rule_id=?", (target, key)).fetchone()
        if saved[0] != payload:
            raise InvalidLesson("A rule with different evidence already exists.")
    return key


def _deliver(conn, target, key, get, post):
    from brain.learning_contract import matches, normalize, rule_id

    with conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM lessons WHERE target=? AND rule_id=?", (target, key)).fetchone()
        if not row or target == "local" or row["state"] == "local":
            return False
        item = normalize(json.loads(row["payload"]))
        if rule_id(item) != key:
            return False
        ack = json.loads(row["ack"]) if row["ack"] else None
        conn.execute("UPDATE lessons SET state='sending' WHERE target=? AND rule_id=?", (target, key))
    # No local lock across a request. A crash or ambiguous reply leaves a
    # durable lookup location. The server deduplicates concurrent writers.
    path = "/learning/lessons/" + key
    check = None
    if row["state"] != "pending":
        try:
            check = get(path)
        except Exception as exc:
            if getattr(exc, "status_code", None) != 404 or ack is not None:
                raise
    if check is not None and not isinstance(check, dict):
        return False
    if check is None or check.get("state") == "failed":
        try:
            reply = post("/learning/lessons", item)
        except Exception:
            # A dropped response is not proof that a write failed.
            check = get(path)
        else:
            # An invalid reply proves nothing. Leave the lookup recoverable:
            # on retry, read the server first and only resubmit if missing.
            if not matches(reply, item, ack):
                return False
            stamp = {k: reply[k] for k in ("session_id", "artifact_id", "rule_id", "digest")}
            with conn:
                conn.execute("""UPDATE lessons SET ack=? WHERE target=? AND rule_id=? AND ack IS NULL""",
                             (json.dumps(stamp), target, key))
            ack = stamp
            check = get(path)
    if not matches(check, item, ack):
        return False
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        current = conn.execute("SELECT ack FROM lessons WHERE target=? AND rule_id=?", (target, key)).fetchone()
        if not current or (current[0] and not matches(check, item, json.loads(current[0]))):
            return False
        attested = {k: check[k] for k in ("session_id", "artifact_id", "rule_id", "digest")}
        conn.execute("UPDATE lessons SET state='confirmed',ack=? WHERE target=? AND rule_id=?",
                     (json.dumps(attested), target, key))
    return True


def _retry(conn, target, get, post):
    keys = conn.execute("""SELECT rule_id FROM lessons WHERE target=? AND state IN ('pending','sending')
                           ORDER BY rowid""", (target,)).fetchall()
    sent = 0
    for row in keys:
        try:
            sent += int(_deliver(conn, target, row[0], get, post))
        except (ValueError, TypeError, RuntimeError, OSError, RecursionError):
            # A damaged row or a failed readback cannot block the rest.
            continue
    return {"confirmed": sent, "pending": len(keys) - sent}


def _input(review=False):
    from brain.learning_contract import InvalidLesson, normalize

    raw = sys.stdin.buffer.read(32769)
    if len(raw) > 32768:
        raise InvalidLesson("Input exceeds 32 KiB.")
    try:
        return normalize(json.loads(raw.decode("utf-8-sig")), review=review)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise InvalidLesson("Expected one UTF-8 JSON object.") from None


def execute(args, cfg, get, post):
    from brain.learning_contract import InvalidLesson, SESSION, matches

    cmd = args.learning_command
    if cmd == "local":
        with closing(_store()) as conn:
            return {"local": [json.loads(r[0]) for r in conn.execute(
                "SELECT payload FROM lessons WHERE target='local' AND state='local' ORDER BY rowid")]}
    if cmd == "record" and args.local_only:
        item = _input()
        with closing(_store()) as conn:
            return {"state": "local", "rule_id": _queue(conn, "local", item)}
    target = _target(cfg)
    if cmd == "record":
        item = _input()
        with closing(_store()) as conn:
            key = _queue(conn, target, item)
            try:
                sent = _deliver(conn, target, key, get, post)
            except (ValueError, OSError, RuntimeError, TypeError):
                sent = False
            if not sent:
                raise InvalidLesson("Delivery is unconfirmed. Kept locally. Check the target and use learning retry.")
            return {"state": "confirmed", "rule_id": key}
    if cmd in ("retry", "run", "status"):
        with closing(_store()) as conn:
            if cmd == "status":
                local = dict(conn.execute(
                    "SELECT state,count(*) FROM lessons WHERE target IN ('local',?) GROUP BY state", (target,)
                ))
                return {**get("/learning/status"), "device": local}
            result = _retry(conn, target, get, post)
        if cmd == "retry":
            return result
        return {**post("/learning/run", {}), "device": result}
    if cmd in ("digest", "reviews"):
        params = {"limit": args.limit}
        if cmd == "reviews":
            params["offset"] = args.offset
        return get("/learning/" + cmd, params)
    if not SESSION.fullmatch(args.session):
        raise InvalidLesson("Invalid Vault session ID.")
    if cmd == "feedback":
        data = dict(session_id=args.session, event=args.event, note=args.note, helped=args.helped)
        result = post("/learning/feedback", data)
        oid = result.get("outcome_id")
        if (type(oid) is not int or oid <= 0 or result != dict(data, outcome_id=oid)
                or result != get(f"/learning/feedback/{oid}")):
            raise InvalidLesson("Unconfirmed feedback receipt.")
        return result
    path = f"/learning/reviews/{args.session}/{cmd}"
    if cmd == "dismiss":
        return post(path, {})
    item = _input(review=True)
    ack = post(path, item)
    if not matches(ack, item) or not matches(get("/learning/lessons/" + ack["rule_id"]), item, ack):
        raise InvalidLesson("Unconfirmed approval receipt.")
    return {"state": "confirmed", "rule_id": ack["rule_id"]}
