"""Authenticated personal learning endpoints. Never return submitted evidence in errors."""
from __future__ import annotations

import json
import time
from contextlib import contextmanager

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from brain import database as db, learning
from brain.auth_company import company_vault_enabled
from brain.learning_contract import InvalidLesson, RULE_ID, SESSION, normalize
from brain.workers import learning_worker


def _personal():
    if company_vault_enabled():
        raise HTTPException(403, "Personal learning is unavailable in organization mode.")


router = APIRouter(prefix="/learning", tags=["learning"], dependencies=[Depends(_personal)])


async def _payload(request: Request):
    # Avoid framework validation responses which can echo the submitted payload.
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > 32768:
            raise HTTPException(413, "Learning input is too large.")
        data.extend(chunk)
    try:
        value = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError):
        raise HTTPException(422, "Expected one UTF-8 JSON object.") from None
    if not isinstance(value, dict):
        raise HTTPException(422, "Expected one JSON object.")
    return value


@contextmanager
def _write():
    try:
        with db.transaction(immediate=True) as conn:
            yield conn
    except InvalidLesson as exc:
        raise HTTPException(422, str(exc)) from None
    except learning.Conflict as exc:
        raise HTTPException(409, str(exc)) from None
    except LookupError:
        raise HTTPException(404, "Unknown review.") from None


@router.post("/lessons")
def record_lesson(data: dict = Depends(_payload)):
    with _write() as conn:
        return learning.record(conn, normalize(data))


@router.get("/lessons/{key}")
def lesson_receipt(key: str):
    try:
        if RULE_ID.fullmatch(key):
            return learning.receipt(db.get_connection(), key)
    except LookupError:
        pass
    raise HTTPException(404, "Unknown lesson.")


@router.post("/feedback")
def rate_result(data: dict = Depends(_payload)):
    if (set(data) != {"session_id", "event", "note", "helped"}
            or not isinstance(data["session_id"], str)):
        raise HTTPException(422, "Expected a session, event, note and verdict.")
    with _write() as conn:
        return learning.feedback(conn, data["session_id"], data["event"], data["note"], data["helped"])


@router.get("/feedback/{oid}")
def feedback_receipt(oid: int):
    rows = db.read_query(
        """SELECT id AS outcome_id,session_id,recall_event_id AS event,item_id AS note,helped
           FROM note_outcomes WHERE id=? AND item_type='note' AND recall_event_id IS NOT NULL""", (oid,)
    )
    if not rows:
        raise HTTPException(404, "Unknown feedback receipt.")
    return {**rows[0], "helped": bool(rows[0]["helped"])}


@router.get("/status")
def learning_status():
    result = learning.status()
    enabled = learning_worker.enabled()
    last = result["last_hourly"]
    if not enabled:
        state = "disabled"
    elif last is None:
        state = "awaiting-first-run"
    elif time.time() > last + learning_worker.INTERVAL + 300:
        state = "overdue"
    else:
        state = "current"
    return {**result, "hourly_enabled": enabled, "hourly_status": state,
            "interval_seconds": learning_worker.INTERVAL}


@router.post("/run")
def run_audit():
    return learning_worker.run_once(manual=True)


@router.get("/digest")
def lesson_digest(limit: int = Query(10, ge=1, le=50)):
    return {"lessons": learning.digest(db.get_connection(), limit)}


@router.get("/reviews")
def reviews(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
    rows = db.read_query(
        """SELECT a.session_id,a.finding,a.feedback FROM learning_audits a
           JOIN sessions s ON s.id=a.session_id
           WHERE a.decision='review' AND s.ended_at IS NOT NULL
           ORDER BY s.ended_at DESC,s.id LIMIT ? OFFSET ?""", (limit, offset)
    )
    return {"reviews": rows}


@router.post("/reviews/{sid}/approve")
def approve(sid: str, data: dict = Depends(_payload)):
    if not SESSION.fullmatch(sid):
        raise HTTPException(404, "Unknown review.")
    with _write() as conn:
        return learning.decide(conn, sid, data)


@router.post("/reviews/{sid}/dismiss")
def dismiss(sid: str):
    if not SESSION.fullmatch(sid):
        raise HTTPException(404, "Unknown review.")
    with _write() as conn:
        return learning.decide(conn, sid, None)
