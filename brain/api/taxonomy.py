# brain/api/taxonomy.py
"""Taxonomy proposals — surface candidate taxonomy.yaml changes from sessions.

Workflow:
- Interactive session (or autonomous job) calls POST /taxonomy/proposals with
  a current_value (optional) and a proposed_value, plus evidence note IDs.
- Owner reviews via GET /taxonomy/proposals?status=pending and accepts/rejects
  via POST /taxonomy/proposals/{id}/decide.
- Phase 3 nightly digest may auto-accept high-confidence proposals.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from brain.database import read_query, write_query

router = APIRouter(prefix="/taxonomy", tags=["taxonomy"])


class TaxonomyProposalRequest(BaseModel):
    proposed_value: str
    current_value: Optional[str] = None
    evidence_note_ids: List[str] = Field(default_factory=list)
    confidence: float = 0.5
    proposer_session_id: Optional[str] = None


class TaxonomyDecision(BaseModel):
    status: str  # "accepted" or "rejected"
    decided_by: str = "user"


@router.post("/proposals")
async def create_proposal(req: TaxonomyProposalRequest):
    """Stage a taxonomy change proposal for review."""
    if not req.proposed_value.strip():
        raise HTTPException(status_code=400, detail="proposed_value is required")
    now = datetime.now(timezone.utc).isoformat()
    proposal_id = write_query(
        """INSERT INTO taxonomy_proposals
           (proposer_session_id, current_value, proposed_value,
            evidence_note_ids, confidence, status, created_at)
           VALUES (?, ?, ?, ?, ?, 'pending', ?)""",
        (
            req.proposer_session_id,
            req.current_value,
            req.proposed_value,
            json.dumps(req.evidence_note_ids),
            req.confidence,
            now,
        ),
    )
    return {"proposal_id": proposal_id, "status": "pending"}


@router.get("/proposals")
async def list_proposals(status: str = "pending", limit: int = 50):
    """List taxonomy proposals filtered by status."""
    rows = read_query(
        """SELECT * FROM taxonomy_proposals
           WHERE status = ? ORDER BY created_at DESC LIMIT ?""",
        (status, limit),
    )
    return [dict(r) for r in rows]


@router.post("/proposals/{proposal_id}/decide")
async def decide_proposal(proposal_id: int, decision: TaxonomyDecision):
    """Accept or reject a pending proposal."""
    from brain.auth_company import enforce_company_admin_here

    enforce_company_admin_here()
    if decision.status not in ("accepted", "rejected"):
        raise HTTPException(
            status_code=400,
            detail="status must be 'accepted' or 'rejected'",
        )
    existing = read_query(
        "SELECT * FROM taxonomy_proposals WHERE id = ?",
        (proposal_id,),
    )
    if not existing:
        raise HTTPException(status_code=404, detail=f"proposal {proposal_id} not found")
    if existing[0]["status"] != "pending":
        raise HTTPException(
            status_code=400,
            detail=f"proposal {proposal_id} already decided: {existing[0]['status']}",
        )
    now = datetime.now(timezone.utc).isoformat()
    write_query(
        """UPDATE taxonomy_proposals
           SET status = ?, decided_at = ?, decided_by = ?
           WHERE id = ?""",
        (decision.status, now, decision.decided_by, proposal_id),
    )
    return {"proposal_id": proposal_id, "status": decision.status}
