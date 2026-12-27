# brain/api/profiles.py
"""Admin endpoints to list and issue company agent profile keys."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from brain.auth_company import require_admin
from brain.profiles import issue_profile, list_profiles

router = APIRouter(prefix="/profiles", tags=["profiles"])


class IssueProfileRequest(BaseModel):
    slug: str = Field(..., min_length=2, max_length=80)
    display_name: str = Field(..., min_length=2, max_length=120)
    surface: str = Field(..., min_length=2, max_length=40)
    employee_email: Optional[str] = None


@router.get("/")
async def profiles_list(request: Request):
    require_admin(request)
    rows = list_profiles(include_inactive=True)
    return [
        {
            "id": profile.id,
            "slug": profile.slug,
            "display_name": profile.display_name,
            "employee_email": profile.employee_email,
            "surface": profile.surface,
            "key_prefix": profile.key_prefix,
            "active": profile.active,
        }
        for profile in rows
    ]


@router.post("/issue")
async def profiles_issue(req: IssueProfileRequest, request: Request):
    """Issue or rotate a profile key. The raw key is returned once."""
    require_admin(request)
    try:
        profile, raw = issue_profile(
            slug=req.slug,
            display_name=req.display_name,
            surface=req.surface,
            employee_email=req.employee_email,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "id": profile.id,
        "slug": profile.slug,
        "display_name": profile.display_name,
        "employee_email": profile.employee_email,
        "surface": profile.surface,
        "key_prefix": profile.key_prefix,
        "api_key": raw,
        "warning": "Store api_key now; only key_prefix is retained server-side.",
    }
