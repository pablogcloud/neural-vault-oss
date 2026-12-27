# brain/access.py
"""Company-vault identity check and the one read rule.

Employees read through a portal-signed EdDSA token. The admin token and a
service profile bypass the rule. A retracted note stays hidden on the read
handlers even for those bypasses; note_visible itself returns True for an
admin identity so the rule bypass is total.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Mapping, Optional

import jwt
from fastapi import APIRouter
from jwt import InvalidTokenError

from brain.note_visibility import resolved_valid_until

AUDIENCE = os.environ.get("VAULT_IDENTITY_AUDIENCE", "neural-vault-org")
ISSUER = os.environ.get("VAULT_IDENTITY_ISSUER", "neural-vault-auth")
LEEWAY_SECONDS = 30
JTI_TTL_SECONDS = 120
MAX_CLAIM_LIST = 200

_SENSITIVITIES = ("unknown", "public", "internal", "restricted", "confidential")
_jti_seen: dict[str, float] = {}
_today_override: Optional[date] = None

graph_router = APIRouter()


class IdentityError(Exception):
    """The identity header is absent, forged, expired, or replayed."""


@dataclass(frozen=True)
class Identity:
    sub: str
    uid: str
    email: str
    owner: bool
    confidential: bool
    internal: bool
    projects: tuple
    divisions: tuple
    review_projects: tuple
    review_divisions: tuple
    jti: str = ""
    admin: bool = False
    denied: bool = False

    @staticmethod
    def admin_reader() -> "Identity":
        return Identity(
            sub="",
            uid="",
            email="",
            owner=True,
            confidential=True,
            internal=True,
            projects=(),
            divisions=(),
            review_projects=(),
            review_divisions=(),
            admin=True,
        )

    @staticmethod
    def deny() -> "Identity":
        return Identity(
            sub="",
            uid="",
            email="",
            owner=False,
            confidential=False,
            internal=False,
            projects=(),
            divisions=(),
            review_projects=(),
            review_divisions=(),
            denied=True,
        )

    @classmethod
    def from_mapping(cls, raw: Mapping) -> "Identity":
        def flag(name: str) -> bool:
            value = raw.get(name)
            if not isinstance(value, bool):
                raise IdentityError("bad claim")
            return value

        def texts(name: str) -> tuple:
            value = raw.get(name)
            if value is None:
                return ()
            if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                raise IdentityError("bad claim")
            if len(value) > MAX_CLAIM_LIST:
                raise IdentityError("claim list too large")
            return tuple(value)

        sub = raw.get("sub")
        if not isinstance(sub, str) or not sub.strip():
            raise IdentityError("bad claim")
        return cls(
            sub=sub.strip(),
            uid=str(raw.get("uid") or ""),
            email=str(raw.get("email") or ""),
            owner=flag("owner"),
            confidential=flag("confidential"),
            internal=flag("internal"),
            projects=texts("projects"),
            divisions=texts("divisions"),
            review_projects=texts("reviewProjects"),
            review_divisions=texts("reviewDivisions"),
            jti=str(raw.get("jti") or ""),
        )


def marks_note_access(fn):
    """Mark a handler that can return note content. The matrix requires it."""
    fn.__access_mark__ = "note_visible"
    return fn


def clear_jti_cache() -> None:
    _jti_seen.clear()


def set_today(value: Optional[date]) -> None:
    """Pin the expiry clock. Tests use 2026-11-02. Production passes None."""
    global _today_override
    _today_override = value


def today_utc() -> date:
    if _today_override is not None:
        return _today_override
    return datetime.now(timezone.utc).date()


def _public_keys() -> dict[str, str]:
    keys: dict[str, str] = {}

    def add(raw: str, kid_env: str) -> None:
        text = os.environ.get(raw, "").strip()
        if not text:
            return
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise IdentityError("bad public key") from exc
            kid = str(parsed.get("kid") or "").strip()
            pem = str(parsed.get("pem") or "").strip()
            if not kid or not pem:
                raise IdentityError("bad public key")
            keys[kid] = pem
            return
        kid = os.environ.get(kid_env, "").strip()
        if kid:
            keys[kid] = text

    add("VAULT_IDENTITY_PUBLIC_KEY", "VAULT_IDENTITY_KID")
    add("VAULT_IDENTITY_PUBLIC_KEY_PREVIOUS", "VAULT_IDENTITY_KID_PREVIOUS")
    return keys


def _remember_jti(jti: str, now: float) -> None:
    stale = [item for item, seen_at in _jti_seen.items() if now - seen_at > JTI_TTL_SECONDS]
    for item in stale:
        _jti_seen.pop(item, None)
    seen_at = _jti_seen.get(jti)
    if seen_at is not None and now - seen_at <= JTI_TTL_SECONDS:
        raise IdentityError("replayed jti")
    _jti_seen[jti] = now


def verify_identity(header: Optional[str], now: float) -> Identity:
    """Verify X-Vault-Identity. `now` is epoch seconds. Leeway is 30s."""
    token = (header or "").strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    if not token or token.count(".") != 2:
        raise IdentityError("malformed token")
    try:
        unverified = jwt.get_unverified_header(token)
    except InvalidTokenError as exc:
        raise IdentityError("malformed token") from exc
    if unverified.get("alg") != "EdDSA":
        raise IdentityError("alg refused")
    kid = unverified.get("kid")
    if not isinstance(kid, str) or not kid:
        raise IdentityError("unknown kid")
    keys = _public_keys()
    pem = keys.get(kid)
    if not pem:
        raise IdentityError("unknown kid")
    try:
        claims = jwt.decode(
            token,
            pem,
            algorithms=["EdDSA"],
            audience=os.environ.get("VAULT_IDENTITY_AUDIENCE", AUDIENCE),
            issuer=os.environ.get("VAULT_IDENTITY_ISSUER", ISSUER),
            options={
                "verify_exp": False,
                "verify_iat": False,
                "require": ["exp", "iat", "iss", "aud", "sub", "jti"],
            },
        )
    except InvalidTokenError as exc:
        raise IdentityError("signature refused") from exc

    try:
        iat = int(claims["iat"])
        exp = int(claims["exp"])
    except (TypeError, ValueError) as exc:
        raise IdentityError("bad times") from exc
    if exp - iat > 60:
        raise IdentityError("token lifetime")
    if iat < now - 90:
        raise IdentityError("iat too old")
    if iat > now + LEEWAY_SECONDS:
        raise IdentityError("token not yet valid")
    if exp < now - LEEWAY_SECONDS:
        raise IdentityError("token expired")
    jti = claims.get("jti")
    if not isinstance(jti, str) or not jti:
        raise IdentityError("bad jti")
    _remember_jti(jti, now)
    identity = Identity.from_mapping(claims)
    return Identity(
        sub=identity.sub,
        uid=identity.uid,
        email=identity.email,
        owner=identity.owner,
        confidential=identity.confidential,
        internal=identity.internal,
        projects=identity.projects,
        divisions=identity.divisions,
        review_projects=identity.review_projects,
        review_divisions=identity.review_divisions,
        jti=jti,
    )


def _json_list(value) -> Optional[list]:
    if value is None:
        return []
    if isinstance(value, list):
        if any(not isinstance(item, str) for item in value):
            return None
        return list(value)
    if isinstance(value, str):
        text = value.strip()
        if text in ("", "[]"):
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
            return parsed
        return None
    return None


def _date_text(value) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text[:10]


def _expired(value, today: date) -> bool:
    stamp = _date_text(value)
    if stamp is None:
        return False
    return stamp < today.isoformat()


def note_visible(identity: Identity, note: Mapping, today: Optional[date] = None) -> bool:
    """True when this identity may read this note. Implements §2 exactly."""
    if identity.denied:
        return False
    if identity.admin:
        return True
    clock = today or today_utc()
    if note.get("publication_state") != "published":
        return False
    # NULL is not retracted. An empty string is a legacy tombstone, same as a time.
    if "retracted_at" in note and note.get("retracted_at") is not None:
        return False
    if _expired(resolved_valid_until(note.get("valid_until"), note.get("tags")), clock):
        return False

    projects = _json_list(note.get("project_ids"))
    grants = _json_list(note.get("reader_grants"))
    if projects is None or grants is None:
        return False
    division = str(note.get("division") or "").strip()
    raw_sensitivity = note.get("sensitivity")
    if raw_sensitivity is None or not str(raw_sensitivity).strip():
        sensitivity = "unknown"
    else:
        # A padded value is not a canonical label. Do not strip it into one.
        sensitivity = str(raw_sensitivity)
    if sensitivity not in _SENSITIVITIES or sensitivity == "public":
        return False

    project_set = set(projects)
    if sensitivity == "unknown":
        if not identity.owner:
            return False
    elif sensitivity == "internal":
        if not identity.internal:
            return False
    elif sensitivity == "restricted":
        review_hit = bool(set(identity.review_projects) & project_set)
        division_hit = (not projects) and bool(division) and division in identity.review_divisions
        if not (identity.confidential or review_hit or division_hit):
            return False
    elif sensitivity == "confidential":
        if not identity.confidential:
            return False

    if identity.sub in grants:
        return True
    if projects:
        return bool(set(identity.projects) & project_set)
    if division:
        return division in identity.divisions
    return True


def visible_notes_sql(identity: Identity, today: Optional[date] = None) -> tuple[str, list]:
    """SQL twin of note_visible. Bind the returned params in order."""
    if identity.denied:
        return "0=1", []
    if identity.admin:
        return "1=1", []
    clock = (today or today_utc()).isoformat()
    review_flag, review_params = _sql_membership("project_ids", identity.review_projects)
    division_params = list(identity.review_divisions)
    if identity.review_divisions:
        division_sql = "division IN (" + ",".join("?" for _ in identity.review_divisions) + ")"
    else:
        division_sql = "0"
    project_flag, project_params = _sql_membership("project_ids", identity.projects)
    if identity.divisions:
        div_sql = "division IN (" + ",".join("?" for _ in identity.divisions) + ")"
        div_params = list(identity.divisions)
    else:
        div_sql = "0"
        div_params = []
    sql = f"""(
        publication_state = 'published'
        AND retracted_at IS NULL
        AND (
            resolved_valid_until(valid_until, tags) IS NULL
            OR SUBSTR(resolved_valid_until(valid_until, tags), 1, 10) >= ?
        )
        AND (
            (COALESCE(NULLIF(TRIM(COALESCE(sensitivity, '')), ''), 'unknown') = 'unknown' AND ? = 1)
            OR (sensitivity = 'internal' AND ? = 1)
            OR (sensitivity = 'restricted' AND (
                ? = 1
                OR {review_flag}
                OR (
                    NOT EXISTS (SELECT 1 FROM json_each(project_ids))
                    AND COALESCE(division, '') != ''
                    AND {division_sql}
                )
            ))
            OR (sensitivity = 'confidential' AND ? = 1)
        )
        AND (
            EXISTS (SELECT 1 FROM json_each(reader_grants) WHERE value = ?)
            OR (
                EXISTS (SELECT 1 FROM json_each(project_ids))
                AND {project_flag}
            )
            OR (
                NOT EXISTS (SELECT 1 FROM json_each(project_ids))
                AND COALESCE(division, '') != ''
                AND {div_sql}
            )
            OR (
                NOT EXISTS (SELECT 1 FROM json_each(project_ids))
                AND COALESCE(division, '') = ''
            )
        )
    )"""
    params: list = [
        clock,
        1 if identity.owner else 0,
        1 if identity.internal else 0,
        1 if identity.confidential else 0,
        *review_params,
        *division_params,
        1 if identity.confidential else 0,
        identity.sub,
        *project_params,
        *div_params,
    ]
    return sql, params


def _sql_membership(column: str, values: tuple) -> tuple[str, list]:
    if not values:
        return "0", []
    placeholders = ",".join("?" for _ in values)
    return (
        f"EXISTS (SELECT 1 FROM json_each({column}) WHERE value IN ({placeholders}))",
        list(values),
    )


def current_employee_identity() -> Optional[Identity]:
    """Employee identity to filter with.

    None means do not apply the rule: personal mode, no request, admin, or a
    service profile. A denied identity sees nothing.
    """
    from brain.auth_company import company_vault_enabled, current_request, get_auth

    if not company_vault_enabled():
        return None
    request = current_request()
    if request is None:
        return None
    auth = get_auth(request)
    if auth is None or auth.role == "admin":
        return None
    if auth.role == "portal_service":
        identity = getattr(request.state, "identity", None)
        return identity if identity is not None else Identity.deny()
    if auth.role == "profile":
        if _profile_is_service(auth.profile):
            return None
        return Identity.deny()
    return Identity.deny()


def _profile_is_service(profile) -> bool:
    if profile is None:
        return False
    if getattr(profile, "surface", None) == "service":
        return True
    if bool(getattr(profile, "service", 0)):
        return True
    profile_id = getattr(profile, "id", None)
    if not profile_id:
        return False
    try:
        from brain.database import read_query

        rows = read_query(
            "SELECT service FROM agent_profiles WHERE id = ?",
            (profile_id,),
        )
    except Exception:
        return False
    if not rows:
        return False
    return bool(rows[0].get("service"))


def row_allowed(row: Mapping) -> bool:
    identity = current_employee_identity()
    if identity is None:
        return True
    return note_visible(identity, row)


def access_clause() -> tuple[str, list]:
    identity = current_employee_identity()
    if identity is None:
        return "1=1", []
    return visible_notes_sql(identity)


@graph_router.get("/graph")
@marks_note_access
async def get_graph():
    """Per-caller graph. Admin sees every note that is not retracted."""
    from brain.database import read_query

    identity = current_employee_identity()
    if identity is None:
        where, params = "retracted_at IS NULL", []
    else:
        where, params = visible_notes_sql(identity)
    notes = read_query(
        f"SELECT id, title, category FROM notes WHERE {where}",
        tuple(params),
    )
    visible = {row["id"] for row in notes}
    links = read_query("SELECT source_id, target_id, relation FROM links")
    return {
        "nodes": [
            {"id": row["id"], "label": row["title"], "category": row["category"]}
            for row in notes
        ],
        "edges": [
            {
                "source": row["source_id"],
                "target": row["target_id"],
                "relation": row["relation"],
            }
            for row in links
            if row["source_id"] in visible and row["target_id"] in visible
        ],
    }
