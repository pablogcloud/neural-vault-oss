# brain/oauth_provider.py
"""OAuth 2.1 provider with disk persistence for Neural Vault MCP server.

Based on the working v2 provider but adds JSON persistence so tokens
survive restarts. Uses MCP SDK types (OAuthClientInformationFull,
OAuthToken, StoredAuthCode, etc.) for compatibility.
"""
from __future__ import annotations

import json
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlencode

from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationParams,
    OAuthAuthorizationServerProvider,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from brain.config import STATE_DIR

TOKEN_EXPIRY = 86400 * 30  # 30 days

CLIENTS_FILE = STATE_DIR / "oauth_clients.json"
TOKENS_FILE = STATE_DIR / "oauth_tokens.json"


def _load_json(path):
    # type: (Path) -> Dict[str, Any]
    if path.exists():
        return json.loads(path.read_text())
    return {}


def _save_json(path, data):
    # type: (Path, Dict[str, Any]) -> None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))


@dataclass
class StoredAuthCode:
    code: str
    client_id: str
    redirect_uri: str
    code_challenge: str
    scopes: List[str]
    expires_at: float
    resource: Optional[str] = None
    redirect_uri_provided_explicitly: bool = True


@dataclass
class StoredRefreshToken:
    token: str
    client_id: str
    scopes: List[str]
    expires_at: float


@dataclass
class StoredAccessToken:
    token: str
    client_id: str
    scopes: List[str]
    expires_at: float


class PersistentOAuthProvider(
    OAuthAuthorizationServerProvider[StoredAuthCode, StoredRefreshToken, StoredAccessToken]
):
    """Disk-persistent OAuth provider for single-user personal MCP server."""

    def __init__(self, issuer_url):
        # type: (str) -> None
        self.issuer_url = issuer_url
        self._auth_codes = {}  # type: Dict[str, StoredAuthCode]

    # -- Client Registration (persisted to disk) --

    async def get_client(self, client_id):
        # type: (str) -> Optional[OAuthClientInformationFull]
        clients = _load_json(CLIENTS_FILE)
        data = clients.get(client_id)
        if data:
            return OAuthClientInformationFull(**data)
        return None

    async def register_client(self, client_info):
        # type: (OAuthClientInformationFull) -> None
        if client_info.client_id is None:
            raise ValueError("client_id is required")
        clients = _load_json(CLIENTS_FILE)
        clients[client_info.client_id] = client_info.model_dump(mode="json")
        _save_json(CLIENTS_FILE, clients)

    # -- Authorization (in-memory, short-lived codes) --

    async def authorize(self, client, params):
        # type: (OAuthClientInformationFull, AuthorizationParams) -> str
        code = secrets.token_urlsafe(32)
        self._auth_codes[code] = StoredAuthCode(
            code=code,
            client_id=client.client_id or "",
            redirect_uri=str(params.redirect_uri),
            code_challenge=params.code_challenge,
            scopes=params.scopes or [],
            expires_at=time.time() + 300,
            resource=params.resource,
            redirect_uri_provided_explicitly=params.redirect_uri_provided_explicitly,
        )
        redirect = str(params.redirect_uri)
        separator = "&" if "?" in redirect else "?"
        query = urlencode({"code": code, "state": params.state or ""})
        return "%s%s%s" % (redirect, separator, query)

    async def load_authorization_code(self, client, authorization_code):
        # type: (OAuthClientInformationFull, str) -> Optional[StoredAuthCode]
        stored = self._auth_codes.get(authorization_code)
        if stored and stored.expires_at > time.time():
            return stored
        if stored:
            del self._auth_codes[authorization_code]
        return None

    # -- Token Exchange (persisted to disk) --

    async def exchange_authorization_code(self, client, authorization_code):
        # type: (OAuthClientInformationFull, StoredAuthCode) -> OAuthToken
        self._auth_codes.pop(authorization_code.code, None)

        access = secrets.token_urlsafe(48)
        refresh = secrets.token_urlsafe(48)

        tokens = _load_json(TOKENS_FILE)
        tokens[access] = {
            "token": access,
            "client_id": authorization_code.client_id,
            "scopes": authorization_code.scopes,
            "expires_at": time.time() + TOKEN_EXPIRY,
            "type": "access",
        }
        tokens[refresh] = {
            "token": refresh,
            "client_id": authorization_code.client_id,
            "scopes": authorization_code.scopes,
            "expires_at": time.time() + TOKEN_EXPIRY * 2,
            "type": "refresh",
        }
        _save_json(TOKENS_FILE, tokens)

        return OAuthToken(
            access_token=access,
            token_type="Bearer",
            expires_in=TOKEN_EXPIRY,
            refresh_token=refresh,
        )

    async def load_refresh_token(self, client, refresh_token):
        # type: (OAuthClientInformationFull, str) -> Optional[StoredRefreshToken]
        tokens = _load_json(TOKENS_FILE)
        data = tokens.get(refresh_token)
        if data and data.get("type") == "refresh" and data["expires_at"] > time.time():
            return StoredRefreshToken(
                token=data["token"],
                client_id=data["client_id"],
                scopes=data["scopes"],
                expires_at=data["expires_at"],
            )
        if data:
            del tokens[refresh_token]
            _save_json(TOKENS_FILE, tokens)
        return None

    async def exchange_refresh_token(self, client, refresh_token, scopes):
        # type: (OAuthClientInformationFull, StoredRefreshToken, List[str]) -> OAuthToken
        tokens = _load_json(TOKENS_FILE)
        tokens.pop(refresh_token.token, None)

        access = secrets.token_urlsafe(48)
        new_refresh = secrets.token_urlsafe(48)

        tokens[access] = {
            "token": access,
            "client_id": refresh_token.client_id,
            "scopes": scopes or refresh_token.scopes,
            "expires_at": time.time() + TOKEN_EXPIRY,
            "type": "access",
        }
        tokens[new_refresh] = {
            "token": new_refresh,
            "client_id": refresh_token.client_id,
            "scopes": scopes or refresh_token.scopes,
            "expires_at": time.time() + TOKEN_EXPIRY * 2,
            "type": "refresh",
        }
        _save_json(TOKENS_FILE, tokens)

        return OAuthToken(
            access_token=access,
            token_type="Bearer",
            expires_in=TOKEN_EXPIRY,
            refresh_token=new_refresh,
        )

    async def load_access_token(self, token):
        # type: (str) -> Optional[StoredAccessToken]
        tokens = _load_json(TOKENS_FILE)
        data = tokens.get(token)
        if data and data.get("type") == "access" and data["expires_at"] > time.time():
            return StoredAccessToken(
                token=data["token"],
                client_id=data["client_id"],
                scopes=data["scopes"],
                expires_at=data["expires_at"],
            )
        if data:
            del tokens[token]
            _save_json(TOKENS_FILE, tokens)
        return None

    async def revoke_token(self, token):
        # type: (Union[StoredAccessToken, StoredRefreshToken]) -> None
        tokens = _load_json(TOKENS_FILE)
        tokens.pop(token.token, None)
        _save_json(TOKENS_FILE, tokens)
