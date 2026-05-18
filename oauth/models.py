"""Data models for the OAuth 2.1 authorization server."""

from __future__ import annotations

import time
import secrets
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class OAuthClient:
    """A dynamically registered OAuth client (RFC 7591)."""

    client_id: str
    client_secret: Optional[str] = None
    redirect_uris: list[str] = field(default_factory=list)
    grant_types: list[str] = field(default_factory=lambda: ["authorization_code"])
    response_types: list[str] = field(default_factory=lambda: ["code"])
    client_name: Optional[str] = None
    scope: str = "mcp:read mcp:write"
    token_endpoint_auth_method: str = "none"
    registered_at: float = field(default_factory=time.time)


@dataclass
class AuthorizationCode:
    """An issued authorization code, pending exchange for a token."""

    code: str
    client_id: str
    redirect_uri: str
    scope: str
    code_challenge: str
    code_challenge_method: str  # "S256"
    expires_at: float
    used: bool = False

    @property
    def is_expired(self) -> bool:
        return time.time() > self.expires_at


@dataclass
class RefreshToken:
    """A long-lived refresh token that can be exchanged for new access tokens."""

    token: str
    client_id: str
    scope: str
    expires_at: float
    revoked: bool = False

    @property
    def is_expired(self) -> bool:
        return time.time() > self.expires_at


def generate_client_id() -> str:
    return f"client_{secrets.token_urlsafe(24)}"


def generate_client_secret() -> str:
    return secrets.token_urlsafe(48)


def generate_auth_code() -> str:
    return secrets.token_urlsafe(32)


def generate_refresh_token() -> str:
    return secrets.token_urlsafe(48)
