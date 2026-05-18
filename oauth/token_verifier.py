"""
DualTokenVerifier — accepts both OAuth JWT tokens and raw MCP_TOKEN.

This allows the server to work with:
  - Claude.ai (OAuth flow → JWT tokens)
  - OpenAI (raw Bearer token)
  - Cursor / Claude Desktop (raw Bearer token or query param)
"""

from __future__ import annotations

import logging
from typing import Optional

from mcp.server.auth.provider import AccessToken, TokenVerifier

from .jwt_utils import RSAKeyManager

logger = logging.getLogger("mcp-oauth")


class DualTokenVerifier(TokenVerifier):
    """Verifies bearer tokens from both OAuth JWT flow and raw MCP_TOKEN.

    Checks in order:
      1. Try to decode as JWT (RS256) from the OAuth authorization server
      2. Fall back to direct MCP_TOKEN comparison
    """

    def __init__(
        self,
        *,
        keys: RSAKeyManager,
        mcp_token: str,
        audience: str,
        issuer: str,
    ) -> None:
        self._keys = keys
        self._mcp_token = mcp_token
        self._audience = audience
        self._issuer = issuer

    async def verify_token(self, token: str) -> Optional[AccessToken]:
        # 1) Try JWT verification
        claims = self._keys.verify_jwt(
            token, audience=self._audience, issuer=self._issuer
        )
        if claims is not None:
            scopes = claims.get("scope", "").split()
            return AccessToken(
                token=token,
                client_id=claims.get("client_id", "oauth-client"),
                scopes=scopes,
                expires_at=claims.get("exp"),
            )

        # 2) Fall back to raw MCP_TOKEN comparison
        if self._mcp_token and token == self._mcp_token:
            return AccessToken(
                token=token,
                client_id="direct",
                scopes=["mcp:read", "mcp:write"],
            )

        logger.debug("Token verification failed (neither valid JWT nor MCP_TOKEN)")
        return None
