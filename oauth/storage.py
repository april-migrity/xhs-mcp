"""Storage for OAuth entities (clients, auth codes, refresh tokens).

Clients and auth codes are in-memory only (clients re-register via DCR).
Refresh tokens are persisted to disk so they survive server restarts.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Optional

from .models import OAuthClient, AuthorizationCode, RefreshToken

logger = logging.getLogger("mcp-oauth")

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_REFRESH_FILE = _DATA_DIR / "refresh_tokens.json"


class OAuthStorage:
    """Thread-safe store for OAuth server state.

    Clients and auth codes live in memory (DCR handles re-registration).
    Refresh tokens are persisted to data/refresh_tokens.json so that
    long-lived sessions survive server restarts.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: dict[str, OAuthClient] = {}
        self._auth_codes: dict[str, AuthorizationCode] = {}
        self._refresh_tokens: dict[str, RefreshToken] = {}
        self._load_refresh_tokens()

    # ── Clients ──────────────────────────────────────────────

    def save_client(self, client: OAuthClient) -> None:
        with self._lock:
            self._clients[client.client_id] = client

    def get_client(self, client_id: str) -> Optional[OAuthClient]:
        with self._lock:
            return self._clients.get(client_id)

    # ── Authorization Codes ──────────────────────────────────

    def save_auth_code(self, code: AuthorizationCode) -> None:
        with self._lock:
            self._auth_codes[code.code] = code

    def consume_auth_code(self, code: str) -> Optional[AuthorizationCode]:
        """Return and mark an auth code as used (one-time use)."""
        with self._lock:
            ac = self._auth_codes.get(code)
            if ac is None or ac.used or ac.is_expired:
                return None
            ac.used = True
            return ac

    # ── Refresh Tokens ───────────────────────────────────────

    def save_refresh_token(self, rt: RefreshToken) -> None:
        with self._lock:
            self._refresh_tokens[rt.token] = rt
            self._persist_refresh_tokens()

    def consume_refresh_token(self, token: str) -> Optional[RefreshToken]:
        """Validate and revoke a refresh token (rotation: one-time use).

        Returns the token if valid, or None. The old token is revoked so
        only the newly issued replacement can be used.
        """
        with self._lock:
            rt = self._refresh_tokens.get(token)
            if rt is None or rt.revoked or rt.is_expired:
                return None
            rt.revoked = True
            self._persist_refresh_tokens()
            return rt

    # ── Cleanup ──────────────────────────────────────────────

    def cleanup_expired(self) -> int:
        """Remove expired auth codes and revoked/expired refresh tokens."""
        now = time.time()
        with self._lock:
            expired_codes = [k for k, v in self._auth_codes.items() if v.expires_at < now]
            for k in expired_codes:
                del self._auth_codes[k]

            stale_rts = [
                k for k, v in self._refresh_tokens.items()
                if v.is_expired or v.revoked
            ]
            for k in stale_rts:
                del self._refresh_tokens[k]

            if stale_rts:
                self._persist_refresh_tokens()

            return len(expired_codes) + len(stale_rts)

    # ── Disk persistence (refresh tokens only) ───────────────

    def _persist_refresh_tokens(self) -> None:
        """Write live (non-revoked, non-expired) refresh tokens to disk."""
        _DATA_DIR.mkdir(parents=True, exist_ok=True)
        now = time.time()
        records = [
            {
                "token": rt.token,
                "client_id": rt.client_id,
                "scope": rt.scope,
                "expires_at": rt.expires_at,
            }
            for rt in self._refresh_tokens.values()
            if not rt.revoked and rt.expires_at > now
        ]
        try:
            _REFRESH_FILE.write_text(json.dumps(records, indent=2))
        except Exception:
            logger.warning("Failed to persist refresh tokens to %s", _REFRESH_FILE)

    def _load_refresh_tokens(self) -> None:
        """Load refresh tokens from disk on startup."""
        if not _REFRESH_FILE.exists():
            return
        try:
            records = json.loads(_REFRESH_FILE.read_text())
            now = time.time()
            for rec in records:
                if rec["expires_at"] > now:
                    self._refresh_tokens[rec["token"]] = RefreshToken(
                        token=rec["token"],
                        client_id=rec["client_id"],
                        scope=rec["scope"],
                        expires_at=rec["expires_at"],
                    )
            logger.info(
                "Loaded %d refresh token(s) from %s",
                len(self._refresh_tokens), _REFRESH_FILE,
            )
        except Exception:
            logger.warning("Failed to load refresh tokens from %s", _REFRESH_FILE)
