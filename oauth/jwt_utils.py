"""RSA key management and JWT token operations for the OAuth server."""

from __future__ import annotations

import json
import os
import base64
import time
import logging
from pathlib import Path
from typing import Optional

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

logger = logging.getLogger("mcp-oauth")

_KEY_DIR = Path(__file__).resolve().parent.parent / "data"
_KEY_FILE = _KEY_DIR / "jwt_keys.json"


def _ensure_dir() -> None:
    _KEY_DIR.mkdir(parents=True, exist_ok=True)


def _int_to_base64url(n: int) -> str:
    """Convert a Python int to an unpadded Base64url string (for JWK)."""
    byte_length = (n.bit_length() + 7) // 8
    raw = n.to_bytes(byte_length, byteorder="big")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


class RSAKeyManager:
    """Manages a persistent RSA-2048 key pair for JWT signing.

    Keys are generated once and saved to data/jwt_keys.json so that
    tokens issued before a restart remain valid.
    """

    KID = "mcp-key-1"

    def __init__(self) -> None:
        self._private_key: Optional[rsa.RSAPrivateKey] = None
        self._public_key: Optional[rsa.RSAPublicKey] = None
        self._load_or_generate()

    def _load_or_generate(self) -> None:
        _ensure_dir()
        if _KEY_FILE.exists():
            try:
                data = json.loads(_KEY_FILE.read_text())
                self._private_key = serialization.load_pem_private_key(
                    data["private_pem"].encode(), password=None
                )
                self._public_key = self._private_key.public_key()
                logger.info("Loaded RSA key pair from %s", _KEY_FILE)
                return
            except Exception:
                logger.warning("Failed to load saved keys, regenerating")

        self._private_key = rsa.generate_private_key(
            public_exponent=65537, key_size=2048
        )
        self._public_key = self._private_key.public_key()

        pem = self._private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode()

        _KEY_FILE.write_text(json.dumps({"private_pem": pem}))
        os.chmod(str(_KEY_FILE), 0o600)
        logger.info("Generated new RSA key pair → %s", _KEY_FILE)

    # ── JWT operations ───────────────────────────────────────

    def sign_jwt(
        self,
        *,
        sub: str,
        aud: str,
        iss: str,
        scope: str,
        client_id: str,
        ttl_seconds: int = 3600,
    ) -> str:
        now = int(time.time())
        payload = {
            "sub": sub,
            "aud": aud,
            "iss": iss,
            "scope": scope,
            "client_id": client_id,
            "iat": now,
            "exp": now + ttl_seconds,
        }
        return jwt.encode(
            payload,
            self._private_key,
            algorithm="RS256",
            headers={"kid": self.KID},
        )

    def verify_jwt(self, token: str, *, audience: str, issuer: str) -> Optional[dict]:
        """Verify and decode a JWT. Returns claims dict or None."""
        try:
            return jwt.decode(
                token,
                self._public_key,
                algorithms=["RS256"],
                audience=audience,
                issuer=issuer,
            )
        except jwt.PyJWTError:
            return None

    # ── JWKS ─────────────────────────────────────────────────

    def jwks(self) -> dict:
        """Return the JSON Web Key Set containing the public key."""
        pub_numbers = self._public_key.public_numbers()
        return {
            "keys": [
                {
                    "kty": "RSA",
                    "use": "sig",
                    "alg": "RS256",
                    "kid": self.KID,
                    "n": _int_to_base64url(pub_numbers.n),
                    "e": _int_to_base64url(pub_numbers.e),
                }
            ]
        }
