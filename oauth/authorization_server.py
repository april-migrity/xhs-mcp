"""
OAuth 2.1 Authorization Server — Starlette Routes
===================================================
Implements the endpoints required by the MCP authorization spec (2025-06-18)
so that AI platforms (Claude.ai, etc.) can authenticate via OAuth.

Endpoints:
    GET  /.well-known/oauth-authorization-server  — AS metadata discovery
    POST /oauth/register                          — Dynamic Client Registration (RFC 7591)
    GET  /oauth/authorize                         — Authorization endpoint (shows login form)
    POST /oauth/authorize                         — Authorization endpoint (processes login)
    POST /oauth/token                             — Token endpoint
    GET  /oauth/jwks                              — JWKS (public keys)
"""

from __future__ import annotations

import hashlib
import base64
import logging
import time
from urllib.parse import urlencode

from starlette.requests import Request
from starlette.responses import JSONResponse, HTMLResponse, RedirectResponse
from starlette.routing import Route

from .models import (
    OAuthClient,
    AuthorizationCode,
    RefreshToken,
    generate_client_id,
    generate_client_secret,
    generate_auth_code,
    generate_refresh_token,
)
from .storage import OAuthStorage
from .jwt_utils import RSAKeyManager

logger = logging.getLogger("mcp-oauth")

AUTH_CODE_TTL = 600          # 10 minutes
ACCESS_TOKEN_TTL = 86_400    # 24 hours
REFRESH_TOKEN_TTL = 30 * 86_400  # 30 days


def _verify_pkce(code_verifier: str, code_challenge: str) -> bool:
    """Verify S256 PKCE: SHA256(verifier) == challenge."""
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    computed = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return computed == code_challenge


_LOGIN_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Authorize — XHS Search MCP</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
       background:#0f172a;color:#e2e8f0;display:flex;justify-content:center;
       align-items:center;min-height:100vh}
  .card{background:#1e293b;border-radius:12px;padding:2.5rem;width:100%;
        max-width:400px;box-shadow:0 20px 40px rgba(0,0,0,.4)}
  h1{font-size:1.25rem;margin-bottom:.25rem;color:#f8fafc}
  .sub{color:#94a3b8;font-size:.875rem;margin-bottom:1.5rem}
  .client-name{color:#f43f5e;font-weight:600}
  label{display:block;font-size:.875rem;color:#94a3b8;margin-bottom:.375rem}
  input[type=password]{width:100%;padding:.75rem 1rem;border:1px solid #334155;
        border-radius:8px;background:#0f172a;color:#f8fafc;font-size:1rem;
        outline:none;transition:border-color .2s}
  input[type=password]:focus{border-color:#f43f5e}
  .scopes{margin:1rem 0;padding:.75rem 1rem;background:#0f172a;
          border-radius:8px;font-size:.8rem;color:#94a3b8}
  .scopes span{color:#f43f5e}
  button{width:100%;padding:.75rem;border:none;border-radius:8px;
         background:#e11d48;color:#fff;font-size:1rem;font-weight:600;
         cursor:pointer;transition:background .2s}
  button:hover{background:#be123c}
  .error{color:#f87171;font-size:.85rem;margin-bottom:1rem}
</style>
</head>
<body>
<div class="card">
  <h1>Authorize Access</h1>
  <p class="sub">
    <span class="client-name">{{CLIENT_NAME}}</span> wants to access
    XHS Search MCP tools.
  </p>
  {{ERROR_BLOCK}}
  <form method="post">
    <input type="hidden" name="client_id" value="{{CLIENT_ID}}"/>
    <input type="hidden" name="redirect_uri" value="{{REDIRECT_URI}}"/>
    <input type="hidden" name="state" value="{{STATE}}"/>
    <input type="hidden" name="scope" value="{{SCOPE}}"/>
    <input type="hidden" name="code_challenge" value="{{CODE_CHALLENGE}}"/>
    <input type="hidden" name="code_challenge_method" value="{{CODE_CHALLENGE_METHOD}}"/>
    <input type="hidden" name="response_type" value="code"/>
    <label for="access_key">Access Key</label>
    <input type="password" id="access_key" name="access_key"
           placeholder="Enter your MCP access key" required autofocus/>
    <div class="scopes">Requested scopes: <span>{{SCOPE}}</span></div>
    <button type="submit">Authorize</button>
  </form>
</div>
</body>
</html>
"""


def build_oauth_routes(
    *,
    issuer_url: str,
    resource_url: str,
    mcp_token: str,
    storage: OAuthStorage,
    keys: RSAKeyManager,
) -> list[Route]:
    """Create all OAuth Starlette routes."""

    # ── Metadata Discovery ───────────────────────────────────

    async def well_known_as(request: Request) -> JSONResponse:
        return JSONResponse({
            "issuer": issuer_url,
            "authorization_endpoint": f"{issuer_url}/oauth/authorize",
            "token_endpoint": f"{issuer_url}/oauth/token",
            "jwks_uri": f"{issuer_url}/oauth/jwks",
            "registration_endpoint": f"{issuer_url}/oauth/register",
            "scopes_supported": ["mcp:read", "mcp:write"],
            "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "token_endpoint_auth_methods_supported": [
                "none",
                "client_secret_post",
            ],
            "code_challenge_methods_supported": ["S256"],
            "service_documentation": f"{resource_url}/docs",
        })

    # ── Dynamic Client Registration (RFC 7591) ───────────────

    async def register(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid_request"}, status_code=400)

        redirect_uris = body.get("redirect_uris", [])
        if not redirect_uris or not isinstance(redirect_uris, list):
            return JSONResponse(
                {"error": "invalid_request",
                 "error_description": "redirect_uris is required"},
                status_code=400,
            )

        auth_method = body.get("token_endpoint_auth_method", "none")
        cid = generate_client_id()
        csecret = generate_client_secret() if auth_method != "none" else None

        client = OAuthClient(
            client_id=cid,
            client_secret=csecret,
            redirect_uris=redirect_uris,
            grant_types=body.get("grant_types", ["authorization_code"]),
            response_types=body.get("response_types", ["code"]),
            client_name=body.get("client_name"),
            scope=body.get("scope", "mcp:read mcp:write"),
            token_endpoint_auth_method=auth_method,
        )
        storage.save_client(client)
        logger.info("DCR: registered client %s (%s)", cid, client.client_name)

        resp: dict = {
            "client_id": cid,
            "redirect_uris": redirect_uris,
            "grant_types": client.grant_types,
            "response_types": client.response_types,
            "token_endpoint_auth_method": auth_method,
            "scope": client.scope,
        }
        if csecret:
            resp["client_secret"] = csecret
        if client.client_name:
            resp["client_name"] = client.client_name

        return JSONResponse(resp, status_code=201)

    # ── Authorization Endpoint ───────────────────────────────

    async def authorize_get(request: Request) -> HTMLResponse:
        """Show the login form."""
        params = request.query_params
        client_id = params.get("client_id", "")
        client = storage.get_client(client_id) if client_id else None

        if not client:
            return HTMLResponse("<h1>400 — Unknown client_id</h1>", status_code=400)

        redirect_uri = params.get("redirect_uri", "")
        if redirect_uri not in client.redirect_uris:
            return HTMLResponse("<h1>400 — Invalid redirect_uri</h1>", status_code=400)

        code_challenge = params.get("code_challenge", "")
        code_challenge_method = params.get("code_challenge_method", "")
        if code_challenge_method != "S256":
            return HTMLResponse(
                "<h1>400 — code_challenge_method must be S256</h1>", status_code=400
            )

        html = (
            _LOGIN_HTML
            .replace("{{CLIENT_NAME}}", client.client_name or client.client_id)
            .replace("{{CLIENT_ID}}", client_id)
            .replace("{{REDIRECT_URI}}", redirect_uri)
            .replace("{{STATE}}", params.get("state", ""))
            .replace("{{SCOPE}}", params.get("scope", "mcp:read mcp:write"))
            .replace("{{CODE_CHALLENGE}}", code_challenge)
            .replace("{{CODE_CHALLENGE_METHOD}}", code_challenge_method)
            .replace("{{ERROR_BLOCK}}", "")
        )
        return HTMLResponse(html)

    async def authorize_post(request: Request) -> HTMLResponse | RedirectResponse:
        """Process the login form submission."""
        form = await request.form()
        access_key = form.get("access_key", "")
        client_id = str(form.get("client_id", ""))
        redirect_uri = str(form.get("redirect_uri", ""))
        state = str(form.get("state", ""))
        scope = str(form.get("scope", "mcp:read mcp:write"))
        code_challenge = str(form.get("code_challenge", ""))
        code_challenge_method = str(form.get("code_challenge_method", "S256"))

        client = storage.get_client(client_id) if client_id else None
        if not client:
            return HTMLResponse("<h1>400 — Unknown client_id</h1>", status_code=400)

        if access_key != mcp_token:
            html = (
                _LOGIN_HTML
                .replace("{{CLIENT_NAME}}", client.client_name or client.client_id)
                .replace("{{CLIENT_ID}}", client_id)
                .replace("{{REDIRECT_URI}}", redirect_uri)
                .replace("{{STATE}}", state)
                .replace("{{SCOPE}}", scope)
                .replace("{{CODE_CHALLENGE}}", code_challenge)
                .replace("{{CODE_CHALLENGE_METHOD}}", code_challenge_method)
                .replace("{{ERROR_BLOCK}}",
                         '<p class="error">Invalid access key. Please try again.</p>')
            )
            return HTMLResponse(html, status_code=401)

        code = generate_auth_code()
        ac = AuthorizationCode(
            code=code,
            client_id=client_id,
            redirect_uri=redirect_uri,
            scope=scope,
            code_challenge=code_challenge,
            code_challenge_method=code_challenge_method,
            expires_at=time.time() + AUTH_CODE_TTL,
        )
        storage.save_auth_code(ac)
        logger.info("Issued auth code for client %s", client_id)

        params = {"code": code}
        if state:
            params["state"] = state
        sep = "&" if "?" in redirect_uri else "?"
        return RedirectResponse(
            f"{redirect_uri}{sep}{urlencode(params)}", status_code=302
        )

    # ── Token Endpoint ───────────────────────────────────────

    def _issue_token_pair(client_id: str, scope: str) -> dict:
        """Create a new access + refresh token pair and return the response body."""
        access_token = keys.sign_jwt(
            sub=client_id,
            aud=resource_url,
            iss=issuer_url,
            scope=scope,
            client_id=client_id,
            ttl_seconds=ACCESS_TOKEN_TTL,
        )

        rt_value = generate_refresh_token()
        rt = RefreshToken(
            token=rt_value,
            client_id=client_id,
            scope=scope,
            expires_at=time.time() + REFRESH_TOKEN_TTL,
        )
        storage.save_refresh_token(rt)

        logger.info("Issued access + refresh token for client %s", client_id)
        return {
            "access_token": access_token,
            "token_type": "bearer",
            "expires_in": ACCESS_TOKEN_TTL,
            "refresh_token": rt_value,
            "scope": scope,
        }

    async def token(request: Request) -> JSONResponse:
        try:
            form = await request.form()
        except Exception:
            try:
                form = await request.json()
            except Exception:
                return JSONResponse({"error": "invalid_request"}, status_code=400)

        grant_type = form.get("grant_type", "")

        # ── authorization_code grant ──────────────────────
        if grant_type == "authorization_code":
            code_str = str(form.get("code", ""))
            code_verifier = str(form.get("code_verifier", ""))
            client_id = str(form.get("client_id", ""))

            if not code_str or not code_verifier or not client_id:
                return JSONResponse(
                    {"error": "invalid_request",
                     "error_description": "code, code_verifier, and client_id are required"},
                    status_code=400,
                )

            ac = storage.consume_auth_code(code_str)
            if ac is None:
                return JSONResponse(
                    {"error": "invalid_grant",
                     "error_description": "Code is invalid, expired, or already used"},
                    status_code=400,
                )

            if ac.client_id != client_id:
                return JSONResponse({"error": "invalid_grant"}, status_code=400)

            if not _verify_pkce(code_verifier, ac.code_challenge):
                return JSONResponse(
                    {"error": "invalid_grant",
                     "error_description": "PKCE verification failed"},
                    status_code=400,
                )

            return JSONResponse(_issue_token_pair(client_id, ac.scope))

        # ── refresh_token grant ───────────────────────────
        if grant_type == "refresh_token":
            rt_value = str(form.get("refresh_token", ""))
            client_id = str(form.get("client_id", ""))

            if not rt_value or not client_id:
                return JSONResponse(
                    {"error": "invalid_request",
                     "error_description": "refresh_token and client_id are required"},
                    status_code=400,
                )

            old_rt = storage.consume_refresh_token(rt_value)
            if old_rt is None:
                return JSONResponse(
                    {"error": "invalid_grant",
                     "error_description": "Refresh token is invalid, expired, or already used"},
                    status_code=400,
                )

            if old_rt.client_id != client_id:
                return JSONResponse({"error": "invalid_grant"}, status_code=400)

            return JSONResponse(_issue_token_pair(client_id, old_rt.scope))

        return JSONResponse({"error": "unsupported_grant_type"}, status_code=400)

    # ── JWKS ─────────────────────────────────────────────────

    async def jwks(request: Request) -> JSONResponse:
        return JSONResponse(keys.jwks())

    # ── Build route list ─────────────────────────────────────

    return [
        Route(
            "/.well-known/oauth-authorization-server",
            well_known_as,
            methods=["GET"],
        ),
        Route("/oauth/register", register, methods=["POST"]),
        Route("/oauth/authorize", authorize_get, methods=["GET"]),
        Route("/oauth/authorize", authorize_post, methods=["POST"]),
        Route("/oauth/token", token, methods=["POST"]),
        Route("/oauth/jwks", jwks, methods=["GET"]),
    ]
