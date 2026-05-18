"""
XHS Search — MCP Wrapper Server
=================================
A Model Context Protocol (MCP) server that wraps the XHS Search REST API,
allowing AI agents (Claude, OpenAI, etc.) to call XHS functions as
MCP tools over Streamable HTTP and SSE transports.

Supports:
    - Streamable HTTP transport (POST /mcp) — for Claude.ai, OpenAI, modern clients
    - SSE transport (GET /sse) — for Claude Desktop via mcp-remote, Cursor, legacy clients
    - OAuth 2.1 (PKCE + DCR) — for Claude.ai web connector
    - Bearer token auth — for OpenAI, Cursor, direct API usage

Architecture:
    AI Agent ──HTTP──▶ MCP Server (port 9005) ──HTTP──▶ FastAPI (port 9003)
                                                            │
                                                            ▼
                                                     Go Binary (port 9004)
                                                            │
                                                            ▼
                                                    xiaohongshu.com

Environment variables (from .env):
    API_BASE_URL     - XHS Search REST API base URL (default: http://127.0.0.1:9003)
    API_TOKEN        - Token to authenticate with the REST API
    MCP_HOST         - MCP server bind host (default: 127.0.0.1)
    MCP_PORT         - MCP server bind port (default: 9005)
    MCP_TOKEN        - Token clients must provide (also the OAuth login credential)
    RESOURCE_URL     - This server's public URL (default: http://localhost:9005)
    ISSUER_URL       - OAuth issuer URL (default: same as RESOURCE_URL)
"""

import os
import json
import logging
import contextlib
from typing import Optional

import httpx
import uvicorn
from dotenv import load_dotenv
from pydantic import AnyHttpUrl
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount

from mcp.server.fastmcp import FastMCP
from mcp.server.auth.settings import AuthSettings

from oauth.jwt_utils import RSAKeyManager
from oauth.storage import OAuthStorage
from oauth.token_verifier import DualTokenVerifier
from oauth.authorization_server import build_oauth_routes

# ── Load configuration ───────────────────────────────────────────────────────

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:9003")
API_TOKEN = os.environ.get("API_TOKEN", "")
MCP_HOST = os.environ.get("MCP_HOST", "127.0.0.1")
MCP_PORT = int(os.environ.get("MCP_PORT", "9005"))
MCP_TOKEN = os.environ.get("MCP_TOKEN", "")
RESOURCE_URL = os.environ.get("RESOURCE_URL", f"http://localhost:{MCP_PORT}")
ISSUER_URL = os.environ.get("ISSUER_URL", RESOURCE_URL)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mcp-xhs")

# ── OAuth components ─────────────────────────────────────────────────────────

rsa_keys = RSAKeyManager()
oauth_storage = OAuthStorage()

token_verifier = DualTokenVerifier(
    keys=rsa_keys,
    mcp_token=MCP_TOKEN,
    audience=RESOURCE_URL,
    issuer=ISSUER_URL,
)

# ── SSE Token Auth Middleware ────────────────────────────────────────────────
# The Streamable HTTP transport uses the SDK's built-in token_verifier.
# The legacy SSE transport needs this middleware for backward compatibility
# (X-API-Key header, ?token= query param, and Bearer tokens).

class SSETokenAuthMiddleware(BaseHTTPMiddleware):
    """Auth middleware for the legacy SSE transport.

    Accepts token from (checked in order):
        1. Authorization: Bearer <token>
        2. X-API-Key: <token>
        3. ?token=<token> query parameter
    """

    async def dispatch(self, request: Request, call_next):
        if not MCP_TOKEN:
            return await call_next(request)

        token = None

        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()

        if not token:
            token = request.headers.get("x-api-key", "")

        if not token:
            token = request.query_params.get("token", "")

        if not token:
            return JSONResponse(
                status_code=401,
                content={"error": "Authentication required."},
            )

        result = await token_verifier.verify_token(token)
        if result is not None:
            return await call_next(request)

        return JSONResponse(
            status_code=403,
            content={"error": "Invalid token."},
        )


# ── MCP Server Instance ─────────────────────────────────────────────────────

mcp = FastMCP(
    "XHS Search API",
    instructions=(
        "MCP tools for searching and interacting with Xiaohongshu (小红书). "
        "Search posts, view details, browse user profiles, like/favorite/comment, "
        "and manage login cookies."
    ),
    host=MCP_HOST,
    port=MCP_PORT,
    # OAuth Resource Server configuration (RFC 9728)
    token_verifier=token_verifier,
    auth=AuthSettings(
        issuer_url=AnyHttpUrl(ISSUER_URL),
        resource_server_url=AnyHttpUrl(RESOURCE_URL),
        required_scopes=["mcp:read"],
    ),
    # Streamable HTTP settings
    stateless_http=True,
    streamable_http_path="/mcp",
)


# ── HTTP Client Helper ──────────────────────────────────────────────────────

def _headers() -> dict:
    """Build auth headers for the XHS REST API."""
    h = {"Content-Type": "application/json"}
    if API_TOKEN:
        h["Authorization"] = f"Bearer {API_TOKEN}"
        h["X-API-Key"] = API_TOKEN
    return h


async def _api_get(path: str, params: Optional[dict] = None) -> dict:
    async with httpx.AsyncClient(timeout=90) as client:
        resp = await client.get(
            f"{API_BASE_URL}{path}",
            headers=_headers(),
            params=params,
        )
        resp.raise_for_status()
        return resp.json()


async def _api_post(path: str, body: Optional[dict] = None) -> dict:
    async with httpx.AsyncClient(timeout=90) as client:
        resp = await client.post(
            f"{API_BASE_URL}{path}",
            headers=_headers(),
            json=body or {},
        )
        resp.raise_for_status()
        return resp.json()


async def _api_delete(path: str) -> dict:
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.delete(
            f"{API_BASE_URL}{path}",
            headers=_headers(),
        )
        resp.raise_for_status()
        return resp.json()


# ── MCP Tools — Search ──────────────────────────────────────────────────────

@mcp.tool()
async def xhs_search(
    keyword: str,
    sort: Optional[str] = None,
    note_type: Optional[str] = None,
) -> str:
    """
    Search Xiaohongshu (小红书) posts by keyword.

    Returns a list of matching posts with titles, authors, likes, and feed IDs.
    Use the feed_id and xsec_token from results to get full details.

    Args:
        keyword: Search keyword (Chinese or English)
        sort: Sort order — general (综合), most_popular (最热), latest (最新), most_liked (最多点赞)
        note_type: Content type — 0=all, 1=video only, 2=image posts only
    """
    body = {"keyword": keyword}
    if sort:
        body["sort"] = sort
    if note_type:
        body["note_type"] = note_type

    try:
        data = await _api_post("/search", body)
        return json.dumps(data, ensure_ascii=False, indent=2)
    except httpx.HTTPStatusError as e:
        return json.dumps({"error": f"API returned {e.response.status_code}", "detail": e.response.text})
    except Exception as e:
        return json.dumps({"error": str(e)})


# ── MCP Tools — Feed Detail ─────────────────────────────────────────────────

@mcp.tool()
async def xhs_feed_detail(
    feed_id: str,
    xsec_token: str = "",
    load_all_comments: bool = False,
) -> str:
    """
    Get full details of a specific XHS post/note.

    Includes title, content, images, author info, like/favorite counts,
    and optionally all comments.

    Args:
        feed_id: XHS post/feed ID (from search results)
        xsec_token: Security token from search results (recommended)
        load_all_comments: Whether to load all comments (slower but complete)
    """
    try:
        data = await _api_post("/feeds/detail", {
            "feed_id": feed_id,
            "xsec_token": xsec_token,
            "load_all_comments": load_all_comments,
        })
        return json.dumps(data, ensure_ascii=False, indent=2)
    except httpx.HTTPStatusError as e:
        return json.dumps({"error": f"API returned {e.response.status_code}", "detail": e.response.text})
    except Exception as e:
        return json.dumps({"error": str(e)})


# ── MCP Tools — Explore Feed ────────────────────────────────────────────────

@mcp.tool()
async def xhs_explore_feeds() -> str:
    """
    Get the XHS recommended/explore feed — the homepage content.
    Returns a list of trending and recommended posts.
    """
    try:
        data = await _api_get("/feeds")
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ── MCP Tools — User Profile ────────────────────────────────────────────────

@mcp.tool()
async def xhs_user_profile(
    user_id: str,
    xsec_token: str = "",
) -> str:
    """
    Get a Xiaohongshu user's profile including bio, follower/following counts,
    total likes, and their recent posts.

    Args:
        user_id: XHS user ID
        xsec_token: Security token (optional)
    """
    try:
        data = await _api_post("/user/profile", {
            "user_id": user_id,
            "xsec_token": xsec_token,
        })
        return json.dumps(data, ensure_ascii=False, indent=2)
    except httpx.HTTPStatusError as e:
        return json.dumps({"error": f"API returned {e.response.status_code}", "detail": e.response.text})
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
async def xhs_my_profile() -> str:
    """
    Get the currently logged-in XHS account's profile.
    Shows the account info for whichever cookies are configured.
    """
    try:
        data = await _api_get("/user/me")
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ── MCP Tools — Interactions ────────────────────────────────────────────────

@mcp.tool()
async def xhs_like(feed_id: str, xsec_token: str) -> str:
    """
    Like an XHS post.

    Args:
        feed_id: XHS post ID
        xsec_token: Security token from search results
    """
    try:
        data = await _api_post("/interact/like", {
            "feed_id": feed_id, "xsec_token": xsec_token,
        })
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
async def xhs_unlike(feed_id: str, xsec_token: str) -> str:
    """
    Remove like from an XHS post.

    Args:
        feed_id: XHS post ID
        xsec_token: Security token
    """
    try:
        data = await _api_post("/interact/unlike", {
            "feed_id": feed_id, "xsec_token": xsec_token,
        })
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
async def xhs_favorite(feed_id: str, xsec_token: str) -> str:
    """
    Favorite/bookmark an XHS post.

    Args:
        feed_id: XHS post ID
        xsec_token: Security token
    """
    try:
        data = await _api_post("/interact/favorite", {
            "feed_id": feed_id, "xsec_token": xsec_token,
        })
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
async def xhs_unfavorite(feed_id: str, xsec_token: str) -> str:
    """
    Remove favorite/bookmark from an XHS post.

    Args:
        feed_id: XHS post ID
        xsec_token: Security token
    """
    try:
        data = await _api_post("/interact/unfavorite", {
            "feed_id": feed_id, "xsec_token": xsec_token,
        })
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
async def xhs_comment(feed_id: str, xsec_token: str, content: str) -> str:
    """
    Post a comment on an XHS post.

    Args:
        feed_id: XHS post ID
        xsec_token: Security token
        content: Comment text
    """
    try:
        data = await _api_post("/interact/comment", {
            "feed_id": feed_id,
            "xsec_token": xsec_token,
            "content": content,
        })
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
async def xhs_reply_comment(
    feed_id: str,
    xsec_token: str,
    comment_id: str,
    user_id: str,
    content: str,
) -> str:
    """
    Reply to a specific comment on an XHS post.

    Args:
        feed_id: XHS post ID
        xsec_token: Security token
        comment_id: Target comment ID to reply to
        user_id: Comment author's user ID
        content: Reply text
    """
    try:
        data = await _api_post("/interact/comment/reply", {
            "feed_id": feed_id,
            "xsec_token": xsec_token,
            "comment_id": comment_id,
            "user_id": user_id,
            "content": content,
        })
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ── MCP Tools — Cookie Management ───────────────────────────────────────────

@mcp.tool()
async def xhs_set_cookies(cookies: str) -> str:
    """
    Set browser cookies for XHS authentication.

    Paste cookies from browser DevTools. Accepts:
      (1) raw cookie header string like 'a=1; b=2'
      (2) JSON array from browser export
      (3) rod/puppeteer format JSON array

    Args:
        cookies: Browser cookies string or JSON array from xiaohongshu.com
    """
    try:
        data = await _api_post("/cookies", {"cookies": cookies})
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
async def xhs_cookie_status() -> str:
    """Check if XHS cookies are configured and how many are stored."""
    try:
        data = await _api_get("/cookies/status")
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
async def xhs_check_login() -> str:
    """Check if the stored XHS cookies are still valid (tests against XHS servers)."""
    try:
        data = await _api_get("/cookies/login-check")
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
async def xhs_delete_cookies() -> str:
    """Delete stored XHS cookies to reset login state."""
    try:
        data = await _api_delete("/cookies")
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ── MCP Tools — Health Check ────────────────────────────────────────────────

@mcp.tool()
async def xhs_health() -> str:
    """
    Health check — verifies the XHS REST API and Go backend are running.
    Returns status, version, and backend connectivity info.
    """
    try:
        data = await _api_get("/health")
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ── MCP Resources (optional read-only data) ─────────────────────────────────

@mcp.resource("xhs://search-options")
async def search_options() -> str:
    """Available search sort orders and content type filters."""
    return json.dumps({
        "sort_options": [
            {"value": "general", "label": "综合 (General/Mixed)"},
            {"value": "most_popular", "label": "最热 (Most Popular)"},
            {"value": "latest", "label": "最新 (Latest)"},
            {"value": "most_liked", "label": "最多点赞 (Most Liked)"},
        ],
        "note_type_options": [
            {"value": "0", "label": "全部 (All types)"},
            {"value": "1", "label": "视频 (Video only)"},
            {"value": "2", "label": "图文 (Image posts only)"},
        ],
    }, ensure_ascii=False, indent=2)


# ── Combined ASGI App ───────────────────────────────────────────────────────

@contextlib.asynccontextmanager
async def lifespan(app):
    """Manage the MCP session manager lifecycle."""
    async with contextlib.AsyncExitStack() as stack:
        await stack.enter_async_context(mcp.session_manager.run())
        logger.info("MCP session manager started")
        yield
    logger.info("MCP session manager stopped")


def build_app() -> Starlette:
    """Build the combined Starlette app with all transports and OAuth routes."""

    # OAuth authorization server routes
    oauth_routes = build_oauth_routes(
        issuer_url=ISSUER_URL,
        resource_url=RESOURCE_URL,
        mcp_token=MCP_TOKEN,
        storage=oauth_storage,
        keys=rsa_keys,
    )

    # Streamable HTTP transport (at /mcp, handled by FastMCP)
    streamable_app = mcp.streamable_http_app()

    # Legacy SSE transport (at /sse and /messages/)
    sse_app = mcp.sse_app()
    sse_app.add_middleware(SSETokenAuthMiddleware)

    app = Starlette(
        routes=[
            # OAuth endpoints
            *oauth_routes,
            # Streamable HTTP (auth handled by FastMCP's token_verifier)
            Mount("/", app=streamable_app),
        ],
        lifespan=lifespan,
    )

    # Mount legacy SSE as a sub-application
    app.mount("/legacy", sse_app)

    return app


# ── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("Starting XHS MCP server on %s:%s", MCP_HOST, MCP_PORT)
    logger.info("Proxying to XHS REST API at %s", API_BASE_URL)
    logger.info("Resource URL: %s", RESOURCE_URL)
    logger.info("Issuer URL:   %s", ISSUER_URL)
    logger.info("MCP auth: %s", "ENABLED" if MCP_TOKEN else "DISABLED (dev mode)")
    logger.info("Transports: Streamable HTTP (/mcp) + SSE (/legacy/sse)")
    logger.info("OAuth: /.well-known/oauth-authorization-server")

    app = build_app()
    uvicorn.run(app, host=MCP_HOST, port=MCP_PORT)
