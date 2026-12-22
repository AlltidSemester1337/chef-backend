"""Builds the MCP server and its ASGI app, mounted into the FastAPI app."""

from collections.abc import Callable
from datetime import date
from urllib.parse import urlsplit

from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    IdentityAssertionParams,
    RefreshToken,
    TokenVerifier,
)
from mcp.server.auth.routes import create_auth_routes, create_protected_resource_routes
from mcp.server.auth.settings import AuthSettings, ClientRegistrationOptions, RevocationOptions
from mcp.server.transport_security import TransportSecuritySettings
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from mcp.shared.inbound import MCP_PROTOCOL_VERSION_HEADER
from pydantic import AnyHttpUrl
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import Response
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from chef_backend.mcp_server.auth import RECIPES_READ_SCOPE, SCOPES
from chef_backend.mcp_server.base import ChefMCP
from chef_backend.mcp_server.completions import register_completions
from chef_backend.mcp_server.oauth import ChefOAuthProvider
from chef_backend.mcp_server.prompts import register_prompts
from chef_backend.mcp_server.resources import register_resources
from chef_backend.mcp_server.tools import register_tools
from chef_backend.mcp_server.write_tools import register_write_tools
from chef_backend.recipes.saving import RecipeSaver
from chef_backend.recipes.service import RecipeService
from chef_backend.recipes.similarity import RecipeFinder

MCP_PATH = "/mcp"


class _LazyTokenVerifier:
    """Resolves the verifier per request, so tests can swap it after the app is built."""

    def __init__(self, get_verifier: Callable[[], TokenVerifier]) -> None:
        self._get_verifier = get_verifier

    async def verify_token(self, token: str) -> AccessToken | None:
        return await self._get_verifier().verify_token(token)


class _LazyOAuthProvider:
    """Resolves the provider per call, so tests can swap it after the app is built."""

    def __init__(self, get_provider: Callable[[], ChefOAuthProvider]) -> None:
        self._get = get_provider

    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        return await self._get().get_client(client_id)

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        await self._get().register_client(client_info)

    async def authorize(
        self, client: OAuthClientInformationFull, params: AuthorizationParams
    ) -> str:
        return await self._get().authorize(client, params)

    async def load_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> AuthorizationCode | None:
        return await self._get().load_authorization_code(client, authorization_code)

    async def exchange_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode
    ) -> OAuthToken:
        return await self._get().exchange_authorization_code(client, authorization_code)

    async def load_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: str
    ) -> RefreshToken | None:
        return await self._get().load_refresh_token(client, refresh_token)

    async def exchange_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: RefreshToken, scopes: list[str]
    ) -> OAuthToken:
        return await self._get().exchange_refresh_token(client, refresh_token, scopes)

    async def exchange_identity_assertion(
        self, client: OAuthClientInformationFull, params: IdentityAssertionParams
    ) -> OAuthToken:
        return await self._get().exchange_identity_assertion(client, params)

    async def load_access_token(self, token: str) -> AccessToken | None:
        return await self._get().load_access_token(token)

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        await self._get().revoke_token(token)


class StatelessOnly:
    """Answers GET and DELETE on /mcp with 405, as the transport spec allows a server to.

    A stateless server can never send anything on the GET event stream, but the SDK
    would hold it open until Cloud Run's request timeout. An open request keeps the
    instance billed and stops it scaling to zero for as long as a client is connected.
    DELETE ends a session, and there are none. Everything else goes to the MCP app.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] == "http"
            and scope["path"] == MCP_PATH
            and scope["method"] in ("GET", "DELETE")
        ):
            response = Response(status_code=405, headers={"Allow": "POST"})
            await response(scope, receive, send)
            return
        await self._app(scope, receive, send)


def with_cors(app: ASGIApp, allowed_origins: list[str]) -> ASGIApp:
    """CORS for /mcp, so browser clients on `allowed_origins` can call it.

    No credentials: /mcp authenticates with a bearer token, never cookies. The 401's
    WWW-Authenticate is exposed because it tells the client where to sign in.
    """
    return CORSMiddleware(
        app,
        allow_origins=allowed_origins,
        allow_methods=["POST"],
        allow_headers=["Authorization", "Content-Type", MCP_PROTOCOL_VERSION_HEADER],
        expose_headers=["WWW-Authenticate"],
        max_age=600,
    )


def build_oauth_routes(
    base_url: str, oauth_provider: Callable[[], ChefOAuthProvider]
) -> list[Route]:
    """The authorization server endpoints: metadata, /authorize, /token, /register, /revoke.

    Registration is open, as the MCP spec expects, but limited to allowlisted
    redirect URIs (ChefOAuthProvider.register_client).
    """
    return create_auth_routes(
        provider=_LazyOAuthProvider(oauth_provider),
        issuer_url=AnyHttpUrl(base_url),
        client_registration_options=ClientRegistrationOptions(
            enabled=True,
            valid_scopes=list(SCOPES),
            default_scopes=list(SCOPES),
        ),
        revocation_options=RevocationOptions(enabled=True),
    )


def build_resource_metadata_routes(base_url: str) -> list[Route]:
    """Protected resource metadata (RFC 9728) listing every scope, not only the required one.

    MCPServer derives scopes_supported from the scopes every request needs (read), so
    clients would never ask for write at sign-in. This route is matched before the
    MCP app's own.
    """
    return create_protected_resource_routes(
        resource_url=AnyHttpUrl(base_url.rstrip("/") + MCP_PATH),
        authorization_servers=[AnyHttpUrl(base_url)],
        scopes_supported=list(SCOPES),
    )


def build_mcp(
    base_url: str,
    token_verifier: Callable[[], TokenVerifier],
    recipe_service: Callable[[], RecipeService],
    recipe_saver: Callable[[], RecipeSaver],
    today: Callable[[], date],
    recipe_finder: Callable[[], RecipeFinder],
) -> ChefMCP:
    mcp = ChefMCP(
        "Chef",
        instructions=(
            "Chef holds the user's recipes and recipes shared by the community. "
            "Recipes are stored in English: translate search words to English, but answer "
            "the user in their own language. Typical flow: search_recipes to find "
            "candidates, then get_recipe for the one or few recipes you need in full. "
            "Once found, if requested by user, "
            "create and save a user owned copy of community recipe or "
            "variants of the same user owned recipe."
        ),
        token_verifier=_LazyTokenVerifier(token_verifier),
        auth=AuthSettings(
            issuer_url=AnyHttpUrl(base_url),
            resource_server_url=AnyHttpUrl(base_url + MCP_PATH),
            required_scopes=[RECIPES_READ_SCOPE],
            validate_token_resource=True,
        ),
    )
    register_tools(mcp, recipe_service, recipe_finder)
    register_resources(mcp, recipe_service)
    register_prompts(mcp, recipe_service)
    register_completions(mcp, recipe_service)
    register_write_tools(mcp, recipe_saver, today)
    return mcp


def build_mcp_app(mcp: ChefMCP, base_url: str, allowed_origins: list[str]) -> ASGIApp:
    """The ASGI app serving /mcp: stateless JSON, Origin-checked, with CORS for browsers."""
    host = urlsplit(base_url).netloc
    own_origin = f"{urlsplit(base_url).scheme}://{host}"
    http_app = mcp.streamable_http_app(
        streamable_http_path=MCP_PATH,
        # Cloud Run scales to zero and may run two instances: no server-side sessions.
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(
            allowed_hosts=[host], allowed_origins=[own_origin, *allowed_origins]
        ),
    )
    return with_cors(StatelessOnly(http_app), allowed_origins)
