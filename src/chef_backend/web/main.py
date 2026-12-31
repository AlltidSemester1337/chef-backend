"""The recipe pages. The listed recipes are public: no sign-in, no cookies, no JavaScript.

With sign-in configured (see sessions.py) every other recipe can be read by the users who
may see it in the app, and there are pages to sign in, reset a password and (with a setting
of its own) create an account. Only the pages with those forms run a script.

Run with `uvicorn chef_backend.web.main:app`. Everything happens inside the request
(no background tasks or open connections), so the service can scale to zero.
"""

import hashlib
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from google.cloud import firestore
from jinja2 import Environment, PackageLoader, StrictUndefined
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from chef_backend.recipes.repository import FirestoreRecipeRepository, RecipeRepository
from chef_backend.recipes.service import RecipeService, is_recipe_id
from chef_backend.web.catalog import CACHE_SECONDS, PublicCatalog, parse_recipe_ids
from chef_backend.web.config import WebSettings, get_web_settings
from chef_backend.web.emulator import auth_emulator_origin
from chef_backend.web.pages import RecipePage, image_url_prefixes, recipe_page
from chef_backend.web.sessions import (
    COOKIE_NAME,
    MAX_TOKEN_CHARS,
    SESSION_LIFETIME,
    FirebaseSessions,
    InvalidCredentialError,
    SessionBackend,
    SignInRefusedError,
    session_uid,
    start_session,
)

logger = logging.getLogger(__name__)

FIRESTORE_TIMEOUT_SECONDS = 3.0
BETA_URL = "https://github.com/AlltidSemester1337/chef/blob/main/docs/beta.md"
PRIVACY_URL = "https://github.com/AlltidSemester1337/chef/blob/main/docs/privacy-policy.md"
DELETE_ACCOUNT_URL = "https://github.com/AlltidSemester1337/chef/blob/main/docs/delete-account.md"
PAGE_CACHE = f"public, max-age={int(CACHE_SECONDS)}"
STATIC_CACHE = "public, max-age=3600"
# Anything that depends on who is signed in.
PRIVATE_CACHE = "private, no-store"
# A font's address carries a digest of its content, so browsers can keep it for good: a
# changed file gets a new address.
IMMUTABLE_CACHE = "public, max-age=31536000, immutable"
FONT_DIR = Path(__file__).parent / "fonts"
FONT_LICENSE = (FONT_DIR / "OFL.txt").read_text(encoding="utf-8")


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()[:12]


def _load_assets() -> tuple[str, dict[str, bytes]]:
    """The stylesheet with the fonts' addresses in it, and the fonts by file name."""
    stylesheet = (Path(__file__).parent / "style.css").read_text(encoding="utf-8")
    fonts: dict[str, bytes] = {}
    for path in sorted(FONT_DIR.glob("*.woff2")):
        content = path.read_bytes()
        name = f"{path.stem}.{_digest(content)}.woff2"
        fonts[name] = content
        stylesheet = stylesheet.replace(f"/fonts/{path.name}", f"/fonts/{name}")
    return stylesheet, fonts


STYLESHEET, FONTS = _load_assets()
# So that new pages are not styled by the stylesheet a browser kept from before a release.
STYLESHEET_URL = f"/style.css?v={_digest(STYLESHEET.encode())}"
SCRIPTS = {
    name: (Path(__file__).parent / name).read_text(encoding="utf-8")
    for name in ("firebase.js", "signin.js", "reset.js", "signup.js")
}


@lru_cache
def get_repository() -> RecipeRepository:
    project_id = get_web_settings().gcp_project_id
    if not project_id:
        raise RuntimeError("CHEF_GCP_PROJECT_ID must be set")
    # Credentials via ADC; the service account only needs to read Firestore.
    return FirestoreRecipeRepository(
        firestore.Client(project=project_id), get_timeout_seconds=FIRESTORE_TIMEOUT_SECONDS
    )


@lru_cache
def get_sessions() -> SessionBackend:
    project_id = get_web_settings().gcp_project_id
    if not project_id:
        raise RuntimeError("CHEF_GCP_PROJECT_ID must be set")
    return FirebaseSessions(project_id)


class SessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id_token: str = Field(alias="idToken", min_length=1, max_length=MAX_TOKEN_CHARS)


def same_origin(request: Request) -> None:
    """Refuse requests that another site made the browser send (CSRF).

    Browsers set these headers themselves; a request with neither is refused too.
    """
    fetch_site = request.headers.get("sec-fetch-site")
    if fetch_site is not None:
        allowed = fetch_site == "same-origin"
    else:
        origin = urlsplit(request.headers.get("origin", ""))
        allowed = bool(origin.netloc) and origin.netloc == request.headers.get("host")
    if not allowed:
        raise HTTPException(403, "cross_site_request")


def _sign_in_config(settings: WebSettings) -> dict[str, str] | None:
    """What the sign-in page hands to the Firebase SDK, or None if sign-in is off."""
    api_key = settings.firebase_web_api_key
    app_id = settings.firebase_web_app_id
    project_id = settings.gcp_project_id
    if not (api_key and app_id and project_id):
        if api_key or app_id:
            logger.warning("Sign-in is off: the Firebase web settings are incomplete")
        return None
    return {
        "api_key": api_key,
        "app_id": app_id,
        "project_id": project_id,
        "auth_domain": f"{project_id}.firebaseapp.com",
    }


def _security_headers(bucket: str | None) -> dict[str, str]:
    images = " ".join(image_url_prefixes(bucket)) or "'none'"
    return {
        "Content-Security-Policy": (
            f"default-src 'none'; style-src 'self'; font-src 'self'; img-src {images}; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        ),
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "X-Robots-Tag": "noindex",
    }


def _signed_in_headers(headers: dict[str, str]) -> dict[str, str]:
    """For pages with the sign-out button: its form may post to us, and only to us."""
    csp = headers["Content-Security-Policy"].replace("form-action 'none'", "form-action 'self'")
    # same-origin, not no-referrer: with the latter a form post carries "Origin: null".
    return {"Content-Security-Policy": csp, "Referrer-Policy": "same-origin"}


def _form_headers(emulator: str | None) -> dict[str, str]:
    """Only the pages with a form for Firebase Auth run a script and talk to it."""
    connect = "'self' https://identitytoolkit.googleapis.com https://securetoken.googleapis.com" + (
        f" {emulator}" if emulator else ""
    )
    return {
        "Content-Security-Policy": (
            "default-src 'none'; script-src 'self' https://www.gstatic.com; style-src 'self'; "
            f"font-src 'self'; connect-src {connect}; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        ),
        # The browser API key is restricted by referrer, and Firebase Auth rejects requests
        # that carry none. Only the origin is sent.
        "Referrer-Policy": "strict-origin",
    }


def create_app(
    settings: WebSettings | None = None,
    repository: Callable[[], RecipeRepository] = get_repository,
    sessions: Callable[[], SessionBackend] = get_sessions,
) -> FastAPI:
    settings = settings or get_web_settings()
    catalog = PublicCatalog(parse_recipe_ids(settings.public_recipe_ids), repository)
    headers = _security_headers(settings.storage_bucket)
    signed_in_headers = _signed_in_headers(headers)
    sign_in = _sign_in_config(settings)
    # Also checked with sign-in off: the Admin SDK reads the variable on its own.
    emulator = auth_emulator_origin(settings.environment)
    form_headers = _form_headers(emulator)
    account_creation = settings.web_account_creation and sign_in is not None
    if settings.web_account_creation and not sign_in:
        logger.warning("Account creation is off: it needs sign-in")
    templates = Environment(
        loader=PackageLoader("chef_backend.web", "templates"),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        # Fail the deployment, not the first visitor, if the project is missing.
        if settings.environment == "prod":
            repository()
        yield

    app = FastAPI(
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        redirect_slashes=False,
    )

    def page(
        template: str,
        status_code: int = 200,
        cache: str = PAGE_CACHE,
        signed_in: bool = False,
        **context: object,
    ) -> HTMLResponse:
        html = templates.get_template(template).render(
            beta_url=BETA_URL,
            privacy_url=PRIVACY_URL,
            delete_account_url=DELETE_ACCOUNT_URL,
            account_creation=account_creation,
            signed_in=signed_in,
            stylesheet_url=STYLESHEET_URL,
            **context,
        )
        extra = signed_in_headers if signed_in else {}
        return HTMLResponse(html, status_code, headers={"Cache-Control": cache, **extra})

    def not_found() -> HTMLResponse:
        return page("not_found.html", status_code=404, cache="public, max-age=60")

    def unavailable() -> HTMLResponse:
        response = page("unavailable.html", status_code=503, cache="no-store")
        response.headers["Retry-After"] = "30"
        return response

    def load(recipe_id: str) -> RecipePage | None:
        recipe = catalog.get(recipe_id)
        return None if recipe is None else recipe_page(recipe, settings.storage_bucket)

    @app.middleware("http")
    async def add_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        for name, value in headers.items():
            # A page may have set its own policy.
            response.headers.setdefault(name, value)
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, error: StarletteHTTPException) -> Response:
        if error.status_code == 404:
            return not_found()
        return PlainTextResponse(error.detail, error.status_code, headers=error.headers)

    def has_session(request: Request) -> bool:
        cookie = request.cookies.get(COOKIE_NAME)
        if not (sign_in and cookie):
            return False
        try:
            return session_uid(sessions(), cookie) is not None
        except Exception as error:
            # The start page works without knowing; the type only, as below.
            logger.error("Could not check a session: %s", type(error).__name__)
            return False

    @app.api_route("/", methods=["GET", "HEAD"])
    def start(request: Request) -> HTMLResponse:
        signed_in = has_session(request)
        recipes: list[RecipePage] = []
        failed = False
        for recipe_id in catalog.recipe_ids:
            try:
                recipe = load(recipe_id)
            except Exception:
                logger.exception("Could not read a public recipe")
                # Stop here: more reads would likely time out too.
                failed = True
                break
            if recipe is not None:
                recipes.append(recipe)
        image_url = next((r.image_url for r in recipes if r.image_url), None)
        cache = "no-store" if failed else PAGE_CACHE
        response = page(
            "start.html",
            cache=PRIVATE_CACHE if signed_in else cache,
            signed_in=signed_in,
            recipes=recipes,
            image_url=image_url,
        )
        if sign_in:
            # Or the browser would show its copy from before signing in.
            response.headers["Vary"] = "Cookie"
        return response

    def form_page(template: str, status_code: int = 200) -> HTMLResponse:
        response = page(
            template,
            status_code=status_code,
            cache=PRIVATE_CACHE,
            firebase=sign_in,
            emulator=emulator,
        )
        response.headers.update(form_headers)
        return response

    def sign_in_page() -> HTMLResponse:
        # The same page for every recipe, existing or not: nothing is read before sign-in.
        return form_page("sign_in.html", status_code=401)

    def add_form_page(path: str, template: str) -> None:
        def show() -> HTMLResponse:
            return form_page(template)

        app.add_api_route(path, show, methods=["GET", "HEAD"])

    if sign_in:
        add_form_page("/signin", "sign_in_alone.html")
        add_form_page("/reset", "reset.html")
    if account_creation:
        add_form_page("/signup", "sign_up.html")

    def private_recipe(recipe_id: str, cookie: str | None) -> HTMLResponse:
        """A recipe that is not public, for a signed-in user who may see it.

        Never goes through the catalog's cache, so every view is checked.
        """
        try:
            uid = session_uid(sessions(), cookie) if cookie else None
            if uid is None:
                return sign_in_page()
            found = RecipeService(repository()).get(uid, recipe_id)
            shown = None if found is None else recipe_page(found, settings.storage_bucket)
        except Exception as error:
            # The type only: a message could quote a token or a uid.
            logger.error("Could not show a recipe to a user: %s", type(error).__name__)
            response = unavailable()
            response.headers["Cache-Control"] = PRIVATE_CACHE
            return response
        if shown is None:
            return page("not_found.html", status_code=404, cache=PRIVATE_CACHE, signed_in=True)
        return page("recipe.html", cache=PRIVATE_CACHE, signed_in=True, recipe=shown)

    @app.api_route("/r/{recipe_id}", methods=["GET", "HEAD"])
    def recipe(recipe_id: str, request: Request) -> HTMLResponse:
        if sign_in and recipe_id not in catalog.recipe_ids and is_recipe_id(recipe_id):
            return private_recipe(recipe_id, request.cookies.get(COOKIE_NAME))
        try:
            found = load(recipe_id)
        except Exception:
            logger.exception("Could not read a public recipe")
            return unavailable()
        return not_found() if found is None else page("recipe.html", recipe=found)

    @app.api_route("/style.css", methods=["GET", "HEAD"])
    def stylesheet() -> Response:
        return Response(STYLESHEET, media_type="text/css", headers={"Cache-Control": STATIC_CACHE})

    @app.api_route("/fonts/{name}", methods=["GET", "HEAD"])
    def font(name: str) -> Response:
        if name == "OFL.txt":
            return PlainTextResponse(FONT_LICENSE, headers={"Cache-Control": STATIC_CACHE})
        content = FONTS.get(name)
        if content is None:
            raise HTTPException(404)
        return Response(
            content, media_type="font/woff2", headers={"Cache-Control": IMMUTABLE_CACHE}
        )

    # Crawling stays allowed: link preview bots must be able to read the tags, and
    # search engines must be able to see noindex.
    @app.api_route("/robots.txt", methods=["GET", "HEAD"])
    def robots() -> Response:
        return PlainTextResponse(
            "User-agent: *\nAllow: /\n", headers={"Cache-Control": STATIC_CACHE}
        )

    # Browsers ask for it on their own; there is no icon yet.
    @app.api_route("/favicon.ico", methods=["GET", "HEAD"])
    def favicon() -> Response:
        return Response(status_code=204, headers={"Cache-Control": STATIC_CACHE})

    if sign_in:
        _add_session_routes(app, sessions)
        _add_script(app, "firebase.js")
        _add_script(app, "signin.js")
        _add_script(app, "reset.js")
    if account_creation:
        _add_script(app, "signup.js")

    return app


def _refused(status_code: int, reason: str) -> Response:
    return JSONResponse({"detail": reason}, status_code, headers={"Cache-Control": PRIVATE_CACHE})


def _add_script(app: FastAPI, name: str) -> None:
    def script() -> Response:
        return Response(
            SCRIPTS[name],
            media_type="text/javascript",
            headers={"Cache-Control": "public, max-age=300"},
        )

    app.add_api_route(f"/{name}", script, methods=["GET", "HEAD"])


def _add_session_routes(app: FastAPI, sessions: Callable[[], SessionBackend]) -> None:
    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, __: RequestValidationError) -> Response:
        # FastAPI's default answer repeats the input, here an ID token.
        return _refused(400, "invalid_request")

    @app.post("/session", dependencies=[Depends(same_origin)])
    def create_session(body: SessionRequest) -> Response:
        try:
            cookie = start_session(sessions(), body.id_token)
        except InvalidCredentialError:
            return _refused(401, "invalid_id_token")
        except SignInRefusedError as error:
            return _refused(403, error.reason)
        except Exception as error:
            logger.error("Could not create a session: %s", type(error).__name__)
            return _refused(503, "unavailable")
        response = Response(status_code=204, headers={"Cache-Control": PRIVATE_CACHE})
        response.set_cookie(
            COOKIE_NAME,
            cookie,
            max_age=int(SESSION_LIFETIME.total_seconds()),
            secure=True,
            httponly=True,
            samesite="lax",
        )
        return response

    @app.post("/signout", dependencies=[Depends(same_origin)])
    def sign_out() -> Response:
        response = RedirectResponse("/", 303, headers={"Cache-Control": PRIVATE_CACHE})
        response.delete_cookie(COOKIE_NAME, secure=True, httponly=True, samesite="lax")
        return response


app = create_app()
