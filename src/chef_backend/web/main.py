"""The public recipe pages: GET and HEAD only, no sign-in, no cookies, no JavaScript.

Run with `uvicorn chef_backend.web.main:app`. Everything happens inside the request
(no background tasks or open connections), so the service can scale to zero.
"""

import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, PlainTextResponse
from google.cloud import firestore
from jinja2 import Environment, PackageLoader, StrictUndefined
from starlette.exceptions import HTTPException as StarletteHTTPException

from chef_backend.recipes.repository import FirestoreRecipeRepository, RecipeRepository
from chef_backend.web.catalog import CACHE_SECONDS, PublicCatalog, parse_recipe_ids
from chef_backend.web.config import WebSettings, get_web_settings
from chef_backend.web.pages import RecipePage, image_url_prefixes, recipe_page

logger = logging.getLogger(__name__)

FIRESTORE_TIMEOUT_SECONDS = 3.0
BETA_URL = "https://github.com/AlltidSemester1337/chef/blob/main/docs/beta.md"
PRIVACY_URL = "https://github.com/AlltidSemester1337/chef/blob/main/docs/privacy-policy.md"
PAGE_CACHE = f"public, max-age={int(CACHE_SECONDS)}"
STATIC_CACHE = "public, max-age=3600"
STYLESHEET = (Path(__file__).parent / "style.css").read_text(encoding="utf-8")


@lru_cache
def get_repository() -> RecipeRepository:
    project_id = get_web_settings().gcp_project_id
    if not project_id:
        raise RuntimeError("CHEF_GCP_PROJECT_ID must be set")
    # Credentials via ADC; the service account only needs to read Firestore.
    return FirestoreRecipeRepository(
        firestore.Client(project=project_id), get_timeout_seconds=FIRESTORE_TIMEOUT_SECONDS
    )


def _security_headers(bucket: str | None) -> dict[str, str]:
    images = " ".join(image_url_prefixes(bucket)) or "'none'"
    return {
        "Content-Security-Policy": (
            f"default-src 'none'; style-src 'self'; img-src {images}; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        ),
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "X-Robots-Tag": "noindex",
    }


def create_app(
    settings: WebSettings | None = None,
    repository: Callable[[], RecipeRepository] = get_repository,
) -> FastAPI:
    settings = settings or get_web_settings()
    catalog = PublicCatalog(parse_recipe_ids(settings.public_recipe_ids), repository)
    headers = _security_headers(settings.storage_bucket)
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
        template: str, status_code: int = 200, cache: str = PAGE_CACHE, **context: object
    ) -> HTMLResponse:
        html = templates.get_template(template).render(
            beta_url=BETA_URL, privacy_url=PRIVACY_URL, **context
        )
        return HTMLResponse(html, status_code, headers={"Cache-Control": cache})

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
        response.headers.update(headers)
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, error: StarletteHTTPException) -> Response:
        if error.status_code == 404:
            return not_found()
        return PlainTextResponse(error.detail, error.status_code, headers=error.headers)

    @app.api_route("/", methods=["GET", "HEAD"])
    def start() -> HTMLResponse:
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
        return page(
            "start.html",
            cache="no-store" if failed else PAGE_CACHE,
            recipes=recipes,
            image_url=image_url,
        )

    @app.api_route("/r/{recipe_id}", methods=["GET", "HEAD"])
    def recipe(recipe_id: str) -> HTMLResponse:
        try:
            found = load(recipe_id)
        except Exception:
            logger.exception("Could not read a public recipe")
            return unavailable()
        return not_found() if found is None else page("recipe.html", recipe=found)

    @app.api_route("/style.css", methods=["GET", "HEAD"])
    def stylesheet() -> Response:
        return Response(STYLESHEET, media_type="text/css", headers={"Cache-Control": STATIC_CACHE})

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

    return app


app = create_app()
