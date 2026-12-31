"""Fixtures of the browser tests. See "Browser tests" in README.md.

Each test gets its own web app process (so no cache survives a test), empty emulators with
the recipes below, and a browser context of an iPhone.

The web app is served over HTTPS, because WebKit drops Secure cookies over plain http. The
Auth emulator only speaks http, which WebKit does not let an HTTPS page call. So requests
that a page makes to the emulator are sent to a path on the web app's own origin, and
Playwright forwards them from there.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
from e2e_support import (
    LOOPBACK_HOSTS,
    EmulatorUser,
    clear_emulators,
    create_verified_user,
    emulator_host,
    recipe_document,
    seed_recipe,
    web_app,
)
from playwright.sync_api import BrowserContext, Playwright, Route
from tls import write_certificate

DEVICE = "iPhone 15"
# Where the sign-in page loads the Firebase SDK from. Every other remote host is blocked.
ALLOWED_REMOTE_HOSTS = frozenset({"www.gstatic.com"})

# The page's path for the Auth emulator; see the module docstring.
EMULATOR_PATH = "/__auth_emulator__"
REWRITE_EMULATOR_URLS = """
(([emulator, path]) => {
  const send = window.fetch.bind(window);
  window.fetch = (input, init) =>
    typeof input === "string" && input.startsWith(emulator)
      ? send(path + input.slice(emulator.length), init)
      : send(input, init);
})
"""

PUBLIC_RECIPES = {
    "e2e-public-soup": recipe_document("Tomato soup"),
    "e2e-public-salad": recipe_document("Lentil salad"),
}
# Shared with the community but not public: any signed-in user may read it.
SHARED_RECIPE_ID = "e2e-shared-stew"
SHARED_RECIPE = recipe_document("Community stew", isFavourite=True)


@pytest.fixture
def emulators() -> Iterator[None]:
    """Emptied, seeded emulators; emptied again afterwards."""
    clear_emulators()
    for recipe_id, document in (PUBLIC_RECIPES | {SHARED_RECIPE_ID: SHARED_RECIPE}).items():
        seed_recipe(recipe_id, document)
    yield
    clear_emulators()


@pytest.fixture(scope="session")
def tls_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("tls")
    write_certificate(directory)
    return directory


@pytest.fixture
def web_app_url(emulators: None, tls_dir: Path) -> Iterator[str]:
    with web_app(tuple(PUBLIC_RECIPES), tls_dir) as url:
        yield url


@pytest.fixture
def verified_user(emulators: None) -> EmulatorUser:
    """An account that may sign in to the web app."""
    return create_verified_user()


# Replaces pytest-playwright's fixture: every context is an iPhone on the test's web app.
@pytest.fixture
def browser_context_args(
    browser_context_args: dict[str, Any], playwright: Playwright, web_app_url: str
) -> dict[str, Any]:
    device = dict(playwright.devices[DEVICE])
    # The descriptor names WebKit; the browser is chosen by --browser.
    del device["default_browser_type"]
    return {
        **browser_context_args,
        **device,
        "base_url": web_app_url,
        # The certificate is made for this test run; nothing signs it.
        "ignore_https_errors": True,
    }


def _local_only(route: Route) -> None:
    host = urlsplit(route.request.url).hostname
    if host in LOOPBACK_HOSTS or host in ALLOWED_REMOTE_HOSTS:
        route.fallback()
    else:
        route.abort()


@pytest.fixture
def context(context: BrowserContext) -> BrowserContext:
    """pytest-playwright's context, cut off from the internet (and so from production)."""
    emulator = f"http://{emulator_host('FIREBASE_AUTH_EMULATOR_HOST')}"

    def forward(route: Route) -> None:
        path = route.request.url.split(EMULATOR_PATH, 1)[1]
        route.fulfill(response=route.fetch(url=emulator + path))

    context.add_init_script(f"{REWRITE_EMULATOR_URLS}({json.dumps([emulator, EMULATOR_PATH])})")
    context.route(f"**{EMULATOR_PATH}/**", forward)
    # Registered last, so it sees every request first and passes local ones on.
    context.route("**/*", _local_only)
    return context
