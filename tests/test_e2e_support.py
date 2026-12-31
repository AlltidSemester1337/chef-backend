"""The browser tests' account and web app helpers, checked without a browser.

Skipped unless both emulators are running (see "Browser tests" in README.md).
"""

import os
from collections.abc import Iterator

import httpx
import pytest
from e2e_support import (
    EMULATOR_VARIABLES,
    clear_emulators,
    create_verified_user,
    emulator_host,
    id_token_for,
    recipe_document,
    seed_recipe,
    web_app,
)

from chef_backend.web.sessions import COOKIE_NAME

needs_emulators = pytest.mark.skipif(
    any(name not in os.environ for name in EMULATOR_VARIABLES),
    reason="needs the Firestore and Auth emulators",
)


@pytest.fixture
def emulators() -> Iterator[None]:
    clear_emulators()
    yield
    clear_emulators()


@pytest.mark.parametrize("host", ["", "identitytoolkit.googleapis.com", "10.0.0.1:9099"])
def test_only_local_emulators_are_accepted(monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    monkeypatch.setenv("FIREBASE_AUTH_EMULATOR_HOST", host)

    with pytest.raises(RuntimeError, match="local emulator"):
        emulator_host("FIREBASE_AUTH_EMULATOR_HOST")


@needs_emulators
def test_the_user_is_verified_and_can_sign_in_to_the_web_app(emulators: None) -> None:
    user = create_verified_user()
    seed_recipe("e2e-own", recipe_document("Own stew", uid=user.uid))

    # What the sign-in page does, without its script: the ID token is posted to /session.
    with web_app(()) as url:
        response = httpx.post(
            f"{url}/session",
            json={"idToken": id_token_for(user)},
            headers={"Sec-Fetch-Site": "same-origin"},
            timeout=10,
        )
        assert response.status_code == 204, response.text
        # Sent by hand: httpx would not send a Secure cookie over http.
        cookie = f"{COOKIE_NAME}={response.cookies[COOKIE_NAME]}"
        recipe = httpx.get(f"{url}/r/e2e-own", headers={"Cookie": cookie}, timeout=10)

    assert recipe.status_code == 200
    assert "Own stew" in recipe.text
