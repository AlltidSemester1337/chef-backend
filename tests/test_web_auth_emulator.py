"""The account flows against the Firebase Auth emulator.

Skipped unless FIREBASE_AUTH_EMULATOR_HOST is set, e.g.:

    FIREBASE_AUTH_EMULATOR_HOST=127.0.0.1:9099 uv run pytest tests/test_web_auth_emulator.py

The calls to the emulator are the ones the Firebase JS SDK makes from the pages.
"""

import os
import uuid
from collections.abc import Iterator
from typing import Any

import firebase_admin  # pyright: ignore[reportMissingTypeStubs]
import httpx
import pytest
from fastapi.testclient import TestClient
from test_web_sign_in import BASE_URL, BUCKET, SAME_ORIGIN, recipes

from chef_backend.web.config import WebSettings
from chef_backend.web.main import create_app
from chef_backend.web.sessions import FirebaseSessions

pytestmark = pytest.mark.skipif(
    "FIREBASE_AUTH_EMULATOR_HOST" not in os.environ, reason="needs the Auth emulator"
)

PROJECT = "demo-chef-backend"
PASSWORD = "synthetic-password-1"


def emulator() -> str:
    return f"http://{os.environ['FIREBASE_AUTH_EMULATOR_HOST']}"


def call(method: str, **body: Any) -> dict[str, Any]:
    response = httpx.post(
        f"{emulator()}/identitytoolkit.googleapis.com/v1/accounts:{method}?key=test-key",
        json=body,
    )
    response.raise_for_status()
    return response.json()


def sign_in(email: str, password: str = PASSWORD) -> str:
    return call("signInWithPassword", email=email, password=password, returnSecureToken=True)[
        "idToken"
    ]


def emailed_link(email: str, request_type: str) -> dict[str, Any]:
    response = httpx.get(f"{emulator()}/emulator/v1/projects/{PROJECT}/oobCodes")
    response.raise_for_status()
    return [
        code
        for code in response.json()["oobCodes"]
        if code["email"] == email and code["requestType"] == request_type
    ][-1]


@pytest.fixture(scope="module")
def sessions() -> Iterator[FirebaseSessions]:
    backend = FirebaseSessions(PROJECT)
    yield backend
    firebase_admin.delete_app(firebase_admin.get_app("chef-web"))  # pyright: ignore[reportUnknownMemberType]


@pytest.fixture
def client(sessions: FirebaseSessions) -> TestClient:
    settings = WebSettings(
        public_recipe_ids="open",
        storage_bucket=BUCKET,
        gcp_project_id=PROJECT,
        firebase_web_api_key="test-key",
        firebase_web_app_id="1:123:web:abc",
        web_account_creation=True,
    )
    repository = recipes()
    return TestClient(create_app(settings, lambda: repository, lambda: sessions), base_url=BASE_URL)


@pytest.fixture
def account() -> str:
    """A new, unverified account."""
    email = f"synthetic-{uuid.uuid4().hex}@example.com"
    call("signUp", email=email, password=PASSWORD, returnSecureToken=True)
    return email


def new_session(client: TestClient, token: str) -> Any:
    return client.post("/session", json={"idToken": token}, headers=SAME_ORIGIN)


def test_a_session_needs_a_verified_address(client: TestClient, account: str) -> None:
    before = sign_in(account)
    refused = new_session(client, before)
    assert refused.status_code == 403
    assert refused.json() == {"detail": "email_not_verified"}

    call("sendOobCode", requestType="VERIFY_EMAIL", idToken=before)
    httpx.get(emailed_link(account, "VERIFY_EMAIL")["oobLink"]).raise_for_status()

    # The token from before still says unverified; signing in again gives one that does not.
    assert new_session(client, before).status_code == 403
    assert new_session(client, sign_in(account)).status_code == 204
    assert "signed in" in client.get("/").text
    assert client.get("/r/shared").status_code == 200


def test_a_reset_password_replaces_the_old_one(client: TestClient, account: str) -> None:
    call("sendOobCode", requestType="PASSWORD_RESET", email=account)
    code = emailed_link(account, "PASSWORD_RESET")["oobCode"]
    call("resetPassword", oobCode=code, newPassword="synthetic-password-2")

    with pytest.raises(httpx.HTTPStatusError):
        sign_in(account)
    # Choosing a new password through the emailed link also verifies the address (here at least).
    assert new_session(client, sign_in(account, "synthetic-password-2")).status_code == 204
