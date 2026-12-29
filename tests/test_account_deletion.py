import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from chef_backend.accounts.routes import get_account_deletion
from chef_backend.accounts.service import AccountDeletion, DeletionIncompleteError
from chef_backend.auth import Claims, get_token_verifier
from chef_backend.main import create_app

AUTH_HEADERS = {"Authorization": "Bearer eyJ-id-token", "X-Firebase-AppCheck": "app-check"}
STEPS = [
    "profile",
    "recipe_likes",
    "user_document",
    "mcp_grants",
    "usage",
    "recipes",
    "recipe_images",
    "sign_in_account",
]


class RecordingAccount:
    """Fake data store and sign-in accounts that record the calls, optionally failing one."""

    def __init__(self, failing: str | None = None) -> None:
        self.failing = failing
        self.calls: list[tuple[str, str]] = []

    def _run(self, step: str, uid: str) -> None:
        if step == self.failing:
            raise RuntimeError(f"cannot reach users/{uid}")
        self.calls.append((step, uid))

    def delete_profile(self, uid: str) -> None:
        self._run("profile", uid)

    def remove_recipe_likes(self, uid: str) -> None:
        self._run("recipe_likes", uid)

    def delete_user_document(self, uid: str) -> None:
        self._run("user_document", uid)

    def delete_mcp_grants(self, uid: str) -> None:
        self._run("mcp_grants", uid)

    def delete_usage(self, uid: str) -> None:
        self._run("usage", uid)

    def remove_recipes(self, uid: str) -> None:
        self._run("recipes", uid)

    def delete_queued_images(self, uid: str) -> None:
        self._run("recipe_images", uid)

    def delete(self, uid: str) -> None:
        self._run("sign_in_account", uid)


class ClaimsVerifier:
    def __init__(self, id_claims: Claims) -> None:
        self.id_claims = id_claims

    def verify_id_token(self, token: str) -> Claims:
        return self.id_claims

    def verify_app_check_token(self, token: str) -> Claims:
        return {"app_id": "1:123:android:abc"}


def client_for(account: RecordingAccount, claims: dict[str, Any]) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_token_verifier] = lambda: ClaimsVerifier(claims)
    app.dependency_overrides[get_account_deletion] = lambda: AccountDeletion(account, account)
    return TestClient(app)


def signed_in(seconds_ago: int, uid: str = "u1") -> dict[str, Any]:
    return {"uid": uid, "auth_time": int(time.time()) - seconds_ago}


def test_deletes_every_part_with_the_sign_in_account_last() -> None:
    account = RecordingAccount()

    response = client_for(account, signed_in(10)).delete("/v1/account", headers=AUTH_HEADERS)

    assert response.status_code == 204
    assert account.calls == [(step, "u1") for step in STEPS]


def test_the_uid_comes_only_from_the_token() -> None:
    account = RecordingAccount()

    client_for(account, signed_in(10)).request(
        "DELETE", "/v1/account?uid=victim", headers=AUTH_HEADERS, json={"uid": "victim"}
    )

    assert {uid for _, uid in account.calls} == {"u1"}


@pytest.mark.parametrize("claims", [signed_in(6 * 60), {"uid": "u1"}])
def test_an_old_or_unknown_sign_in_deletes_nothing(claims: dict[str, Any]) -> None:
    account = RecordingAccount()

    response = client_for(account, claims).delete("/v1/account", headers=AUTH_HEADERS)

    assert response.status_code == 403
    assert response.json()["detail"] == "recent_sign_in_required"
    assert account.calls == []


def test_requires_authentication() -> None:
    account = RecordingAccount()

    response = client_for(account, signed_in(10)).delete("/v1/account")

    assert response.status_code == 401
    assert account.calls == []


@pytest.mark.parametrize("failing", STEPS)
def test_a_failed_step_stops_the_deletion(failing: str) -> None:
    account = RecordingAccount(failing)

    with pytest.raises(DeletionIncompleteError) as raised:
        AccountDeletion(account, account).delete("u1")

    assert raised.value.step == failing
    assert [step for step, _ in account.calls] == STEPS[: STEPS.index(failing)]


def test_a_failure_answers_503_without_logging_the_uid(caplog: pytest.LogCaptureFixture) -> None:
    account = RecordingAccount("recipes")
    claims = signed_in(10, uid="secret-uid")

    response = client_for(account, claims).delete("/v1/account", headers=AUTH_HEADERS)

    assert response.status_code == 503
    assert response.json()["detail"] == "deletion_incomplete"
    assert "recipes" in caplog.text
    assert "secret-uid" not in caplog.text


def test_a_retry_after_a_failure_completes_the_deletion() -> None:
    account = RecordingAccount("usage")
    client = client_for(account, signed_in(10))
    client.delete("/v1/account", headers=AUTH_HEADERS)
    account.failing = None

    response = client.delete("/v1/account", headers=AUTH_HEADERS)

    assert response.status_code == 204
    assert account.calls[-1] == ("sign_in_account", "u1")
