import pytest
from firebase_admin import auth  # pyright: ignore[reportMissingTypeStubs]

from chef_backend.accounts.store import FirebaseSignInAccounts


def test_deleting_a_missing_sign_in_account_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(uid: str, app: object) -> None:
        raise auth.UserNotFoundError("gone")

    monkeypatch.setattr(auth, "delete_user", missing)
    accounts = FirebaseSignInAccounts("demo-chef-backend", app_name="test-accounts")
    try:
        accounts.delete("u1")
    finally:
        accounts.close()
