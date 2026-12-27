from unittest.mock import MagicMock

import pytest
from firebase_admin import auth  # pyright: ignore[reportMissingTypeStubs]
from google.api_core.exceptions import Forbidden, NotFound

from chef_backend.accounts.store import FirebaseRecipeImages, FirebaseSignInAccounts

FIREBASE = "https://firebasestorage.googleapis.com/v0/b/demo-bucket/o/"
GCS = "https://storage.googleapis.com/demo-bucket/"


@pytest.mark.parametrize(
    ("url", "name"),
    [
        (f"{FIREBASE}recipes%2Fa.jpg?alt=media", "recipes/a.jpg"),
        (f"{FIREBASE}recipes%2Fa.jpg?alt=media&token=t", "recipes/a.jpg"),
        (f"{GCS}recipes/a.jpg", "recipes/a.jpg"),
        (f"{GCS}videos/a.mp4", None),
        ("https://storage.googleapis.com/other-bucket/recipes/a.jpg", None),
        ("https://example.com/v0/b/demo-bucket/o/recipes%2Fa.jpg", None),
        ("", None),
    ],
)
def test_only_recipe_images_in_our_bucket_have_an_object_name(url: str, name: str | None) -> None:
    assert FirebaseRecipeImages(MagicMock(), "demo-bucket").object_name(url) == name


@pytest.mark.parametrize("error", [None, NotFound("gone")])
def test_deleting_an_image_accepts_that_it_is_gone(error: Exception | None) -> None:
    client = MagicMock()
    client.bucket.return_value.blob.return_value.delete.side_effect = error

    FirebaseRecipeImages(client, "demo-bucket").delete("recipes/a.jpg")

    client.bucket.return_value.blob.assert_called_once_with("recipes/a.jpg")


def test_a_refused_image_delete_is_an_error() -> None:
    client = MagicMock()
    client.bucket.return_value.blob.return_value.delete.side_effect = Forbidden("no")

    with pytest.raises(Forbidden):
        FirebaseRecipeImages(client, "demo-bucket").delete("recipes/a.jpg")


def test_deleting_a_missing_sign_in_account_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(uid: str, app: object) -> None:
        raise auth.UserNotFoundError("gone")

    monkeypatch.setattr(auth, "delete_user", missing)
    accounts = FirebaseSignInAccounts("demo-chef-backend", app_name="test-accounts")
    try:
        accounts.delete("u1")
    finally:
        accounts.close()
