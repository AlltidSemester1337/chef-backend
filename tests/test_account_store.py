from unittest.mock import MagicMock

import pytest
from firebase_admin import auth  # pyright: ignore[reportMissingTypeStubs]
from google.api_core.exceptions import Forbidden, NotFound

from chef_backend.accounts import routes
from chef_backend.accounts.store import FirebaseRecipeImages, FirebaseSignInAccounts
from chef_backend.config import Settings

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


@pytest.mark.parametrize("bucket", ["new-bucket", "old-bucket"])
@pytest.mark.parametrize(
    "url",
    [
        "https://firebasestorage.googleapis.com/v0/b/{}/o/recipes%2Fa.jpg?alt=media",
        "https://storage.googleapis.com/{}/recipes/a.jpg",
    ],
)
def test_an_image_has_the_same_name_in_both_buckets(url: str, bucket: str) -> None:
    images = FirebaseRecipeImages(MagicMock(), "new-bucket", "old-bucket")

    assert images.object_name(url.format(bucket)) == "recipes/a.jpg"
    assert images.object_name(url.format("other-bucket")) is None


@pytest.mark.parametrize("missing_in", [None, "new-bucket", "old-bucket"])
def test_an_image_is_deleted_from_both_buckets(missing_in: str | None) -> None:
    buckets = {name: MagicMock() for name in ("new-bucket", "old-bucket")}
    if missing_in:
        buckets[missing_in].blob.return_value.delete.side_effect = NotFound("gone")
    client = MagicMock()
    client.bucket.side_effect = buckets.__getitem__

    FirebaseRecipeImages(client, *buckets).delete("recipes/a.jpg")

    for bucket in buckets.values():
        bucket.blob.assert_called_once_with("recipes/a.jpg")
        bucket.blob.return_value.delete.assert_called_once_with()


@pytest.mark.parametrize(
    ("legacy", "expected"), [(None, ["new-bucket"]), ("old-bucket", ["new-bucket", "old-bucket"])]
)
def test_account_deletion_uses_the_configured_buckets(
    monkeypatch: pytest.MonkeyPatch, legacy: str | None, expected: list[str]
) -> None:
    settings = Settings(
        gcp_project_id="demo", storage_bucket="new-bucket", storage_legacy_bucket=legacy
    )
    images = MagicMock()
    monkeypatch.setattr(routes, "get_settings", lambda: settings)
    monkeypatch.setattr(routes, "FirebaseRecipeImages", images)
    for name in ("storage", "get_firestore_client", "FirebaseSignInAccounts"):
        monkeypatch.setattr(routes, name, MagicMock())

    routes.get_account_deletion.__wrapped__()

    assert list(images.call_args.args[1:]) == expected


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
