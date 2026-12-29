"""FirestoreAccountDataStore against the Firestore emulator (see test_quota_firestore.py)."""

import os
import uuid
from typing import Any
from unittest.mock import MagicMock

import pytest
from google.cloud import firestore

from chef_backend.accounts import store as account_store
from chef_backend.accounts.service import AccountDeletion
from chef_backend.accounts.store import FirebaseRecipeImages, FirestoreAccountDataStore

pytestmark = pytest.mark.skipif(
    "FIRESTORE_EMULATOR_HOST" not in os.environ, reason="needs the Firestore emulator"
)


@pytest.fixture
def client() -> firestore.Client:
    return firestore.Client(project="demo-chef-backend")


GCS = "https://storage.googleapis.com/demo-bucket/"


class FakeImages:
    """Real URL parsing, recorded deletes, optionally refusing them."""

    def __init__(self) -> None:
        self.deleted: list[str] = []
        self.failing = False
        self._parser = FirebaseRecipeImages(MagicMock(), "demo-bucket")

    def object_name(self, url: str) -> str | None:
        return self._parser.object_name(url)

    def delete(self, name: str) -> None:
        if self.failing:
            raise RuntimeError("refused")
        self.deleted.append(name)


def new_store(client: firestore.Client, images: FakeImages | None = None) -> Any:
    return FirestoreAccountDataStore(client, images or FakeImages())


def new_recipe(client: firestore.Client, uid: str, **fields: Any) -> Any:
    """A recipe with one variant and an embedding."""
    ref = client.collection("recipes").document(new_uid())
    ref.set({"uid": uid, "title": "Soup", **fields})
    ref.collection("variants").document("v1").set({"label": "Vegan"})
    client.collection("recipe_embeddings").document(ref.id).set({"contentHash": "h"})
    return ref


def parts(client: firestore.Client, ref: Any) -> tuple[bool, bool, bool]:
    """Whether the recipe, its variant and its embedding exist."""
    return (
        ref.get().exists,
        ref.collection("variants").document("v1").get().exists,
        client.collection("recipe_embeddings").document(ref.id).get().exists,
    )


def new_uid() -> str:
    return f"user-{uuid.uuid4()}"


def test_deletes_the_user_document_and_everything_below_it(
    client: firestore.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(account_store, "BATCH_SIZE", 2)  # several batches
    uid, other = new_uid(), new_uid()
    paths = [
        "",
        "/chat_history/m1",
        "/chat_history/m2",
        "/liked_messages/m1",
        "/lists/l1",
        "/unknown/parent/nested/child",  # below a document that does not exist
    ]
    for owner in (uid, other):
        for path in paths:
            client.document(f"users/{owner}{path}").set({"x": 1})

    new_store(client).delete_user_document(uid)

    assert [p for p in paths if client.document(f"users/{uid}{p}").get().exists] == []
    assert all(client.document(f"users/{other}{p}").get().exists for p in paths)


def test_deleting_twice_or_without_data_is_fine(client: firestore.Client) -> None:
    store = new_store(client)
    uid = new_uid()

    for _ in range(2):
        store.delete_profile(uid)
        store.remove_recipe_likes(uid)
        store.delete_user_document(uid)
        store.delete_mcp_grants(uid)
        store.delete_usage(uid)
        store.remove_recipes(uid)
        store.delete_queued_images(uid)


@pytest.mark.parametrize(
    ("collection", "method"),
    [
        ("mcp_codes", "delete_mcp_grants"),
        ("mcp_tokens", "delete_mcp_grants"),
        ("usage_daily", "delete_usage"),
    ],
)
def test_deletes_only_the_users_documents(
    client: firestore.Client, collection: str, method: str
) -> None:
    uid = new_uid()
    mine = client.collection(collection).document(new_uid())
    theirs = client.collection(collection).document(new_uid())
    mine.set({"uid": uid})
    theirs.set({"uid": new_uid()})

    getattr(new_store(client), method)(uid)

    assert not mine.get().exists
    assert theirs.get().exists


def test_shared_recipes_stay_with_variants_and_embedding_but_without_owner(
    client: firestore.Client,
) -> None:
    uid = new_uid()
    shared = new_recipe(client, uid, isFavourite=True, imageUrl=f"{GCS}recipes/s.jpg")
    images = FakeImages()
    store = new_store(client, images)

    store.remove_recipes(uid)
    store.delete_queued_images(uid)

    assert shared.get().to_dict() == {
        "title": "Soup",
        "isFavourite": True,
        "imageUrl": f"{GCS}recipes/s.jpg",
    }
    assert parts(client, shared) == (True, True, True)
    assert images.deleted == []


@pytest.mark.parametrize("fields", [{"isFavourite": False}, {}])
def test_private_recipes_are_deleted_with_everything_they_own(
    client: firestore.Client, fields: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(account_store, "VARIANTS_PER_TRANSACTION", 2)  # several rounds
    uid, image = new_uid(), f"recipes/{new_uid()}.jpg"
    private = new_recipe(client, uid, imageUrl=f"{GCS}{image}", **fields)
    for variant in ("v2", "v3", "v4"):
        private.collection("variants").document(variant).set({"label": variant})
    images = FakeImages()
    store = new_store(client, images)

    store.remove_recipes(uid)
    store.delete_queued_images(uid)

    assert parts(client, private) == (False, False, False)
    assert list(private.collection("variants").stream()) == []
    assert images.deleted == [image]


def test_another_users_recipes_are_untouched(client: firestore.Client) -> None:
    other = new_recipe(client, new_uid(), isFavourite=False)

    new_store(client).remove_recipes(new_uid())

    assert parts(client, other) == (True, True, True)


def test_an_image_another_recipe_uses_is_kept(client: firestore.Client) -> None:
    uid, name = new_uid(), f"{new_uid()}.jpg"
    new_recipe(client, uid, imageUrl=f"{GCS}recipes/{name}")
    # A copy by someone else, pointing at the same object with the other URL form.
    url = f"https://firebasestorage.googleapis.com/v0/b/demo-bucket/o/recipes%2F{name}?alt=media"
    new_recipe(client, new_uid(), imageUrl=url)
    images = FakeImages()
    store = new_store(client, images)

    store.remove_recipes(uid)
    store.delete_queued_images(uid)

    assert images.deleted == []


def test_a_recipe_shared_during_the_deletion_is_not_deleted(
    client: firestore.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    uid = new_uid()
    recipe = new_recipe(client, uid, isFavourite=False)
    store = new_store(client)
    list_owned = store._owned

    def share_after_listing(collection: str, owner: str) -> list[Any]:
        owned = list_owned(collection, owner)
        recipe.update({"isFavourite": True})
        return owned

    monkeypatch.setattr(store, "_owned", share_after_listing)

    store.remove_recipes(uid)

    assert parts(client, recipe) == (True, True, True)
    assert "uid" not in (recipe.get().to_dict() or {})


def test_a_rerun_deletes_the_images_a_failed_run_left(client: firestore.Client) -> None:
    uid, image = new_uid(), f"recipes/{new_uid()}.jpg"
    private = new_recipe(client, uid, imageUrl=f"{GCS}{image}")
    images = FakeImages()
    images.failing = True
    store = new_store(client, images)
    store.remove_recipes(uid)
    with pytest.raises(RuntimeError):
        store.delete_queued_images(uid)
    assert parts(client, private) == (False, False, False)
    images.failing = False

    store.remove_recipes(uid)
    store.delete_queued_images(uid)

    assert images.deleted == [image]
    assert not client.collection("account_image_deletions").document(private.id).get().exists


def test_a_rerun_finishes_recipes_a_failed_run_did_not_reach(
    client: firestore.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    uid = new_uid()
    recipes = [new_recipe(client, uid) for _ in range(2)]
    store = new_store(client)
    remove = account_store._remove_recipe
    calls: list[int] = []

    def fail_second(*args: Any) -> bool:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("halfway")
        return remove(*args)

    monkeypatch.setattr(account_store, "_remove_recipe", fail_second)
    with pytest.raises(RuntimeError):
        store.remove_recipes(uid)
    assert sorted(ref.get().exists for ref in recipes) == [False, True]

    store.remove_recipes(uid)

    assert [parts(client, ref) for ref in recipes] == [(False, False, False)] * 2


def like(client: firestore.Client, uid: str, recipe_id: str, count: int | None) -> None:
    """A user's mark, and the recipe's counter unless count is None."""
    client.document(f"users/{uid}/recipe_likes/{recipe_id}").set(
        {"createdAt": firestore.SERVER_TIMESTAMP}
    )
    if count is not None:
        client.document(f"recipe_likes/{recipe_id}").set({"count": count})


def count_of(client: firestore.Client, recipe_id: str) -> int | None:
    data = client.document(f"recipe_likes/{recipe_id}").get().to_dict()
    return None if data is None else data["count"]


def marks(client: firestore.Client, uid: str) -> set[str]:
    return {snapshot.id for snapshot in client.collection(f"users/{uid}/recipe_likes").stream()}


def test_deletes_only_the_users_profile(client: firestore.Client) -> None:
    uid, other = new_uid(), new_uid()
    for owner in (uid, other):
        client.document(f"profiles/{owner}").set({"displayName": "Test Cook"})

    new_store(client).delete_profile(uid)

    assert not client.document(f"profiles/{uid}").get().exists
    assert client.document(f"profiles/{other}").get().exists


def test_removing_likes_lowers_each_counter_by_one(client: firestore.Client) -> None:
    uid, other = new_uid(), new_uid()
    popular, single, zero, untouched = (new_uid() for _ in range(4))
    like(client, uid, popular, 3)
    like(client, uid, single, 1)
    like(client, uid, zero, 0)  # already wrong: must not go below zero
    like(client, other, popular, 3)
    like(client, other, untouched, 1)

    new_store(client).remove_recipe_likes(uid)

    assert marks(client, uid) == set()
    assert count_of(client, popular) == 2
    assert count_of(client, single) is None
    assert count_of(client, zero) is None
    assert marks(client, other) == {popular, untouched}
    assert count_of(client, untouched) == 1


def test_a_like_without_a_counter_is_removed(client: firestore.Client) -> None:
    uid, recipe_id = new_uid(), new_uid()
    like(client, uid, recipe_id, None)

    new_store(client).remove_recipe_likes(uid)

    assert marks(client, uid) == set()
    assert count_of(client, recipe_id) is None


def test_a_rerun_after_a_failure_lowers_no_counter_twice(
    client: firestore.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    uid = new_uid()
    liked = [new_uid() for _ in range(3)]
    for recipe_id in liked:
        like(client, uid, recipe_id, 5)
    store = new_store(client)
    remove = account_store._remove_like
    calls: list[int] = []

    def fail_second(*args: Any) -> None:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("halfway")
        remove(*args)

    monkeypatch.setattr(account_store, "_remove_like", fail_second)
    with pytest.raises(RuntimeError):
        store.remove_recipe_likes(uid)
    assert sorted(count_of(client, recipe_id) or 0 for recipe_id in liked) == [4, 5, 5]

    store.remove_recipe_likes(uid)
    store.remove_recipe_likes(uid)

    assert [count_of(client, recipe_id) for recipe_id in liked] == [4, 4, 4]
    assert marks(client, uid) == set()


def test_a_like_added_after_the_likes_step_is_still_uncounted(client: firestore.Client) -> None:
    uid, recipe_id = new_uid(), new_uid()
    store = new_store(client)
    store.remove_recipe_likes(uid)
    like(client, uid, recipe_id, 2)
    client.document(f"users/{uid}").set({"x": 1})

    store.delete_user_document(uid)

    assert marks(client, uid) == set()
    assert count_of(client, recipe_id) == 1
    assert not client.document(f"users/{uid}").get().exists


def test_a_deleted_recipe_loses_its_counter_and_other_marks_can_still_go(
    client: firestore.Client,
) -> None:
    uid, other = new_uid(), new_uid()
    private = new_recipe(client, uid)
    like(client, other, private.id, 1)
    store = new_store(client)

    store.remove_recipes(uid)

    assert count_of(client, private.id) is None
    assert marks(client, other) == {private.id}

    store.remove_recipe_likes(other)

    assert marks(client, other) == set()
    assert count_of(client, private.id) is None


def test_a_shared_recipe_keeps_its_likes(client: firestore.Client) -> None:
    uid, other = new_uid(), new_uid()
    shared = new_recipe(client, uid, isFavourite=True)
    like(client, other, shared.id, 1)

    new_store(client).remove_recipes(uid)

    assert count_of(client, shared.id) == 1


def test_the_whole_deletion_removes_the_social_data(client: firestore.Client) -> None:
    uid, other = new_uid(), new_uid()
    shared = new_recipe(client, other, isFavourite=True)
    private = new_recipe(client, uid)
    client.document(f"profiles/{uid}").set({"displayName": "Test Cook"})
    like(client, uid, shared.id, 2)
    like(client, uid, private.id, 1)  # the user's own recipe
    like(client, other, shared.id, 2)
    accounts = MagicMock()

    AccountDeletion(new_store(client), accounts).delete(uid)

    assert not client.document(f"profiles/{uid}").get().exists
    assert marks(client, uid) == set()
    assert count_of(client, shared.id) == 1
    assert count_of(client, private.id) is None
    assert marks(client, other) == {shared.id}
    accounts.delete.assert_called_once_with(uid)
