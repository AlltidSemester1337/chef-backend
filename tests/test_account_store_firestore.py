"""FirestoreAccountDataStore against the Firestore emulator (see test_quota_firestore.py)."""

import os
import uuid

import pytest
from google.cloud import firestore

from chef_backend.accounts import store as account_store
from chef_backend.accounts.store import FirestoreAccountDataStore

pytestmark = pytest.mark.skipif(
    "FIRESTORE_EMULATOR_HOST" not in os.environ, reason="needs the Firestore emulator"
)


@pytest.fixture
def client() -> firestore.Client:
    return firestore.Client(project="demo-chef-backend")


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

    FirestoreAccountDataStore(client).delete_user_document(uid)

    assert [p for p in paths if client.document(f"users/{uid}{p}").get().exists] == []
    assert all(client.document(f"users/{other}{p}").get().exists for p in paths)


def test_deleting_twice_or_without_data_is_fine(client: firestore.Client) -> None:
    store = FirestoreAccountDataStore(client)
    uid = new_uid()

    for _ in range(2):
        store.delete_user_document(uid)
        store.delete_mcp_grants(uid)
        store.delete_usage(uid)
        store.unlink_recipes(uid)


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

    getattr(FirestoreAccountDataStore(client), method)(uid)

    assert not mine.get().exists
    assert theirs.get().exists


def test_recipes_stay_but_lose_their_owner(client: firestore.Client) -> None:
    uid, other = new_uid(), new_uid()
    mine = client.collection("recipes").document(new_uid())
    theirs = client.collection("recipes").document(new_uid())
    variant = mine.collection("variants").document("v1")
    mine.set({"uid": uid, "title": "Soup", "isFavourite": False})
    theirs.set({"uid": other, "title": "Stew"})
    variant.set({"label": "Vegan"})

    FirestoreAccountDataStore(client).unlink_recipes(uid)

    assert mine.get().to_dict() == {"title": "Soup", "isFavourite": False}
    assert (theirs.get().to_dict() or {})["uid"] == other
    assert variant.get().exists
