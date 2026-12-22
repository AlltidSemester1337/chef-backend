"""Spec for FirestoreEmbeddingStore, against the Firestore emulator.

Skipped unless FIRESTORE_EMULATOR_HOST is set (see tests/test_quota_firestore.py
for how to start the emulator). Each test uses its own recipe ids.
"""

import os
import uuid

import pytest
from google.cloud import firestore
from google.cloud.firestore_v1.vector import Vector

from chef_backend.recipes.similarity import (
    EMBEDDINGS_COLLECTION,
    FirestoreEmbeddingStore,
    StoredEmbedding,
)

pytestmark = pytest.mark.skipif(
    "FIRESTORE_EMULATOR_HOST" not in os.environ, reason="needs the Firestore emulator"
)


@pytest.fixture
def client() -> firestore.Client:
    return firestore.Client(project="demo-chef-backend")


def new_id() -> str:
    return f"recipe-{uuid.uuid4().hex}"


def embedding(content_hash: str = "h1") -> StoredEmbedding:
    return StoredEmbedding(content_hash=content_hash, vector=[0.6, 0.8])


def test_stored_embeddings_are_read_back(client: firestore.Client) -> None:
    a, b, missing = new_id(), new_id(), new_id()
    FirestoreEmbeddingStore(client).put_many({a: embedding("ha"), b: embedding("hb")})

    found = FirestoreEmbeddingStore(client).get_many([a, b, missing])  # a fresh cache

    assert found == {a: embedding("ha"), b: embedding("hb")}


def test_the_document_has_the_hash_the_vector_and_a_timestamp(client: firestore.Client) -> None:
    rid = new_id()
    FirestoreEmbeddingStore(client).put_many({rid: embedding()})

    data = client.collection(EMBEDDINGS_COLLECTION).document(rid).get().to_dict() or {}

    assert data["contentHash"] == "h1"
    assert data["vector"] == Vector([0.6, 0.8])  # not a list, which Firestore would index
    assert "updatedAt" in data


def test_a_new_embedding_replaces_the_old_one(client: firestore.Client) -> None:
    rid = new_id()
    store = FirestoreEmbeddingStore(client)
    store.put_many({rid: embedding("old")})
    store.put_many({rid: embedding("new")})

    assert FirestoreEmbeddingStore(client).get_many([rid])[rid].content_hash == "new"


def test_read_embeddings_are_served_from_memory_afterwards(client: firestore.Client) -> None:
    rid = new_id()
    FirestoreEmbeddingStore(client).put_many({rid: embedding()})
    store = FirestoreEmbeddingStore(client)
    store.get_many([rid])
    client.collection(EMBEDDINGS_COLLECTION).document(rid).delete()

    assert rid in store.get_many([rid])
