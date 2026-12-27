# The Firestore client is only partially typed; results are annotated where they land.
# pyright: reportUnknownMemberType=false
"""Where a user's data lives, in Firestore and in Firebase Authentication.

Deletes go through batches, not Client.recursive_delete: its bulk writer drops writes
that keep failing, and here a failure must stop the sign-in account from being deleted.
"""

from collections.abc import Callable, Iterable, Iterator
from itertools import batched
from typing import Any

# firebase_admin ships without type stubs.
import firebase_admin  # pyright: ignore[reportMissingTypeStubs]
from firebase_admin import auth  # pyright: ignore[reportMissingTypeStubs]
from google.cloud import firestore

from chef_backend.budget import USAGE_COLLECTION
from chef_backend.mcp_server.store import CODES_COLLECTION, TOKENS_COLLECTION
from chef_backend.quota import USERS_COLLECTION
from chef_backend.recipes.repository import RECIPES_COLLECTION

# Firestore allows 500 writes per batch.
BATCH_SIZE = 400


class FirestoreAccountDataStore:
    def __init__(self, client: firestore.Client) -> None:
        self._client = client

    def delete_user_document(self, uid: str) -> None:
        user_ref = self._client.collection(USERS_COLLECTION).document(uid)
        self._in_batches(_tree(user_ref), lambda batch, ref: batch.delete(ref))

    def delete_mcp_grants(self, uid: str) -> None:
        # Codes first: a code left behind could still be exchanged for new tokens.
        self._delete_where_uid(CODES_COLLECTION, uid)
        self._delete_where_uid(TOKENS_COLLECTION, uid)

    def delete_usage(self, uid: str) -> None:
        self._delete_where_uid(USAGE_COLLECTION, uid)

    def unlink_recipes(self, uid: str) -> None:
        # The field is removed, not set to null: the app cannot read a null uid.
        self._in_batches(
            self._owned(RECIPES_COLLECTION, uid),
            lambda batch, ref: batch.update(ref, {"uid": firestore.DELETE_FIELD}),
        )

    def _delete_where_uid(self, collection: str, uid: str) -> None:
        self._in_batches(self._owned(collection, uid), lambda batch, ref: batch.delete(ref))

    def _owned(self, collection: str, uid: str) -> list[Any]:
        query = self._client.collection(collection).where(
            filter=firestore.FieldFilter("uid", "==", uid)
        )
        return [snapshot.reference for snapshot in query.stream()]

    def _in_batches(self, refs: Iterable[Any], write: Callable[[Any, Any], object]) -> None:
        for chunk in batched(refs, BATCH_SIZE, strict=False):
            batch = self._client.batch()
            for ref in chunk:
                write(batch, ref)
            batch.commit()


def _tree(ref: Any) -> Iterator[Any]:
    """The document and every document below it, children before parents."""
    for collection in ref.collections():
        # list_documents also returns missing documents that only hold subcollections.
        for child in collection.list_documents():
            yield from _tree(child)
    yield ref


class FirebaseSignInAccounts:
    """Needs the IAM permission firebaseauth.users.delete."""

    def __init__(self, project_id: str, app_name: str = "chef-backend-accounts") -> None:
        self._app = firebase_admin.initialize_app(  # pyright: ignore[reportUnknownMemberType]
            options={"projectId": project_id}, name=app_name
        )

    def delete(self, uid: str) -> None:
        try:
            auth.delete_user(uid, app=self._app)  # pyright: ignore[reportUnknownMemberType]
        except auth.UserNotFoundError:
            return  # deleted by an earlier attempt

    def close(self) -> None:
        firebase_admin.delete_app(self._app)  # pyright: ignore[reportUnknownMemberType]
