# The Firestore client is only partially typed; results are annotated where they land.
# pyright: reportUnknownMemberType=false
"""Where a user's data lives, in Firestore and in Firebase Authentication.

Deletes go through batches, not Client.recursive_delete: its bulk writer drops writes
that keep failing, and here a failure must stop the sign-in account from being deleted.
"""

from collections.abc import Callable, Iterable, Iterator
from itertools import batched
from typing import Any, Protocol
from urllib.parse import unquote, urlsplit

# firebase_admin ships without type stubs.
import firebase_admin  # pyright: ignore[reportMissingTypeStubs]
from firebase_admin import auth  # pyright: ignore[reportMissingTypeStubs]
from google.api_core.exceptions import NotFound
from google.cloud import firestore, storage  # pyright: ignore[reportMissingTypeStubs]

from chef_backend.budget import USAGE_COLLECTION
from chef_backend.mcp_server.store import CODES_COLLECTION, TOKENS_COLLECTION
from chef_backend.quota import USERS_COLLECTION
from chef_backend.recipes.repository import RECIPES_COLLECTION, VARIANTS_COLLECTION
from chef_backend.recipes.similarity import EMBEDDINGS_COLLECTION

# Firestore allows 500 writes per batch or transaction.
BATCH_SIZE = 400
VARIANTS_PER_TRANSACTION = 400
# Images of deleted recipes, written in the same transaction as the delete so that a
# failed run still knows them. No Firestore rule matches it, so clients cannot use it.
IMAGE_QUEUE_COLLECTION = "account_image_deletions"
# Written by the app (see firestore.rules in the app repository).
PROFILES_COLLECTION = "profiles"
# Both the user's own marks, users/{uid}/recipe_likes/{recipeId}, and the public
# counters, recipe_likes/{recipeId}.
RECIPE_LIKES_COLLECTION = "recipe_likes"


class RecipeImages(Protocol):
    def object_name(self, url: str) -> str | None:
        """The name of the stored recipe image behind the URL, or None if not ours."""
        ...

    def delete(self, name: str) -> None:
        """Delete the image. A missing image is not an error."""
        ...


class FirestoreAccountDataStore:
    def __init__(self, client: firestore.Client, images: RecipeImages) -> None:
        self._client = client
        self._images = images

    def delete_profile(self, uid: str) -> None:
        self._client.collection(PROFILES_COLLECTION).document(uid).delete()

    def remove_recipe_likes(self, uid: str) -> None:
        user_ref: Any = self._client.collection(USERS_COLLECTION).document(uid)
        for mark in user_ref.collection(RECIPE_LIKES_COLLECTION).list_documents():
            self._remove_like(mark)

    def delete_user_document(self, uid: str) -> None:
        user_ref = self._client.collection(USERS_COLLECTION).document(uid)
        self._in_batches(self._all_but_likes(user_ref), lambda batch, ref: batch.delete(ref))

    def delete_mcp_grants(self, uid: str) -> None:
        # Codes first: a code left behind could still be exchanged for new tokens.
        self._delete_where_uid(CODES_COLLECTION, uid)
        self._delete_where_uid(TOKENS_COLLECTION, uid)

    def delete_usage(self, uid: str) -> None:
        self._delete_where_uid(USAGE_COLLECTION, uid)

    def remove_recipes(self, uid: str) -> None:
        for recipe_ref in self._owned(RECIPES_COLLECTION, uid):
            embedding_ref = self._client.collection(EMBEDDINGS_COLLECTION).document(recipe_ref.id)
            queue_ref = self._client.collection(IMAGE_QUEUE_COLLECTION).document(recipe_ref.id)
            likes_ref = self._client.collection(RECIPE_LIKES_COLLECTION).document(recipe_ref.id)
            done = False
            while not done:
                done = _remove_recipe(
                    self._client.transaction(),
                    recipe_ref,
                    embedding_ref,
                    queue_ref,
                    likes_ref,
                    uid,
                )

    def delete_queued_images(self, uid: str) -> None:
        query = self._client.collection(IMAGE_QUEUE_COLLECTION).where(
            filter=firestore.FieldFilter("uid", "==", uid)
        )
        queued: list[Any] = list(query.stream())
        if not queued:
            return
        # Copies of a recipe share its image, possibly under another form of the URL, so
        # compare object names over all recipes. Few enough to read for a rare call.
        recipes = self._client.collection(RECIPES_COLLECTION).select(["imageUrl"]).stream()
        in_use = {self._object_name(snapshot) for snapshot in recipes}
        for entry in queued:
            name = self._object_name(entry)
            if name is not None and name not in in_use:
                self._images.delete(name)
            entry.reference.delete()

    def _all_but_likes(self, user_ref: Any) -> Iterator[Any]:
        """The user's tree without the likes, which are removed here one by one.

        A like added after remove_recipe_likes ran must not be deleted in a batch: its
        counter would never be lowered.
        """
        likes = f"{user_ref.path}/{RECIPE_LIKES_COLLECTION}/"
        for ref in _tree(user_ref):
            if ref.path.startswith(likes):
                self._remove_like(ref)
            else:
                yield ref

    def _remove_like(self, mark_ref: Any) -> None:
        counter_ref = self._client.collection(RECIPE_LIKES_COLLECTION).document(mark_ref.id)
        _remove_like(self._client.transaction(), mark_ref, counter_ref)

    def _object_name(self, snapshot: Any) -> str | None:
        data: dict[str, Any] = snapshot.to_dict() or {}
        url = data.get("imageUrl")
        return self._images.object_name(url) if isinstance(url, str) else None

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


@firestore.transactional  # pyright: ignore[reportUnknownMemberType]
def _remove_like(transaction: firestore.Transaction, mark_ref: Any, counter_ref: Any) -> None:
    """Delete one like and lower its counter together, so a rerun cannot lower it twice."""
    if not mark_ref.get(transaction=transaction).exists:
        return
    counter = counter_ref.get(transaction=transaction)
    transaction.delete(mark_ref)  # pyright: ignore[reportUnknownMemberType]
    if not counter.exists:
        return  # deleted with its recipe
    data: dict[str, Any] = counter.to_dict() or {}
    count = data.get("count")
    if isinstance(count, int) and count > 1:
        transaction.update(counter_ref, {"count": count - 1})  # pyright: ignore[reportUnknownMemberType]
    else:
        transaction.delete(counter_ref)  # pyright: ignore[reportUnknownMemberType]


@firestore.transactional  # pyright: ignore[reportUnknownMemberType]
def _remove_recipe(
    transaction: firestore.Transaction,
    recipe_ref: Any,
    embedding_ref: Any,
    queue_ref: Any,
    likes_ref: Any,
    uid: str,
) -> bool:
    """Unlink or delete one recipe; False if variants remain and it must run again.

    isFavourite is read in the transaction, so a recipe shared meanwhile is not deleted.
    """
    data: dict[str, Any] = recipe_ref.get(transaction=transaction).to_dict() or {}
    if data.get("uid") != uid:
        return True
    if data.get("isFavourite") is True:
        # The field is removed, not set to null: the app cannot read a null uid.
        transaction.update(recipe_ref, {"uid": firestore.DELETE_FIELD})  # pyright: ignore[reportUnknownMemberType]
        return True
    variants_query = recipe_ref.collection(VARIANTS_COLLECTION).limit(VARIANTS_PER_TRANSACTION)
    variants: list[Any] = list(variants_query.stream(transaction=transaction))
    for variant in variants:
        transaction.delete(variant.reference)  # pyright: ignore[reportUnknownMemberType]
    if len(variants) == VARIANTS_PER_TRANSACTION:
        return False
    transaction.delete(embedding_ref)  # pyright: ignore[reportUnknownMemberType]
    # Other users' marks stay; removing them later accepts the missing counter.
    transaction.delete(likes_ref)  # pyright: ignore[reportUnknownMemberType]
    transaction.delete(recipe_ref)  # pyright: ignore[reportUnknownMemberType]
    if isinstance(data.get("imageUrl"), str):
        transaction.set(queue_ref, {"uid": uid, "imageUrl": data["imageUrl"]})  # pyright: ignore[reportUnknownMemberType]
    return True


class FirebaseRecipeImages:
    """Needs the IAM permission storage.objects.delete on every bucket.

    With several buckets, an object name means the same image in each of them.
    """

    def __init__(self, client: storage.Client, *bucket_names: str) -> None:
        self._buckets: list[Any] = [client.bucket(name) for name in bucket_names]  # pyright: ignore[reportUnknownMemberType]
        # The two URL forms recipes use (see firestore.rules in the app repository).
        self._prefixes = [
            prefix
            for name in bucket_names
            for prefix in (
                ("firebasestorage.googleapis.com", f"/v0/b/{name}/o/"),
                ("storage.googleapis.com", f"/{name}/"),
            )
        ]

    def object_name(self, url: str) -> str | None:
        parts = urlsplit(url)
        for host, prefix in self._prefixes:
            if parts.netloc == host and parts.path.startswith(prefix):
                name = unquote(parts.path.removeprefix(prefix))
                return name if name.startswith("recipes/") else None
        return None

    def delete(self, name: str) -> None:
        for bucket in self._buckets:
            try:
                bucket.blob(name).delete()
            except NotFound:
                continue  # never in this bucket, or deleted by an earlier attempt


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
