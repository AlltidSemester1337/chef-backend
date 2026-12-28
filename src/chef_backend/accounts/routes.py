"""DELETE /v1/account: the signed-in user deletes their own account.

The uid comes from the verified ID token and nowhere else.
"""

import logging
import time
from functools import lru_cache
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from google.cloud import storage  # pyright: ignore[reportMissingTypeStubs]

from chef_backend.accounts.service import AccountDeletion, DeletionIncompleteError
from chef_backend.accounts.store import (
    FirebaseRecipeImages,
    FirebaseSignInAccounts,
    FirestoreAccountDataStore,
)
from chef_backend.ai.dependencies import get_firestore_client
from chef_backend.auth import Claims, get_verified_claims
from chef_backend.config import get_settings

logger = logging.getLogger(__name__)

# How old the sign-in (not the token, which is refreshed hourly) may be.
MAX_SIGN_IN_AGE_SECONDS = 5 * 60


@lru_cache
def get_account_deletion() -> AccountDeletion:
    """Tests replace this through app.dependency_overrides."""
    settings = get_settings()
    project_id = settings.gcp_project_id
    if not project_id or not settings.storage_bucket:
        raise RuntimeError("CHEF_GCP_PROJECT_ID and CHEF_STORAGE_BUCKET must be set")
    buckets = [settings.storage_bucket]
    if settings.storage_legacy_bucket:
        buckets.append(settings.storage_legacy_bucket)
    images = FirebaseRecipeImages(storage.Client(project=project_id), *buckets)
    return AccountDeletion(
        FirestoreAccountDataStore(get_firestore_client(), images),
        FirebaseSignInAccounts(project_id),
    )


def get_recently_signed_in_uid(
    claims: Annotated[Claims, Depends(get_verified_claims)],
) -> str:
    """The caller's uid, if they entered their credentials recently enough."""
    auth_time = claims.get("auth_time")
    if not isinstance(auth_time, int) or time.time() - auth_time > MAX_SIGN_IN_AGE_SECONDS:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "recent_sign_in_required")
    return claims["uid"]


router = APIRouter(prefix="/v1/account", tags=["account"])


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
def delete_account(
    uid: Annotated[str, Depends(get_recently_signed_in_uid)],
    deletion: Annotated[AccountDeletion, Depends(get_account_deletion)],
) -> None:
    try:
        deletion.delete(uid)
    except DeletionIncompleteError as error:
        # Only the step and the error type: messages can contain document paths with the uid.
        logger.error(
            "account deletion stopped at %s: %s", error.step, type(error.__cause__).__name__
        )
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "deletion_incomplete") from None
