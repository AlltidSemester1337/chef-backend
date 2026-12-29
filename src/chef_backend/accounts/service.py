"""Delete a user's data and then their sign-in account.

The sign-in account goes last: until then the user can sign in and repeat the call,
and every step is safe to repeat. Shared recipes (isFavourite) are kept without an
owner; all other recipes are deleted.
"""

from collections.abc import Callable
from typing import Protocol


class AccountDataStore(Protocol):
    def delete_profile(self, uid: str) -> None:
        """Delete the user's public profile."""
        ...

    def remove_recipe_likes(self, uid: str) -> None:
        """Delete the user's likes, lowering each recipe's counter exactly once."""
        ...

    def delete_user_document(self, uid: str) -> None:
        """Delete users/{uid} and everything below it."""
        ...

    def delete_mcp_grants(self, uid: str) -> None:
        """Delete the user's MCP authorization codes and tokens."""
        ...

    def delete_usage(self, uid: str) -> None:
        """Delete the user's daily usage counts."""
        ...

    def remove_recipes(self, uid: str) -> None:
        """Remove the uid field from shared recipes; delete the others with their
        variants, embedding and like counter, and queue their images for deletion."""
        ...

    def delete_queued_images(self, uid: str) -> None:
        """Delete the queued images that no remaining recipe uses."""
        ...


class SignInAccounts(Protocol):
    def delete(self, uid: str) -> None:
        """Delete the sign-in account. A missing account is not an error."""
        ...


class DeletionIncompleteError(Exception):
    """A step failed. The sign-in account still exists, so the call can be repeated."""

    def __init__(self, step: str) -> None:
        super().__init__(step)
        self.step = step


class AccountDeletion:
    def __init__(self, data: AccountDataStore, accounts: SignInAccounts) -> None:
        self._data = data
        self._accounts = accounts

    def delete(self, uid: str) -> None:
        """Run every step in order, stopping at the first failure."""
        steps: tuple[tuple[str, Callable[[str], None]], ...] = (
            ("profile", self._data.delete_profile),
            # Before the user document: the likes below it say which counters to lower.
            ("recipe_likes", self._data.remove_recipe_likes),
            ("user_document", self._data.delete_user_document),
            ("mcp_grants", self._data.delete_mcp_grants),
            ("usage", self._data.delete_usage),
            ("recipes", self._data.remove_recipes),
            ("recipe_images", self._data.delete_queued_images),
            ("sign_in_account", self._accounts.delete),
        )
        for name, step in steps:
            try:
                step(uid)
            except Exception as error:
                raise DeletionIncompleteError(name) from error
