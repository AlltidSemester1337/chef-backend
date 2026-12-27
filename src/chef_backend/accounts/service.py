"""Delete a user's data and then their sign-in account.

The sign-in account goes last: until then the user can sign in and repeat the call,
and every step is safe to repeat. Recipes are kept (other users may have saved them
to lists) but lose their owner.
"""

from collections.abc import Callable
from typing import Protocol


class AccountDataStore(Protocol):
    def delete_user_document(self, uid: str) -> None:
        """Delete users/{uid} and everything below it."""
        ...

    def delete_mcp_grants(self, uid: str) -> None:
        """Delete the user's MCP authorization codes and tokens."""
        ...

    def delete_usage(self, uid: str) -> None:
        """Delete the user's daily usage counts."""
        ...

    def unlink_recipes(self, uid: str) -> None:
        """Remove the uid field from every recipe the user owns."""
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
            ("user_document", self._data.delete_user_document),
            ("mcp_grants", self._data.delete_mcp_grants),
            ("usage", self._data.delete_usage),
            ("recipes", self._data.unlink_recipes),
            ("sign_in_account", self._accounts.delete),
        )
        for name, step in steps:
            try:
                step(uid)
            except Exception as error:
                raise DeletionIncompleteError(name) from error
