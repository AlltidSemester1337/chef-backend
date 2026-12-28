"""Recipe reads for one signed-in user: the layer the HTTP routes and MCP tools call.

Every method takes the caller's uid and applies the access policy, so a caller can
never reach a recipe by guessing its id. Invisible and missing recipes look the same
(None), which the routes turn into 404.
"""

import re
from datetime import UTC, datetime
from enum import StrEnum

from chef_backend.recipes.access import is_visible_to
from chef_backend.recipes.models import Recipe, RecipeVariant
from chef_backend.recipes.repository import RecipeRepository
from chef_backend.recipes.search import search_recipes

# Search bounds, the same for the HTTP API and the MCP tools.
MAX_SEARCH_LIMIT = 50
MAX_QUERY_CHARS = 200
MAX_RECIPE_ID_CHARS = 128

_OLDEST = datetime.min.replace(tzinfo=UTC)
# Firestore auto-ids and the migrated RTDB push ids. Anything else, in particular a
# "/", would make document() address a different path than a recipe.
_RECIPE_ID = re.compile(rf"[A-Za-z0-9_-]{{1,{MAX_RECIPE_ID_CHARS}}}")


def is_recipe_id(value: str) -> bool:
    """Whether the value can name a recipe document. Check before reading it."""
    return _RECIPE_ID.fullmatch(value) is not None


class Scope(StrEnum):
    MINE = "mine"
    # Everything shared with the community, the user's own shared recipes included.
    COMMUNITY = "community"
    # Shared recipes by anyone but the user (including orphaned ones).
    OTHERS = "others"
    ALL = "all"


class RecipeService:
    def __init__(self, repository: RecipeRepository) -> None:
        self._repository = repository

    def search(self, uid: str, query: str, scope: Scope, limit: int) -> list[Recipe]:
        return search_recipes(self.candidates(uid, scope), query, limit)

    def get(self, uid: str, recipe_id: str) -> Recipe | None:
        if not is_recipe_id(recipe_id):
            return None
        recipe = self._repository.get(recipe_id)
        return recipe if recipe is not None and is_visible_to(recipe, uid) else None

    def list_variants(self, uid: str, recipe_id: str) -> list[RecipeVariant] | None:
        """The variants of a visible recipe, or None if the recipe is not visible."""
        if self.get(uid, recipe_id) is None:
            return None
        return self._repository.list_variants(recipe_id)

    def candidates(self, uid: str, scope: Scope) -> list[Recipe]:
        """The recipes in `scope` that the user may see, newest first.

        Of the community's recipes only the newest are read (see list_community).
        """
        match scope:
            case Scope.MINE:
                return self._repository.list_by_owner(uid)
            case Scope.COMMUNITY:
                return self._repository.list_community()
            case Scope.OTHERS:
                return [r for r in self._repository.list_community() if r.uid != uid]
            case Scope.ALL:
                # The user's own favourites are in both lists: keep one copy of each.
                mine = self._repository.list_by_owner(uid)
                own_ids = {recipe.id for recipe in mine}
                community = [r for r in self._repository.list_community() if r.id not in own_ids]
                merged = mine + community
                merged.sort(key=lambda r: r.updated_at or _OLDEST, reverse=True)
                return merged
