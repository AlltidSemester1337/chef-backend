"""The public recipes: an allowlist in front of the repository, with a small cache."""

import logging
import time
from collections.abc import Callable

from chef_backend.recipes.models import Recipe
from chef_backend.recipes.repository import RecipeRepository
from chef_backend.recipes.service import is_recipe_id

logger = logging.getLogger(__name__)

# The start page reads every listed recipe, so the list has to stay short.
MAX_PUBLIC_RECIPES = 12
CACHE_SECONDS = 300.0


def parse_recipe_ids(value: str) -> tuple[str, ...]:
    """The usable ids of a comma-separated list, in order and without duplicates."""
    ids: dict[str, None] = {}
    for item in value.split(","):
        recipe_id = item.strip()
        if not recipe_id:
            continue
        if not is_recipe_id(recipe_id):
            logger.warning("Ignoring a malformed id in the public recipe list")
            continue
        ids[recipe_id] = None
    if len(ids) > MAX_PUBLIC_RECIPES:
        logger.warning("Only the first %d public recipes are shown", MAX_PUBLIC_RECIPES)
    return tuple(ids)[:MAX_PUBLIC_RECIPES]


class PublicCatalog:
    def __init__(
        self,
        recipe_ids: tuple[str, ...],
        repository: Callable[[], RecipeRepository],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.recipe_ids = recipe_ids
        self._allowed = frozenset(recipe_ids)
        self._repository = repository
        self._clock = clock
        # Missing recipes are cached too. Bounded by the allowlist.
        self._cache: dict[str, tuple[float, Recipe | None]] = {}

    def get(self, recipe_id: str) -> Recipe | None:
        """A listed recipe, or None. An unlisted id is never read from the database.

        A failed read raises and is not cached.
        """
        if recipe_id not in self._allowed:
            return None
        cached = self._cache.get(recipe_id)
        if cached is not None and self._clock() < cached[0]:
            return cached[1]
        recipe = self._repository().get(recipe_id)
        self._cache[recipe_id] = (self._clock() + CACHE_SECONDS, recipe)
        return recipe
