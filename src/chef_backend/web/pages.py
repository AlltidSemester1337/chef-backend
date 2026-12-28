"""What the public pages show of a recipe, and nothing else.

The fields are picked one by one, so the owner's uid or a field added to the
documents later cannot reach the HTML.
"""

import re
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

from chef_backend.recipes.models import Ingredient, Recipe
from chef_backend.recipes.views import short_summary

_DIFFICULTY = {"EASY": "Easy", "MEDIUM": "Medium", "HARD": "Hard"}
_STEP_NUMBER = re.compile(r"^\s*\d{1,2}[.)]\s+")
_QUERY = r"(\?[A-Za-z0-9_.~=&%-]*)?"


@dataclass(frozen=True)
class RecipePage:
    id: str
    title: str
    summary: str
    description: str
    image_url: str | None
    facts: list[tuple[str, str]]
    ingredients: list[str]
    steps: list[str]
    tips: str
    ai_generated: bool


def image_url_prefixes(bucket: str | None) -> tuple[str, ...]:
    """The only places images are loaded from: both URL forms of the project's bucket."""
    if not bucket:
        return ()
    return (
        f"https://firebasestorage.googleapis.com/v0/b/{bucket}/o/",
        f"https://storage.googleapis.com/{bucket}/",
    )


def safe_image_url(url: str | None, bucket: str | None) -> str | None:
    """The URL if it points at an object in our bucket, else None."""
    if not url:
        return None
    for prefix in image_url_prefixes(bucket):
        if re.fullmatch(re.escape(prefix) + r"[A-Za-z0-9_.~/%-]+" + _QUERY, url):
            # Browsers resolve dot segments, which would leave the bucket.
            segments = unquote(urlsplit(url).path).split("/")
            return None if ".." in segments or "." in segments else url
    return None


def recipe_page(recipe: Recipe, bucket: str | None) -> RecipePage:
    facts = [
        ("Servings", recipe.servings),
        ("Prep time", recipe.prep_time),
        ("Cooking time", recipe.cooking_time),
        ("Difficulty", _DIFFICULTY.get(recipe.difficulty or "", "")),
    ]
    summary = recipe.summary.strip()
    return RecipePage(
        id=recipe.id,
        title=recipe.title,
        summary=summary,
        description=short_summary(summary) or "A recipe from Chef.",
        image_url=safe_image_url(recipe.image_url, bucket),
        facts=[(label, value.strip()) for label, value in facts if value.strip()],
        ingredients=[_ingredient_line(i) for i in recipe.ingredients],
        steps=_steps(recipe.instructions),
        tips=recipe.tips_and_tricks.strip(),
        # None means unknown origin, which gets no label either way.
        ai_generated=recipe.ai_generated is True,
    )


def _ingredient_line(ingredient: Ingredient) -> str:
    parts = (ingredient.quantity, ingredient.unit, ingredient.name)
    return " ".join(part.strip() for part in parts if part.strip())


def _steps(instructions: list[str]) -> list[str]:
    steps = [step.strip() for step in instructions if step.strip()]
    # The list is numbered by the page: drop numbers that every step already carries.
    if steps and all(_STEP_NUMBER.match(step) for step in steps):
        return [_STEP_NUMBER.sub("", step) for step in steps]
    return steps
