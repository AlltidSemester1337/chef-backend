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
# A dash or asterisk is a bullet only before a space, so "-5 °C" and "**bold**" survive.
_BULLETS = re.compile(r"^(?:(?:[-*](?=\s|$)|•)\s*)+")
_QUERY = r"(\?[A-Za-z0-9_.~=&%-]*)?"


@dataclass(frozen=True)
class RecipePage:
    id: str
    title: str
    summary: str
    description: str
    image_url: str | None
    # "Prep 10 minutes, cook 25 minutes", or "" when neither is known.
    times: str
    difficulty: str
    servings: str
    # (quantity and unit, name); either may be "".
    ingredients: list[tuple[str, str]]
    steps: list[str]
    tips: list[str]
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
    summary = recipe.summary.strip()
    return RecipePage(
        id=recipe.id,
        title=recipe.title,
        summary=summary,
        description=short_summary(summary) or "A recipe from Chef.",
        image_url=safe_image_url(recipe.image_url, bucket),
        times=_times(recipe.prep_time, recipe.cooking_time),
        difficulty=_DIFFICULTY.get(recipe.difficulty or "", ""),
        servings=_servings(recipe.servings),
        ingredients=[_ingredient(i) for i in recipe.ingredients],
        steps=_steps(recipe.instructions),
        tips=_tips(recipe.tips_and_tricks),
        # None means unknown origin, which gets no label either way.
        ai_generated=recipe.ai_generated is True,
    )


def _times(prep: str, cooking: str) -> str:
    """One line, as the app's formatPrepCookTime writes it."""
    prep, cooking = prep.strip(), cooking.strip()
    if prep and cooking:
        return f"Prep {prep}, cook {cooking}"
    if prep:
        return f"Prep {prep}"
    return f"Cook {cooking}" if cooking else ""


def _servings(servings: str) -> str:
    """Stored as "4" or as "4 servings"; the latter needs no label."""
    servings = servings.strip()
    if not servings or "serving" in servings.lower():
        return servings
    return f"Servings: {servings}"


def _ingredient(ingredient: Ingredient) -> tuple[str, str]:
    amount = (ingredient.quantity.strip(), ingredient.unit.strip())
    return " ".join(part for part in amount if part), ingredient.name.strip()


def _tips(text: str) -> list[str]:
    """One entry per tip, without bullet characters. Follows the app's parseTips.

    A bullet starts a tip and a line without one continues it. Unlike the app, repeated
    bullets ("- - ") are all removed, and text with no bullets at all has a tip per line.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    bulleted = any(_BULLETS.match(line) for line in lines)
    tips: list[str] = []
    continues = False
    for line in lines:
        content = _BULLETS.sub("", line)
        if not content:
            continues = False
        elif continues and content == line:
            tips[-1] += f" {content}"
        else:
            tips.append(content)
            continues = bulleted
    return tips


def _steps(instructions: list[str]) -> list[str]:
    steps = [step.strip() for step in instructions if step.strip()]
    # The list is numbered by the page: drop numbers that every step already carries.
    if steps and all(_STEP_NUMBER.match(step) for step in steps):
        return [_STEP_NUMBER.sub("", step) for step in steps]
    return steps
