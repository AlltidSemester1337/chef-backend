"""The MCP tools say which recipes are AI-generated (EU AI Act, article 50(2)).

aiGenerated and aiModel follow the stored document. Null means unknown, which a client
must be able to tell from false.
"""

from typing import Any

import pytest
from mcp_support import ME
from test_mcp_save_recipe import CHANA, World, world

from chef_backend.recipes.models import Recipe

__all__ = ["world"]  # the fixture, used by name below

VARIANT = {key: value for key, value in CHANA.items() if key != "tags"} | {"label": "For two"}


def ok(result: dict[str, Any]) -> Any:
    assert result["isError"] is False, result["content"]
    return result["structuredContent"]


def origin(recipe: dict[str, Any]) -> tuple[bool | None, str | None]:
    # Indexing, not get(): an unknown origin is sent as null, not left out.
    return recipe["aiGenerated"], recipe["aiModel"]


def test_saved_recipes_and_variants_are_marked(world: World) -> None:
    writer = world.writer()

    assert origin(ok(writer.call("save_recipe", **CHANA))["recipe"]) == (True, None)
    variant = ok(writer.call("save_recipe_variant", recipe_id="mine", **VARIANT))
    assert origin(variant) == (True, None)


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ({"aiGenerated": True, "aiModel": "vendor/some-model"}, (True, "vendor/some-model")),
        ({"aiGenerated": False}, (False, None)),
        ({}, (None, None)),
    ],
    ids=["ai-generated", "not ai-generated", "unknown"],
)
def test_search_hits_and_full_recipes_show_the_stored_origin(
    world: World, stored: dict[str, Any], expected: tuple[bool | None, str | None]
) -> None:
    world.repository.recipes = [
        Recipe.model_validate({"id": "soup", "uid": ME, "title": "Soup", **stored})
    ]
    reader = world.client()

    [hit] = ok(reader.call("search_recipes", query="soup"))["recipes"]
    assert origin(hit) == expected
    assert origin(ok(reader.call("get_recipe", recipe_id="soup"))) == expected


def test_listed_variants_show_their_origin(world: World) -> None:
    writer = world.writer()
    ok(writer.call("save_recipe_variant", recipe_id="mine", **VARIANT))

    variants = ok(writer.call("list_recipe_variants", recipe_id="mine"))["variants"]
    assert {v["label"]: origin(v) for v in variants} == {
        "Mild": (None, None),
        "For two": (True, None),
    }
