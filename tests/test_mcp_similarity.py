"""Spec for how the MCP tool search_recipes ranks its hits (hybrid search).

Keyword matches and the recipes closest in meaning are merged, best match first
(RecipeFinder.search):
- looser hits fill up the list to `limit`, so a hit need not contain the query
- only recipes in `scope` that the user may see are ranked, never another user's
  private recipe
- if the embedding model fails, the keyword matches alone are returned, no tool error

The embedder is a fake that compares words, not meaning (similarity_support.py). The
tool's arguments and output are covered by test_mcp_tools.py, the merging itself by
test_recipe_similarity.py.
"""

from collections.abc import Iterator, Sequence
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp_support import (
    BASE_URL,
    ME,
    OTHER,
    FakeMcpTokenVerifier,
    FakeRecipeRepository,
    McpClient,
)
from similarity_support import FakeEmbedder, InMemoryEmbeddingStore

from chef_backend.ai.client import UpstreamError
from chef_backend.main import create_app
from chef_backend.mcp_server.auth import get_mcp_token_verifier
from chef_backend.recipes.models import Recipe
from chef_backend.recipes.routes import get_recipe_service
from chef_backend.recipes.service import RecipeService
from chef_backend.recipes.similarity import RecipeFinder, get_recipe_finder

SEARCH_TOOL_NAME = "search_recipes"


def recipe(
    recipe_id: str,
    uid: str,
    title: str,
    ingredients: list[str],
    *,
    shared: bool = False,
    tags: list[str] | None = None,
) -> Recipe:
    return Recipe.model_validate(
        {
            "id": recipe_id,
            "uid": uid,
            "title": title,
            "tags": tags or [],
            "isFavourite": shared,
            "ingredients": [{"name": name} for name in ingredients],
            "instructions": ["Cook."],
        }
    )


@pytest.fixture
def verifier() -> FakeMcpTokenVerifier:
    return FakeMcpTokenVerifier()


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def store() -> InMemoryEmbeddingStore:
    return InMemoryEmbeddingStore()


@pytest.fixture
def mcp(
    verifier: FakeMcpTokenVerifier, embedder: FakeEmbedder, store: InMemoryEmbeddingStore
) -> Iterator[McpClient]:
    app = create_app()
    app.dependency_overrides[get_mcp_token_verifier] = lambda: verifier
    app.dependency_overrides[get_recipe_service] = lambda: RecipeService(FakeRecipeRepository())
    app.dependency_overrides[get_recipe_finder] = lambda: RecipeFinder(
        RecipeService(
            FakeRecipeRepository(
                recipes=[
                    recipe("curry", ME, "Chickpea curry", ["chickpeas", "coconut milk", "onion"]),
                    recipe("cake", ME, "Chocolate cake", ["chocolate", "flour", "sugar"]),
                    recipe(
                        "salad", OTHER, "Chickpea salad", ["chickpeas", "cucumber"], shared=True
                    ),
                    recipe("secret", OTHER, "Secret chickpea curry", ["chickpeas", "coconut milk"]),
                    recipe(
                        "chicken curry", ME, "Chicken curry", ["chicken", "coconut milk", "onion"]
                    ),
                ]
            )
        ),
        embedder,
        store,
    )
    with TestClient(app, base_url=BASE_URL) as http:
        yield McpClient(http, verifier.issue())


def ok(result: dict[str, Any]) -> Any:
    assert result["isError"] is False, result["content"]
    return result["structuredContent"]


def ids(hits: Sequence[Any]) -> list[str]:
    return [hit["id"] for hit in hits]


def test_search_ranking_sorts_results_in_expected_order(mcp: McpClient) -> None:
    actual_ids = ids(ok(mcp.call(SEARCH_TOOL_NAME, query="curry", scope="all", limit=5))["recipes"])
    expected_ids_ranked = ["chicken curry", "curry", "salad", "cake"]
    assert actual_ids == expected_ids_ranked


def test_search_limit_returns_expected_response_items(mcp: McpClient) -> None:
    actual_ids = ids(ok(mcp.call(SEARCH_TOOL_NAME, query="curry", scope="all", limit=3))["recipes"])
    expected_ids_ranked = ["chicken curry", "curry", "salad"]
    assert actual_ids == expected_ids_ranked


def test_search_scope_returns_expected_response_items(mcp: McpClient) -> None:
    actual_ids = ids(
        ok(mcp.call(SEARCH_TOOL_NAME, query="curry", scope="others", limit=3))["recipes"]
    )
    expected_ids_ranked = ["salad"]
    assert actual_ids == expected_ids_ranked


def test_search_embedding_error_returns_expected_keyword_matches(
    mcp: McpClient, embedder: FakeEmbedder
) -> None:
    embedder.error = UpstreamError("embedding request failed: HTTP 500")
    result = ok(mcp.call(SEARCH_TOOL_NAME, query="curry", scope="mine", limit=3))
    assert ids(result["recipes"]) == ["chicken curry", "curry"]
