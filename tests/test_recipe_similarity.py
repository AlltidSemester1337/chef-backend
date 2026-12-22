"""Spec for similarity search (RecipeFinder) and the Vertex AI embedder.

RecipeFinder ranks the recipes a user may see by how close they are to a free
description. Recipes are embedded once and stored with a hash of their text, so a
second search only embeds the query, and an edited recipe is embedded again.
RecipeFinder.search is the hybrid: keyword matches and the closest recipes, merged.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
from google.api_core.exceptions import ServiceUnavailable
from google.auth.exceptions import RefreshError
from google.genai import errors as genai_errors
from google.genai import types
from mcp_support import ME, OTHER, FakeRecipeRepository
from similarity_support import FakeEmbedder, InMemoryEmbeddingStore

from chef_backend.ai.client import UpstreamError
from chef_backend.recipes.models import Recipe
from chef_backend.recipes.service import RecipeService, Scope
from chef_backend.recipes.similarity import (
    MAX_RECIPE_TEXT_CHARS,
    EmbeddingTask,
    RecipeFinder,
    VertexEmbedder,
    recipe_text,
    reciprocal_rank_fusion,
)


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
def repository() -> FakeRecipeRepository:
    return FakeRecipeRepository(
        recipes=[
            recipe("curry", ME, "Chickpea curry", ["chickpeas", "coconut milk", "onion"]),
            recipe("cake", ME, "Chocolate cake", ["chocolate", "flour", "sugar"]),
            recipe("salad", OTHER, "Chickpea salad", ["chickpeas", "cucumber"], shared=True),
            recipe("secret", OTHER, "Secret chickpea curry", ["chickpeas", "coconut milk"]),
        ]
    )


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def store() -> InMemoryEmbeddingStore:
    return InMemoryEmbeddingStore()


@pytest.fixture
def finder(
    repository: FakeRecipeRepository, embedder: FakeEmbedder, store: InMemoryEmbeddingStore
) -> RecipeFinder:
    return RecipeFinder(RecipeService(repository), embedder, store)


def ids(hits: Sequence[Any]) -> list[str]:
    return [hit.recipe.id for hit in hits]


# --- Ranking ------------------------------------------------------------------------------


def test_the_closest_recipes_come_first(finder: RecipeFinder) -> None:
    hits = finder.find(ME, "curry with chickpeas and coconut milk", Scope.ALL, limit=10)

    assert ids(hits)[0] == "curry"
    assert ids(hits)[-1] == "cake"
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)


def test_at_most_limit_recipes_are_returned(finder: RecipeFinder) -> None:
    assert ids(finder.find(ME, "chickpeas and coconut", Scope.ALL, limit=1)) == ["curry"]


@pytest.mark.parametrize(
    ("scope", "expected"),
    [
        (Scope.MINE, {"curry", "cake"}),
        (Scope.OTHERS, {"salad"}),
        (Scope.ALL, {"curry", "cake", "salad"}),
    ],
)
def test_only_visible_recipes_in_the_scope_are_ranked(
    finder: RecipeFinder, scope: Scope, expected: set[str]
) -> None:
    # "secret" matches best of all but is another user's private recipe.
    hits = finder.find(ME, "secret chickpea curry coconut milk", scope, limit=10)

    assert set(ids(hits)) == expected


@pytest.mark.parametrize("query", ["", "   "])
def test_a_blank_query_finds_nothing_and_calls_no_model(
    finder: RecipeFinder, embedder: FakeEmbedder, query: str
) -> None:
    assert finder.find(ME, query, Scope.ALL, limit=10) == []
    assert embedder.calls == []


# --- Hybrid search ---------------------------------------------------------------------


def recipe_ids(recipes: Sequence[Recipe]) -> list[str]:
    return [r.id for r in recipes]


def test_a_description_no_recipe_contains_word_for_word_still_finds_the_closest(
    finder: RecipeFinder, repository: FakeRecipeRepository
) -> None:
    query = "a dish with chickpeas and coconut milk"
    assert RecipeService(repository).search(ME, query, Scope.ALL, limit=10) == []

    assert recipe_ids(finder.search(ME, query, Scope.ALL, limit=10))[0] == "curry"


def test_keyword_matches_rank_above_loose_neighbours(finder: RecipeFinder) -> None:
    # "choc" is part of a word in the cake, which the embedder cannot know.
    assert recipe_ids(finder.search(ME, "choc", Scope.ALL, limit=10))[0] == "cake"


def test_a_full_page_comes_back_even_when_nothing_is_close(finder: RecipeFinder) -> None:
    assert len(finder.search(ME, "sushi", Scope.ALL, limit=2)) == 2


def test_hybrid_search_keeps_to_the_visible_recipes_in_the_scope(finder: RecipeFinder) -> None:
    hits = finder.search(ME, "secret chickpea curry coconut milk", Scope.OTHERS, limit=10)

    assert recipe_ids(hits) == ["salad"]


@pytest.mark.parametrize("query", ["", "   "])
def test_a_blank_hybrid_query_lists_the_newest_without_a_model(
    finder: RecipeFinder, embedder: FakeEmbedder, repository: FakeRecipeRepository, query: str
) -> None:
    newest = RecipeService(repository).search(ME, "", Scope.ALL, limit=2)

    assert finder.search(ME, query, Scope.ALL, limit=2) == newest
    assert embedder.calls == []


def test_without_vertex_the_keyword_matches_are_returned(
    finder: RecipeFinder, embedder: FakeEmbedder, repository: FakeRecipeRepository
) -> None:
    embedder.error = UpstreamError("embedding request failed: HTTP 503")
    keyword = RecipeService(repository).search(ME, "chickpeas", Scope.ALL, limit=10)

    assert finder.search(ME, "chickpeas", Scope.ALL, limit=10) == keyword


def test_a_limit_below_one_finds_nothing(finder: RecipeFinder) -> None:
    assert finder.search(ME, "curry", Scope.ALL, limit=0) == []


def test_recipes_in_both_rankings_rise_and_ties_keep_the_first_order() -> None:
    a, b, c = (recipe(rid, ME, rid, []) for rid in "abc")

    assert recipe_ids(reciprocal_rank_fusion([[a, b], [c, b]])) == ["b", "a", "c"]


# --- Stored embeddings --------------------------------------------------------------------


def test_recipes_are_embedded_once_and_then_reused(
    finder: RecipeFinder, embedder: FakeEmbedder
) -> None:
    finder.find(ME, "chickpeas", Scope.ALL, limit=10)
    first = len(embedder.documents_embedded())
    finder.find(ME, "chocolate", Scope.ALL, limit=10)

    assert first == 3  # the visible recipes, never "secret"
    assert len(embedder.documents_embedded()) == first
    assert embedder.calls[-1][0] is EmbeddingTask.QUERY


def test_an_edited_recipe_is_embedded_again(
    finder: RecipeFinder, embedder: FakeEmbedder, repository: FakeRecipeRepository
) -> None:
    finder.find(ME, "chickpeas", Scope.ALL, limit=10)
    embedder.calls.clear()
    repository.recipes[1] = recipe("cake", ME, "Carrot cake", ["carrot", "flour"])

    hits = finder.find(ME, "carrot", Scope.ALL, limit=1)

    assert embedder.documents_embedded() == [recipe_text(repository.recipes[1])]
    assert ids(hits) == ["cake"]


def test_a_different_model_embeds_everything_again(
    repository: FakeRecipeRepository, store: InMemoryEmbeddingStore
) -> None:
    RecipeFinder(RecipeService(repository), FakeEmbedder(), store).find(
        ME, "chickpeas", Scope.ALL, limit=10
    )
    other_model = FakeEmbedder(key="other-model/256")

    RecipeFinder(RecipeService(repository), other_model, store).find(
        ME, "chickpeas", Scope.ALL, limit=10
    )

    assert len(other_model.documents_embedded()) == 3


def test_new_embeddings_per_search_are_capped(
    repository: FakeRecipeRepository, embedder: FakeEmbedder, store: InMemoryEmbeddingStore
) -> None:
    finder = RecipeFinder(RecipeService(repository), embedder, store, max_new_embeddings=2)

    assert len(finder.find(ME, "chickpeas", Scope.ALL, limit=10)) == 2
    assert len(finder.find(ME, "chickpeas", Scope.ALL, limit=10)) == 3  # the rest, next time
    assert len(embedder.documents_embedded()) == 3


def test_a_search_works_when_its_new_embeddings_cannot_be_stored(
    finder: RecipeFinder, store: InMemoryEmbeddingStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(_: object) -> None:
        raise ServiceUnavailable("try later")

    monkeypatch.setattr(store, "put_many", unavailable)

    assert ids(finder.find(ME, "chickpeas and coconut", Scope.ALL, limit=1)) == ["curry"]


# --- What a recipe is embedded from -------------------------------------------------------


def test_the_embedded_text_describes_the_dish_not_the_steps() -> None:
    dish = Recipe.model_validate(
        {
            "id": "r",
            "title": "Chana masala",
            "summary": "A warming chickpea stew.",
            "tags": ["vegetarian", "indian"],
            "ingredients": [{"name": "chickpeas"}, {"name": "tomato"}],
            "instructions": ["Fry the onion until golden."],
        }
    )

    text = recipe_text(dish)

    for part in ["Chana masala", "A warming chickpea stew.", "vegetarian, indian", "chickpeas"]:
        assert part in text
    assert "golden" not in text


def test_the_embedded_text_is_bounded() -> None:
    long = recipe("r", ME, "Long", [f"ingredient {n}" for n in range(1000)])

    assert len(recipe_text(long)) == MAX_RECIPE_TEXT_CHARS


# --- VertexEmbedder -----------------------------------------------------------------------


@dataclass
class FakeModels:
    vectors: list[list[float]] | None = None
    error: Exception | None = None
    requests: list[tuple[str, list[str], types.EmbedContentConfig]] = field(
        default_factory=list[tuple[str, list[str], types.EmbedContentConfig]]
    )

    def embed_content(
        self, *, model: str, contents: list[str], config: types.EmbedContentConfig
    ) -> types.EmbedContentResponse:
        self.requests.append((model, contents, config))
        if self.error is not None:
            raise self.error
        vectors = [[3.0, 4.0] for _ in contents] if self.vectors is None else self.vectors
        return types.EmbedContentResponse(
            embeddings=[types.ContentEmbedding(values=v) for v in vectors]
        )


@dataclass
class FakeClient:
    models: FakeModels


def vertex(models: FakeModels, batch_size: int = 2) -> VertexEmbedder:
    client: Any = FakeClient(models)
    return VertexEmbedder(client, "gemini-embedding-001", 768, batch_size)


def test_vertex_requests_carry_the_task_and_dimensions() -> None:
    models = FakeModels()

    vertex(models).embed(["a"], EmbeddingTask.QUERY)

    [(model, contents, config)] = models.requests
    assert (model, contents) == ("gemini-embedding-001", ["a"])
    assert config.task_type == "RETRIEVAL_QUERY"
    assert config.output_dimensionality == 768


def test_vertex_texts_are_sent_in_batches_and_come_back_in_order() -> None:
    models = FakeModels()

    vectors = vertex(models, batch_size=2).embed(list("abcde"), EmbeddingTask.DOCUMENT)

    assert sorted(contents for _, contents, _ in models.requests) == [["a", "b"], ["c", "d"], ["e"]]
    assert len(vectors) == 5


def test_vertex_vectors_are_unit_length() -> None:
    [vector] = vertex(FakeModels()).embed(["a"], EmbeddingTask.QUERY)

    assert vector == pytest.approx([0.6, 0.8])


def test_the_embedder_key_names_the_model_and_dimensions() -> None:
    assert vertex(FakeModels()).key == "gemini-embedding-001/768"


@pytest.mark.parametrize(
    "models",
    [
        FakeModels(error=genai_errors.APIError(429, {"error": {"message": "quota"}})),
        FakeModels(error=httpx.ReadTimeout("timed out")),
        FakeModels(error=RefreshError("no credentials")),
        FakeModels(vectors=[]),  # fewer vectors than texts
        FakeModels(vectors=[[0.0, 0.0]]),
    ],
    ids=["api error", "timeout", "credentials", "missing vector", "zero vector"],
)
def test_vertex_failures_are_upstream_errors(models: FakeModels) -> None:
    with pytest.raises(UpstreamError):
        vertex(models).embed(["a"], EmbeddingTask.QUERY)
