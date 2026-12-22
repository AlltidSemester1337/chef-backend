# The Firestore client is only partially typed; results are annotated where they land.
# pyright: reportUnknownMemberType=false
"""Finding recipes by meaning: embeddings from Vertex AI, ranked in memory.

Keyword search needs every word to occur in the recipe. This finds the recipes
closest in meaning to a free description ("something warming with chickpeas"), the
retrieval half of RAG: the client's model reads the hits and writes the answer.
RecipeFinder.search is hybrid: keyword matches and the closest recipes, merged, so a
client needs one search tool, not a choice between two.

Each recipe is embedded once, from the text in `recipe_text`, and the vector is kept
in Firestore (recipe_embeddings/{recipeId}) with a hash of that text and the model.
A recipe edited in the app hashes differently and is embedded again on its next
search, so nothing has to run when recipes change. The embeddings are derived data
that only the backend reads; no security rule lets a client reach them.

The candidates come from RecipeService.candidates, already filtered by access, so a
similarity search never shows a recipe that search_recipes would not.
"""

import hashlib
import logging
import math
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from typing import Any, Protocol, cast

import httpx
from google import genai
from google.api_core.exceptions import GoogleAPIError
from google.auth.exceptions import GoogleAuthError
from google.cloud import firestore
from google.cloud.firestore_v1 import DocumentSnapshot
from google.cloud.firestore_v1.vector import Vector
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

from chef_backend.ai.client import UpstreamError
from chef_backend.ai.dependencies import get_firestore_client
from chef_backend.config import get_settings
from chef_backend.recipes.models import Recipe
from chef_backend.recipes.repository import FirestoreRecipeRepository
from chef_backend.recipes.search import search_recipes
from chef_backend.recipes.service import RecipeService, Scope

logger = logging.getLogger(__name__)

EMBEDDINGS_COLLECTION = "recipe_embeddings"
# Well under the model's 2048-token input limit, and plenty for the fields used.
MAX_RECIPE_TEXT_CHARS = 4_000
# Recipes embedded during one search at most. A beta user has tens of recipes; the
# cap only bounds the first search after a large import (the rest follow next time).
MAX_NEW_EMBEDDINGS_PER_SEARCH = 200
# Parallel Vertex requests when each request carries few texts.
MAX_PARALLEL_REQUESTS = 8
# Per Vertex request. Short, since a search falls back to its keyword matches.
EMBEDDING_TIMEOUT_SECONDS = 10
# Reciprocal rank fusion: the usual constant, so that no single list's top hits decide
# the merged order alone.
RRF_K = 60


class EmbeddingTask(StrEnum):
    """Vertex task types: documents and queries are embedded differently for retrieval."""

    DOCUMENT = "RETRIEVAL_DOCUMENT"
    QUERY = "RETRIEVAL_QUERY"


class Embedder(Protocol):
    @property
    def key(self) -> str:
        """Identifies the model and its settings; part of every stored hash."""
        ...

    def embed(self, texts: Sequence[str], task: EmbeddingTask) -> list[list[float]]:
        """One unit-length vector per text, in order, or raise UpstreamError."""
        ...


class StoredEmbedding(BaseModel):
    content_hash: str
    vector: list[float]


class EmbeddingStore(Protocol):
    def get_many(self, recipe_ids: Sequence[str]) -> dict[str, StoredEmbedding]:
        """The stored embeddings of these recipes; missing ones are left out."""
        ...

    def put_many(self, embeddings: dict[str, StoredEmbedding]) -> None: ...


@dataclass(frozen=True)
class ScoredRecipe:
    recipe: Recipe
    # Cosine similarity, -1 to 1; higher is closer. Only comparable within one search.
    score: float


def recipe_text(recipe: Recipe) -> str:
    """What a recipe is embedded from: what it is and what goes in it, not the steps."""
    parts = [recipe.title, recipe.summary]
    if recipe.tags:
        parts.append("Tags: " + ", ".join(recipe.tags))
    if recipe.ingredients:
        parts.append("Ingredients: " + ", ".join(i.name for i in recipe.ingredients))
    return "\n".join(part for part in parts if part)[:MAX_RECIPE_TEXT_CHARS]


def content_hash(embedder_key: str, text: str) -> str:
    return hashlib.sha256(f"{embedder_key}\n{text}".encode()).hexdigest()


def normalized(vector: Sequence[float]) -> list[float]:
    length = math.sqrt(sum(x * x for x in vector))
    if length == 0:
        raise UpstreamError("the model returned a zero vector")
    return [x / length for x in vector]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def reciprocal_rank_fusion(rankings: Sequence[Sequence[Recipe]], k: int = RRF_K) -> list[Recipe]:
    """One ranking from several: each recipe scores 1 / (k + rank) in every list it is in.

    Only ranks count, not the lists' own scores, which are not comparable (a keyword
    match has none). A recipe in several lists rises; ties keep the first list's order.
    """
    scores: dict[str, float] = {}
    recipes: dict[str, Recipe] = {}
    for ranking in rankings:
        for rank, recipe in enumerate(ranking, start=1):
            scores[recipe.id] = scores.get(recipe.id, 0.0) + 1 / (k + rank)
            recipes.setdefault(recipe.id, recipe)
    return sorted(recipes.values(), key=lambda recipe: scores[recipe.id], reverse=True)


class RecipeFinder:
    def __init__(
        self,
        service: RecipeService,
        embedder: Embedder,
        store: EmbeddingStore,
        max_new_embeddings: int = MAX_NEW_EMBEDDINGS_PER_SEARCH,
    ) -> None:
        self._service = service
        self._embedder = embedder
        self._store = store
        self._max_new = max_new_embeddings

    def search(self, uid: str, query: str, scope: Scope, limit: int) -> list[Recipe]:
        """Hybrid search: keyword matches and the closest recipes, merged, best first.

        Keyword matches rank high, since they are also close in meaning. The rest
        follow by closeness, so a full page is returned even when nothing is really
        close: the caller judges the hits. A blank query lists the newest recipes. If
        Vertex AI fails, the keyword matches alone are returned, so search still works.
        """
        query = query.strip()
        if limit < 1:
            return []
        candidates = self._service.candidates(uid, scope)
        if not query:
            return candidates[:limit]
        keyword = search_recipes(candidates, query, len(candidates))
        try:
            semantic = [hit.recipe for hit in self._rank(query, candidates)]
        except UpstreamError:
            logger.warning("Similarity search unavailable, keyword matches only", exc_info=True)
            return keyword[:limit]
        return reciprocal_rank_fusion([keyword, semantic])[:limit]

    def find(self, uid: str, query: str, scope: Scope, limit: int) -> list[ScoredRecipe]:
        """The visible recipes in `scope` closest in meaning to `query`, best first.

        Raises UpstreamError if Vertex AI fails.
        """
        query = query.strip()
        if not query or limit < 1:
            return []
        return self._rank(query, self._service.candidates(uid, scope))[:limit]

    def _rank(self, query: str, candidates: Sequence[Recipe]) -> list[ScoredRecipe]:
        """Every candidate with an embedding, closest to the (non-blank) query first."""
        if not candidates:
            return []
        vectors = self._recipe_vectors(candidates)
        [query_vector] = self._embedder.embed([query], EmbeddingTask.QUERY)
        scored = [
            ScoredRecipe(recipe, dot(query_vector, vectors[recipe.id]))
            for recipe in candidates
            if recipe.id in vectors
        ]
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored

    def _recipe_vectors(self, recipes: Sequence[Recipe]) -> dict[str, list[float]]:
        """A vector per recipe: stored ones if still current, new ones otherwise."""
        texts = {recipe.id: recipe_text(recipe) for recipe in recipes}
        hashes = {rid: content_hash(self._embedder.key, text) for rid, text in texts.items()}
        stored = self._store.get_many(list(texts))
        vectors = {
            rid: found.vector
            for rid, found in stored.items()
            if rid in hashes and found.content_hash == hashes[rid]
        }

        stale = [rid for rid in texts if rid not in vectors]
        if len(stale) > self._max_new:
            logger.warning("Embedding %d of %d new recipes", self._max_new, len(stale))
            stale = stale[: self._max_new]
        if stale:
            new = self._embedder.embed([texts[rid] for rid in stale], EmbeddingTask.DOCUMENT)
            fresh = {
                rid: StoredEmbedding(content_hash=hashes[rid], vector=vector)
                for rid, vector in zip(stale, new, strict=True)
            }
            try:
                self._store.put_many(fresh)
            except GoogleAPIError:
                # Only a cache: this search has its vectors, the next one embeds them again.
                logger.exception("Could not store %d recipe embeddings", len(fresh))
            vectors.update({rid: found.vector for rid, found in fresh.items()})
        return vectors


# --- Vertex AI --------------------------------------------------------------------------


class VertexEmbedder:
    def __init__(self, client: genai.Client, model: str, dimensions: int, batch_size: int) -> None:
        self._client = client
        self._model = model
        self._dimensions = dimensions
        self._batch_size = max(batch_size, 1)

    @property
    def key(self) -> str:
        return f"{self._model}/{self._dimensions}"

    def embed(self, texts: Sequence[str], task: EmbeddingTask) -> list[list[float]]:
        batches = [
            list(texts[i : i + self._batch_size]) for i in range(0, len(texts), self._batch_size)
        ]
        if len(batches) == 1:
            return self._embed_batch(batches[0], task)
        with ThreadPoolExecutor(max_workers=MAX_PARALLEL_REQUESTS) as pool:
            results = pool.map(self._embed_batch, batches, [task] * len(batches))
            return [vector for batch in results for vector in batch]

    def _embed_batch(self, texts: list[str], task: EmbeddingTask) -> list[list[float]]:
        try:
            response = self._client.models.embed_content(
                model=self._model,
                contents=cast(Any, texts),
                config=types.EmbedContentConfig(
                    task_type=task.value,
                    output_dimensionality=self._dimensions,
                    auto_truncate=True,
                ),
            )
        except genai_errors.APIError as error:
            raise UpstreamError(f"embedding request failed: HTTP {error.code}") from error
        except (httpx.HTTPError, GoogleAuthError) as error:  # timeout, network or credentials
            raise UpstreamError(f"embedding request failed: {type(error).__name__}") from error
        embeddings = response.embeddings or []
        if len(embeddings) != len(texts) or any(not e.values for e in embeddings):
            raise UpstreamError("the model returned the wrong number of embeddings")
        # Only the full 3072-dimension output is unit length; shortened ones are not.
        return [normalized(e.values or []) for e in embeddings]


# --- Firestore --------------------------------------------------------------------------


class FirestoreEmbeddingStore:
    """recipe_embeddings/{recipeId}, with the vectors also kept in memory per instance."""

    def __init__(self, client: firestore.Client, max_cached: int = 5_000) -> None:
        self._client = client
        self._cache: dict[str, StoredEmbedding] = {}
        self._max_cached = max_cached

    def get_many(self, recipe_ids: Sequence[str]) -> dict[str, StoredEmbedding]:
        found = {rid: self._cache[rid] for rid in recipe_ids if rid in self._cache}
        missing = [rid for rid in recipe_ids if rid not in found]
        if missing:
            collection = self._client.collection(EMBEDDINGS_COLLECTION)
            snapshots = cast(
                Iterable[DocumentSnapshot],
                self._client.get_all([collection.document(rid) for rid in missing]),
            )
            for snapshot in snapshots:
                data = snapshot.to_dict() if snapshot.exists else None
                if data:
                    found[snapshot.id] = StoredEmbedding(
                        content_hash=data["contentHash"], vector=list(data["vector"])
                    )
            self._remember(found)
        return found

    def put_many(self, embeddings: dict[str, StoredEmbedding]) -> None:
        collection = self._client.collection(EMBEDDINGS_COLLECTION)
        batch = self._client.batch()
        for rid, embedding in embeddings.items():
            batch.set(
                collection.document(rid),
                {
                    "contentHash": embedding.content_hash,
                    # A plain list would get an index entry per number, 768 per recipe.
                    "vector": Vector(embedding.vector),
                    "updatedAt": firestore.SERVER_TIMESTAMP,
                },
            )
        batch.commit()
        self._remember(embeddings)

    def _remember(self, embeddings: dict[str, StoredEmbedding]) -> None:
        if len(self._cache) + len(embeddings) > self._max_cached:
            self._cache.clear()
        self._cache.update(embeddings)


@lru_cache
def get_embedder() -> Embedder:
    settings = get_settings()
    if not settings.gcp_project_id:
        raise RuntimeError("CHEF_GCP_PROJECT_ID must be set")
    # Vertex AI with ADC: the Cloud Run service account needs roles/aiplatform.user.
    client = genai.Client(
        vertexai=True,
        project=settings.gcp_project_id,
        location=settings.embedding_location,
        http_options=types.HttpOptions(timeout=EMBEDDING_TIMEOUT_SECONDS * 1000),  # in ms
    )
    return VertexEmbedder(
        client,
        settings.embedding_model,
        settings.embedding_dimensions,
        settings.embedding_batch_size,
    )


@lru_cache
def get_embedding_store() -> EmbeddingStore:
    return FirestoreEmbeddingStore(get_firestore_client())


@lru_cache
def get_recipe_finder() -> RecipeFinder:
    """Tests replace this through app.dependency_overrides."""
    service = RecipeService(FirestoreRecipeRepository(get_firestore_client()))
    return RecipeFinder(service, get_embedder(), get_embedding_store())
