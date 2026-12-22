"""Fakes for similarity search: a word-overlap embedder and an in-memory store.

FakeEmbedder turns each word into a fixed direction, so texts that share words are
close and texts that share none are orthogonal. That is enough to test ranking and
caching without Vertex AI; real meaning ("warming" ~ "soup") is what the tool
evaluations are for.
"""

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from chef_backend.recipes.repository import RecipeRepository
from chef_backend.recipes.service import RecipeService
from chef_backend.recipes.similarity import (
    EmbeddingTask,
    RecipeFinder,
    StoredEmbedding,
    normalized,
)

DIMENSIONS = 256


def _bucket(word: str) -> int:
    return int.from_bytes(hashlib.sha256(word.encode()).digest()[:4]) % DIMENSIONS


@dataclass
class FakeEmbedder:
    key: str = "fake-model/256"
    # Every call, for checking what was embedded and how often.
    calls: list[tuple[EmbeddingTask, list[str]]] = field(
        default_factory=list[tuple[EmbeddingTask, list[str]]]
    )
    # Raised by every call when set, e.g. UpstreamError for Vertex AI being down.
    error: Exception | None = None

    def embed(self, texts: Sequence[str], task: EmbeddingTask) -> list[list[float]]:
        self.calls.append((task, list(texts)))
        if self.error is not None:
            raise self.error
        return [self._vector(text) for text in texts]

    def documents_embedded(self) -> list[str]:
        return [
            text for task, texts in self.calls if task is EmbeddingTask.DOCUMENT for text in texts
        ]

    @staticmethod
    def _vector(text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        for word in re.findall(r"[a-z]+", text.casefold()):
            vector[_bucket(word)] += 1.0
        # A constant component keeps a text without words from being a zero vector.
        vector[0] += 0.01
        return normalized(vector)


@dataclass
class InMemoryEmbeddingStore:
    embeddings: dict[str, StoredEmbedding] = field(default_factory=dict[str, StoredEmbedding])

    def get_many(self, recipe_ids: Sequence[str]) -> dict[str, StoredEmbedding]:
        return {rid: self.embeddings[rid] for rid in recipe_ids if rid in self.embeddings}

    def put_many(self, embeddings: dict[str, StoredEmbedding]) -> None:
        self.embeddings.update(embeddings)


def fake_recipe_finder(repository: RecipeRepository) -> RecipeFinder:
    """For overriding get_recipe_finder in tests that do not look inside the fakes."""
    return RecipeFinder(RecipeService(repository), FakeEmbedder(), InMemoryEmbeddingStore())
