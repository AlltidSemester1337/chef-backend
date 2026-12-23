"""Harness for the tool evaluations (test_tool_evals.py): Claude against the real MCP server.

The server runs in-process with synthetic recipes and fakes for saving, exactly as
in the MCP tests, so nothing reaches Firestore and nothing is really saved.
Similarity search uses the word-overlap FakeEmbedder, not Vertex AI, so cases
that depend on real meaning (no shared words) can fail here and still work live. Only
the model is real: each case sends one user message to the Anthropic API with the
server's own tools and instructions, runs every tool call against the server, and
records what happened in a Transcript for the case to check.

Costs money (API calls), so the evaluations only run when asked: see
test_tool_evals.py.
"""

import json
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import cache
from typing import Any, cast

from anthropic import Anthropic
from anthropic.types import (
    MessageParam,
    ThinkingConfigParam,
    ToolParam,
    ToolResultBlockParam,
    Usage,
)
from fastapi.testclient import TestClient
from mcp_support import (
    BASE_URL,
    ME,
    OTHER,
    T0,
    FakeMcpTokenVerifier,
    FakeRecipeRepository,
    McpClient,
)
from similarity_support import FakeEmbedder, InMemoryEmbeddingStore
from test_mcp_save_recipe import RepositoryBackedStore
from test_recipe_saving import FakeBudget, FakeGenerator, FakeImageStore

from chef_backend.ai.dependencies import get_today
from chef_backend.main import create_app
from chef_backend.mcp_server.auth import (
    RECIPES_READ_SCOPE,
    RECIPES_WRITE_SCOPE,
    get_mcp_token_verifier,
)
from chef_backend.recipes.models import Recipe
from chef_backend.recipes.routes import get_recipe_service
from chef_backend.recipes.saving import RecipeSaver, SaveLimits, get_recipe_saver
from chef_backend.recipes.service import RecipeService
from chef_backend.recipes.similarity import RecipeFinder, get_recipe_finder

MODEL = os.environ.get("TOOL_EVAL_MODEL", "claude-haiku-5-5")
# The model is not deterministic: each case runs this many times, and most must pass.
RUNS = int(os.environ.get("TOOL_EVAL_RUNS", "3"))
MAX_TURNS = 8
# Room for the model's thinking as well as its answer.
MAX_TOKENS = 16_000
# Adaptive thinking, with a readable summary instead of the default empty text: the
# summary is what explains a failing case ("why did it pick search_recipes?"). Thinking
# is billed the same whether or not it is shown.
THINKING: ThinkingConfigParam = {"type": "adaptive", "display": "summarized"}
TODAY = date(2026, 11, 8)


# --- The synthetic recipes the model can find -------------------------------------------


def _recipe(
    recipe_id: str,
    uid: str,
    title: str,
    tags: list[str],
    ingredients: list[str],
    *,
    shared: bool = False,
    day: int = 0,
) -> Recipe:
    return Recipe.model_validate(
        {
            "id": recipe_id,
            "uid": uid,
            "title": title,
            "summary": f"{title}, a {' '.join(tags[:2])} dish.",
            "servings": "4",
            "prepTime": "15 minutes",
            "cookingTime": "30 minutes",
            "difficulty": "EASY",
            "tags": tags,
            "isFavourite": shared,
            "ingredients": [{"name": name, "quantity": "200", "unit": "g"} for name in ingredients],
            "instructions": [f"Prepare the {ingredients[0]}.", "Cook everything together."],
            "updatedAt": T0 + timedelta(days=day),
        }
    )


def recipes() -> list[Recipe]:
    """The user's own recipes (one shared), community recipes and one private stranger's."""
    return [
        _recipe("chana", ME, "Chana masala", ["vegetarian", "indian"],
                ["chickpeas", "onion", "tomato"], day=1),
        _recipe("tikka", ME, "Chicken tikka masala", ["chicken", "indian"],
                ["chicken", "yoghurt", "tomato"], shared=True, day=2),
        _recipe("carbonara", ME, "Pasta carbonara", ["pasta", "italian", "quick"],
                ["spaghetti", "egg", "bacon", "onion"], day=3),
        _recipe("tacos", OTHER, "Halloumi tacos", ["vegetarian", "mexican", "quick"],
                ["halloumi", "tortilla", "cabbage"], shared=True, day=4),
        _recipe("lentils", OTHER, "Red lentil soup", ["vegan", "soup"],
                ["red lentils", "carrot", "onion"], shared=True, day=5),
        _recipe("secret", OTHER, "Secret stew", ["beef", "stew"],
                ["beef", "potato", "carrot"], day=6),
    ]  # fmt: skip


# --- What happened in one conversation ----------------------------------------------------


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    is_error: bool
    # The summary of the model's thinking before this call (only on a turn's first call).
    thought: str = ""


@dataclass
class TokenCount:
    """Tokens as the API reported them, summed over calls."""

    input: int = 0
    cache_write: int = 0
    cache_read: int = 0
    output: int = 0

    def add(self, usage: Usage) -> None:
        self.input += usage.input_tokens
        self.cache_write += usage.cache_creation_input_tokens or 0
        self.cache_read += usage.cache_read_input_tokens or 0
        self.output += usage.output_tokens

    def __add__(self, other: "TokenCount") -> "TokenCount":
        return TokenCount(
            self.input + other.input,
            self.cache_write + other.cache_write,
            self.cache_read + other.cache_read,
            self.output + other.output,
        )


@dataclass
class Transcript:
    calls: list[ToolCall] = field(default_factory=list[ToolCall])
    # The model's last text: its answer to the user (or its question back).
    answer: str = ""
    # The summary of its thinking before that answer.
    thought: str = ""
    repository: FakeRecipeRepository = field(default_factory=FakeRecipeRepository)
    tokens: TokenCount = field(default_factory=TokenCount)

    def calls_to(self, name: str) -> list[ToolCall]:
        return [call for call in self.calls if call.name == name]

    def called(self, name: str) -> bool:
        return bool(self.calls_to(name))

    def names(self) -> list[str]:
        return [call.name for call in self.calls]

    def saved_recipes(self) -> list[Recipe]:
        """Recipes the model saved in this conversation (the fixture ones excluded)."""
        fixture_ids = {r.id for r in recipes()}
        return [r for r in self.repository.recipes if r.id not in fixture_ids]

    def saved_variant_labels(self, recipe_id: str) -> list[str]:
        return [v.label for v in self.repository.saved_variants.get(recipe_id, [])]

    def __str__(self) -> str:
        """For assertion messages: what the model did and said."""
        lines: list[str] = []
        for call in self.calls:
            if call.thought:
                lines.append(f"  thought: {_shortened(call.thought)}")
            lines.append(
                f"{call.name}({json.dumps(call.arguments, ensure_ascii=False)})"
                + (" -> error" if call.is_error else "")
            )
        if self.thought:
            lines.append(f"  thought: {_shortened(self.thought)}")
        # The end matters most: that is where the model asks back or says what it did.
        return "\n".join([*lines, f"answer: {_shortened(self.answer)}"])


def _shortened(text: str) -> str:
    """Long texts keep their start and, mostly, their end."""
    return text if len(text) <= 800 else f"{text[:300]} [...] {text[-500:]}"


# --- Running a conversation --------------------------------------------------------------


def _server(repository: FakeRecipeRepository) -> tuple[TestClient, McpClient]:
    verifier = FakeMcpTokenVerifier()
    saver = RecipeSaver(
        RepositoryBackedStore(repository),
        RecipeService(repository),
        FakeBudget(),
        FakeGenerator,
        FakeImageStore,
        SaveLimits(daily_saves=5, daily_images=5),
    )
    finder = RecipeFinder(RecipeService(repository), FakeEmbedder(), InMemoryEmbeddingStore())
    app = create_app()
    app.dependency_overrides.update(
        {
            get_mcp_token_verifier: lambda: verifier,
            get_recipe_service: lambda: RecipeService(repository),
            get_recipe_saver: lambda: saver,
            get_today: lambda: TODAY,
            get_recipe_finder: lambda: finder,
        }
    )
    http = TestClient(app, base_url=BASE_URL)
    token = verifier.issue(scopes=[RECIPES_READ_SCOPE, RECIPES_WRITE_SCOPE])
    return http, McpClient(http, token)


def _tools(mcp: McpClient) -> list[ToolParam]:
    tools: list[ToolParam] = [
        {"name": t["name"], "description": t["description"], "input_schema": t["inputSchema"]}
        for t in mcp.list_tools()
    ]
    # The tool list is the same in every call: cache it (cheaper and faster from turn 2).
    tools[-1]["cache_control"] = {"type": "ephemeral"}
    return tools


def _instructions(mcp: McpClient) -> str:
    initialize = mcp.post(
        "initialize",
        {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "tool-evals", "version": "1"},
        },
    ).json()
    return initialize["result"].get("instructions", "")


def _result_text(result: dict[str, Any]) -> str:
    if "structuredContent" in result and not result["isError"]:
        return json.dumps(result["structuredContent"], ensure_ascii=False)
    return " ".join(block.get("text", "") for block in result["content"])


class IncompleteResponseError(Exception):
    """The API cut the response short: says nothing about how well the model chose."""


@cache
def shared_client() -> Anthropic:
    """One client for every conversation, with credentials from the environment.

    Locally that is ANTHROPIC_API_KEY; in CI a GitHub identity token, which can be
    exchanged only once, so a client per conversation would be refused.
    """
    return Anthropic()


def run(prompt: str, client: Anthropic | None = None) -> Transcript:
    """One conversation: the user's `prompt`, then the model and the tools until it answers."""
    repository = FakeRecipeRepository(recipes=recipes())
    transcript = Transcript(repository=repository)
    http, mcp = _server(repository)
    client = client or shared_client()
    with http:
        tools = _tools(mcp)
        # Like a Claude client: the server's instructions go into the system prompt.
        system = f"The Chef connector's instructions: {_instructions(mcp)}"
        messages: list[MessageParam] = [{"role": "user", "content": prompt}]
        for _ in range(MAX_TURNS):
            response = client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                thinking=THINKING,
                system=system,
                tools=tools,
                messages=messages,
            )
            transcript.tokens.add(response.usage)
            if response.stop_reason == "max_tokens":
                raise IncompleteResponseError(f"cut off at {MAX_TOKENS} tokens")
            # The whole content goes back, thinking blocks included, as the API expects.
            messages.append({"role": "assistant", "content": response.content})
            thought = " ".join(b.thinking for b in response.content if b.type == "thinking")
            transcript.answer = "".join(b.text for b in response.content if b.type == "text")
            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if not tool_uses:
                transcript.thought = thought.strip()
                break
            results: list[ToolResultBlockParam] = []
            for n, use in enumerate(tool_uses):
                arguments = cast(dict[str, Any], use.input)
                result = mcp.call(use.name, **arguments)
                transcript.calls.append(
                    ToolCall(
                        use.name,
                        arguments,
                        result["isError"],
                        thought=thought.strip() if n == 0 else "",
                    )
                )
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": use.id,
                        "content": _result_text(result),
                        "is_error": result["isError"],
                    }
                )
            messages.append({"role": "user", "content": results})
    return transcript


# --- Running a case several times ---------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    transcript: Transcript
    # Why the check failed; None when it passed.
    failure: str | None


def evaluate(
    prompt: str,
    check: Callable[[Transcript], None],
    runs: int = RUNS,
    client: Anthropic | None = None,
) -> list[Outcome]:
    """Run the same case `runs` times in parallel, each against its own server.

    Only a failed check counts against the model. API errors and cut-off responses are
    raised, so a broken run is never mistaken for a wrong answer.
    """
    # Created before the threads start, so that they cannot create one each.
    client = client or shared_client()

    def one(_: int) -> Outcome:
        transcript = run(prompt, client)
        try:
            check(transcript)
        except AssertionError as error:
            return Outcome(transcript, str(error) or "assertion failed")
        return Outcome(transcript, None)

    with ThreadPoolExecutor(max_workers=runs) as pool:
        return list(pool.map(one, range(runs)))


def assert_enough_passed(outcomes: list[Outcome], *, every: bool = False) -> None:
    """Fail, with the transcripts, unless most of the runs passed (or every one of them)."""
    failed = [o for o in outcomes if o.failure is not None]
    passed = len(outcomes) - len(failed)
    needed = len(outcomes) if every else len(outcomes) // 2 + 1
    if passed < needed:
        details = "\n\n".join(f"{o.failure}\n--- transcript ---\n{o.transcript}" for o in failed)
        raise AssertionError(f"{passed} of {len(outcomes)} runs passed, {needed} needed\n{details}")
