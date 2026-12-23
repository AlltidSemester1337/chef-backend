"""The tool-evaluation harness, offline: a scripted model instead of the Anthropic API."""

from dataclasses import dataclass, field
from typing import Any, cast

import pytest
from anthropic import Anthropic
from anthropic.types import Message
from test_tool_evals import CASES, Case
from tool_eval_support import (
    IncompleteResponseError,
    Outcome,
    Transcript,
    assert_enough_passed,
    evaluate,
    run,
)


def message(*content: dict[str, Any]) -> Message:
    return Message.model_validate(
        {
            "id": "msg",
            "type": "message",
            "role": "assistant",
            "model": "scripted",
            "content": list(content),
            "stop_reason": "tool_use" if content[-1]["type"] == "tool_use" else "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    )


def tool_use(use_id: str, name: str, **arguments: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": use_id, "name": name, "input": arguments}


@dataclass
class ScriptedMessages:
    replies: list[Message]
    requests: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])

    def create(self, **request: Any) -> Message:
        # A snapshot: the harness keeps appending to the same messages list.
        self.requests.append(request | {"messages": list(request["messages"])})
        return self.replies[len(self.requests) - 1]


@dataclass
class ScriptedClient:
    messages: ScriptedMessages


def test_tool_calls_run_against_the_server_until_the_model_answers() -> None:
    scripted = ScriptedClient(
        ScriptedMessages(
            [
                message(tool_use("u1", "search_recipes", query="vegetarian", scope="mine")),
                message(tool_use("u2", "get_recipe", recipe_id="secret")),
                message({"type": "text", "text": "You have Chana masala."}),
            ]
        )
    )

    transcript = run("Vegetarian?", client=cast(Anthropic, scripted))

    assert transcript.names() == ["search_recipes", "get_recipe"]
    assert [c.is_error for c in transcript.calls] == [False, True]
    assert transcript.answer == "You have Chana masala."
    requests = scripted.messages.requests
    # The model saw the real tools, the server's instructions and each tool result.
    assert "save_recipe_variant" in {t["name"] for t in requests[0]["tools"]}
    assert "Chef" in requests[0]["system"]
    [result] = requests[1]["messages"][-1]["content"]
    assert result["tool_use_id"] == "u1" and "Chana masala" in result["content"]
    [error] = requests[2]["messages"][-1]["content"]
    assert error["is_error"] is True and "recipe_not_found" in error["content"]


def test_a_saving_model_saves_into_the_fake_repository_only() -> None:
    scripted = ScriptedClient(
        ScriptedMessages(
            [
                message(
                    tool_use(
                        "u1",
                        "save_recipe_variant",
                        recipe_id="chana",
                        label="For two",
                        title="Chana masala for two",
                        ingredients=[{"name": "chickpeas", "quantity": "400", "unit": "g"}],
                        instructions=["Simmer."],
                    )
                ),
                message({"type": "text", "text": "Saved."}),
            ]
        )
    )

    transcript = run("Save it for two", client=cast(Anthropic, scripted))

    assert transcript.saved_variant_labels("chana") == ["For two"]
    assert transcript.saved_recipes() == []


def thinking(text: str) -> dict[str, Any]:
    return {"type": "thinking", "thinking": text, "signature": "sig"}


def test_the_model_thinking_is_asked_for_and_shown_with_each_turn() -> None:
    scripted = ScriptedClient(
        ScriptedMessages(
            [
                message(
                    thinking("A dish name, so keywords."),
                    tool_use("u1", "search_recipes", query="chana"),
                    tool_use("u2", "search_recipes", query="masala"),
                ),
                message(thinking("Found it."), {"type": "text", "text": "Chana masala."}),
            ]
        )
    )

    transcript = run("Chana?", client=cast(Anthropic, scripted))

    requests = scripted.messages.requests
    assert requests[0]["thinking"] == {"type": "adaptive", "display": "summarized"}
    # The thinking blocks go back to the model unchanged.
    assert requests[1]["messages"][1]["content"][0].type == "thinking"
    assert [c.thought for c in transcript.calls] == ["A dish name, so keywords.", ""]
    assert transcript.thought == "Found it."
    assert str(transcript).splitlines() == [
        "  thought: A dish name, so keywords.",
        'search_recipes({"query": "chana"})',
        'search_recipes({"query": "masala"})',
        "  thought: Found it.",
        "answer: Chana masala.",
    ]


# --- Several runs of one case -------------------------------------------------------------


class SearchingMessages:
    """Safe to share between threads: replies from the request alone."""

    def create(self, **request: Any) -> Message:
        if len(request["messages"]) == 1:
            return message(tool_use("u1", "search_recipes", query="vegetarian", scope="mine"))
        return message({"type": "text", "text": "You have Chana masala."})


@dataclass
class SearchingClient:
    messages: SearchingMessages = field(default_factory=SearchingMessages)


def test_the_runs_of_a_case_are_separate_conversations() -> None:
    def check(t: Transcript) -> None:
        assert t.names() == ["search_recipes"]
        assert t.answer == "You have Chana masala."

    outcomes = evaluate("Vegetarian?", check, runs=5, client=cast(Anthropic, SearchingClient()))

    assert [o.failure for o in outcomes] == [None] * 5
    assert len({id(o.transcript.repository) for o in outcomes}) == 5
    # Two calls of one token each way.
    assert [(o.transcript.tokens.input, o.transcript.tokens.output) for o in outcomes] == [
        (2, 2)
    ] * 5


def test_a_cut_off_response_is_an_error_and_not_a_wrong_answer() -> None:
    cut_off = message({"type": "text", "text": "You ha"}).model_copy(
        update={"stop_reason": "max_tokens"}
    )
    scripted = ScriptedClient(ScriptedMessages([cut_off]))

    with pytest.raises(IncompleteResponseError):
        evaluate("Hi", lambda _: None, runs=1, client=cast(Anthropic, scripted))


def outcomes(*failures: str | None) -> list[Outcome]:
    return [Outcome(Transcript(answer="An answer."), failure) for failure in failures]


def test_most_runs_must_pass() -> None:
    assert_enough_passed(outcomes(None, "it should search", None))
    with pytest.raises(AssertionError, match="1 of 3 runs passed, 2 needed") as error:
        assert_enough_passed(outcomes(None, "it should search", "it should search"))
    assert "answer: An answer." in str(error.value)


def test_a_strict_case_needs_every_run() -> None:
    with pytest.raises(AssertionError, match="2 of 3 runs passed, 3 needed"):
        assert_enough_passed(outcomes(None, "it saved", None), every=True)


@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
def test_every_case_fails_a_model_that_does_nothing(case: Case) -> None:
    """A check that only says what must not happen would pass for an empty answer."""
    with pytest.raises(AssertionError):
        case.check(Transcript())
