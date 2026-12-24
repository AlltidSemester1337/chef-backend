"""Tracing for AI calls, as a wrapper around any ChatCompletionClient.

This is the decorator pattern: TracingChatClient implements the same protocol as
the client it wraps, adds a span around each call and delegates the actual work.
The endpoint does not know whether it talks to a traced or an untraced client.

Span attributes follow the OpenInference conventions, which Langfuse and Phoenix read:
https://github.com/Arize-ai/openinference/blob/main/spec/semantic_conventions.md

Privacy: prompts, replies, user IDs and exception messages are personal data, and the
receiver may keep them for a long time. They are recorded only for the user IDs given as
content_user_ids. All other calls get metrics: purpose, model, sizes, tokens, latency and
the type of any error.
"""

import json

from opentelemetry.trace import Status, StatusCode, Tracer
from opentelemetry.util.types import AttributeValue

from chef_backend.ai.client import (
    ChatCompletionClient,
    Completion,
    CompletionCall,
    invocation_parameters,
)


class TracingChatClient:
    def __init__(
        self,
        inner: ChatCompletionClient,
        tracer: Tracer,
        content_user_ids: frozenset[str] = frozenset(),
    ) -> None:
        self._inner = inner
        self._tracer = tracer
        self._content_user_ids = content_user_ids

    def complete(self, call: CompletionCall) -> Completion:
        record_content = call.user_id in self._content_user_ids
        # Everything known before the call goes on the span from the start, so a failed
        # call still shows what was sent. The system prompt is deliberately left out.
        attributes: dict[str, AttributeValue] = {
            "openinference.span.kind": "LLM",
            "llm.provider": "berget",
            "llm.system": call.config.model.partition("/")[0],
            "llm.model_name": call.config.model,
            "llm.invocation_parameters": json.dumps(invocation_parameters(call.config)),
            "chef.purpose": call.purpose.value,
            # Request size, for setting per-purpose limits on measured data.
            "chef.request.message_count": len(call.messages),
            "chef.request.total_chars": sum(len(message.content) for message in call.messages),
            "chef.content_recorded": record_content,
        }
        if record_content:
            attributes |= _input_content(call)

        # With content, an exception leaving the block is recorded in full. Without it,
        # only the type is kept: messages and stack traces can quote what was sent.
        with self._tracer.start_as_current_span(
            f"ai.{call.purpose.value}",
            attributes=attributes,
            record_exception=record_content,
            set_status_on_exception=False,
        ) as span:
            try:
                completion = self._inner.complete(call)
            except Exception as error:
                error_type = type(error).__name__
                span.set_attribute("error.type", error_type)
                description = f"{error_type}: {error}" if record_content else error_type
                span.set_status(Status(StatusCode.ERROR, description))
                raise
            if record_content:
                span.set_attributes(
                    {
                        "llm.output_messages.0.message.role": "assistant",
                        "llm.output_messages.0.message.content": completion.content,
                        "output.value": completion.content,
                        "output.mime_type": "text/plain",
                    }
                )
            prompt, generated = completion.prompt_tokens, completion.completion_tokens
            if prompt is not None and generated is not None:
                span.set_attributes(
                    {
                        "llm.token_count.prompt": prompt,
                        "llm.token_count.completion": generated,
                        "llm.token_count.total": prompt + generated,
                    }
                )
            span.set_status(StatusCode.OK)
        return completion


def _input_content(call: CompletionCall) -> dict[str, AttributeValue]:
    """The user's ID and the conversation, for calls whose content may be recorded."""
    attributes: dict[str, AttributeValue] = {
        "user.id": call.user_id,
        "input.value": json.dumps(
            [message.model_dump() for message in call.messages], ensure_ascii=False
        ),
        "input.mime_type": "application/json",
    }
    # OTel attributes cannot hold lists of objects, so OpenInference flattens the
    # conversation into one key pair per message, with the index in the key.
    for i, message in enumerate(call.messages):
        attributes[f"llm.input_messages.{i}.message.role"] = message.role
        attributes[f"llm.input_messages.{i}.message.content"] = message.content
    return attributes
