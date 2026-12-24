"""Send synthetic traces to the configured receiver, to check the setup by eye.

Needs CHEF_TRACES_ENDPOINT and CHEF_TRACES_HEADERS. Calls no AI model and contains no
user data: the replies are made up here. Sends one call with content, one without
content and one that fails without content. Exits with an error if the export fails.

    uv run python scripts/send_test_traces.py
"""

import logging
import sys

from chef_backend.ai.client import Completion, CompletionCall, UpstreamError
from chef_backend.ai.models import ChatMessage
from chef_backend.ai.purposes import Purpose, PurposeConfig
from chef_backend.ai.tracing import TracingChatClient
from chef_backend.config import Settings
from chef_backend.telemetry import build_tracer_provider

LISTED_USER = "synthetic-listed-user"
OTHER_USER = "synthetic-other-user"


class SyntheticClient:
    """Stands in for the AI provider."""

    def __init__(self, *, fails: bool = False) -> None:
        self._fails = fails

    def complete(self, call: CompletionCall) -> Completion:
        if self._fails:
            raise UpstreamError("SECRET TEXT that must not be visible in the trace")
        return Completion(content="Try a chana masala.", prompt_tokens=120, completion_tokens=30)


class ErrorRecorder(logging.Handler):
    """Notes export failures, which the OpenTelemetry SDK only logs."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.failed = False

    def emit(self, record: logging.LogRecord) -> None:
        self.failed = True


def synthetic_call(user_id: str) -> CompletionCall:
    return CompletionCall(
        purpose=Purpose.CHAT,
        config=PurposeConfig(
            system_prompt="SYSTEM PROMPT that must not be visible in the trace",
            temperature=0.7,
            top_p=0.95,
            max_tokens=512,
        ),
        messages=[ChatMessage(role="user", content="What can I cook with chickpeas?")],
        user_id=user_id,
    )


def main() -> int:
    logging.basicConfig(level=logging.WARNING)
    errors = ErrorRecorder()
    logging.getLogger("opentelemetry").addHandler(errors)

    # Never "prod", whatever .env says: these traces must not mix with real ones.
    provider = build_tracer_provider(Settings(environment="test"))
    if provider is None:
        print("Tracing is not configured: set CHEF_TRACES_ENDPOINT and CHEF_TRACES_HEADERS.")
        return 1

    tracer = provider.get_tracer("chef_backend.ai")
    listed = frozenset({LISTED_USER})
    working = TracingChatClient(SyntheticClient(), tracer, content_user_ids=listed)
    failing = TracingChatClient(SyntheticClient(fails=True), tracer, content_user_ids=listed)

    working.complete(synthetic_call(LISTED_USER))
    working.complete(synthetic_call(OTHER_USER))
    try:
        failing.complete(synthetic_call(OTHER_USER))
    except UpstreamError:
        pass  # Expected: the point is the error trace.
    provider.shutdown()

    if errors.failed:
        print("The export failed, see the log above.")
        return 1
    print('Sent 3 traces to the environment "test": with content, without content, failed.')
    return 0


if __name__ == "__main__":
    sys.exit(main())
