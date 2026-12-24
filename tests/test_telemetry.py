from collections.abc import Iterator

import pytest
import requests
from opentelemetry.sdk.trace import TracerProvider
from pydantic import SecretStr

from chef_backend.ai import dependencies
from chef_backend.ai.client import BergetClient
from chef_backend.ai.tracing import TracingChatClient
from chef_backend.config import Settings
from chef_backend.telemetry import build_tracer_provider, parse_headers

ENDPOINT = "https://traces.test/v1/traces"
TRACED = Settings(
    traces_endpoint=ENDPOINT,
    traces_headers=SecretStr("Authorization=Bearer test-key,langfuse-project-id=test-project"),
)


@pytest.mark.parametrize(
    "settings",
    [
        Settings(traces_endpoint=None, traces_headers=None),
        Settings(traces_endpoint=ENDPOINT, traces_headers=None),
        Settings(traces_endpoint=None, traces_headers=SecretStr("a=b")),
    ],
    ids=["nothing", "endpoint only", "headers only"],
)
def test_tracing_is_off_unless_fully_configured(settings: Settings) -> None:
    assert build_tracer_provider(settings) is None


def test_missing_tracing_config_is_a_warning_in_production(
    caplog: pytest.LogCaptureFixture,
) -> None:
    build_tracer_provider(Settings(environment="prod", traces_endpoint=None))

    assert "not configured" in caplog.text


def test_provider_names_the_service_and_environment() -> None:
    provider = build_tracer_provider(TRACED.model_copy(update={"environment": "staging"}))

    assert provider is not None
    try:
        assert provider.resource.attributes["service.name"] == "chef-backend"
        assert provider.resource.attributes["deployment.environment.name"] == "staging"
    finally:
        provider.shutdown()


def test_spans_are_sent_to_the_endpoint_with_the_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[requests.PreparedRequest] = []

    def send(_: requests.Session, request: requests.PreparedRequest, **__: object) -> object:
        sent.append(request)
        response = requests.Response()
        response.status_code = 200
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    provider = build_tracer_provider(TRACED)
    assert provider is not None

    provider.get_tracer("test").start_span("ai.chat").end()
    provider.shutdown()

    [request] = sent
    assert request.url == ENDPOINT
    assert request.headers["Authorization"] == "Bearer test-key"
    assert request.headers["langfuse-project-id"] == "test-project"


def test_header_values_may_contain_equals_signs_and_surrounding_whitespace() -> None:
    assert parse_headers(" Authorization=Bearer a==, x-version=4\n") == {
        "Authorization": "Bearer a==",
        "x-version": "4",
    }


@pytest.mark.parametrize("value", ["", "sk-secret", "Authorization=", "=sk-secret", "a=b,"])
def test_malformed_headers_turn_tracing_off_without_logging_the_value(
    value: str, caplog: pytest.LogCaptureFixture
) -> None:
    settings = Settings(traces_endpoint=ENDPOINT, traces_headers=SecretStr(value))

    assert build_tracer_provider(settings) is None
    assert "malformed" in caplog.text
    assert "sk-secret" not in caplog.text


@pytest.fixture
def fresh_chat_client() -> Iterator[None]:
    dependencies.get_chat_client.cache_clear()
    yield
    dependencies.get_chat_client.cache_clear()


@pytest.mark.usefixtures("fresh_chat_client")
def test_chat_client_is_traced_when_tracing_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        dependencies, "get_settings", lambda: Settings(berget_api_key=SecretStr("k"))
    )
    monkeypatch.setattr(dependencies, "get_tracer_provider", TracerProvider)

    assert isinstance(dependencies.get_chat_client(), TracingChatClient)


@pytest.mark.usefixtures("fresh_chat_client")
def test_chat_client_is_untraced_without_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        dependencies, "get_settings", lambda: Settings(berget_api_key=SecretStr("k"))
    )
    monkeypatch.setattr(dependencies, "get_tracer_provider", lambda: None)

    assert isinstance(dependencies.get_chat_client(), BergetClient)
