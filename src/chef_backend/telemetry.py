"""OpenTelemetry tracer provider exporting over OTLP/HTTP (in production to Langfuse).

Spans are batched and exported in the background. On Cloud Run with request-based
billing the CPU is throttled between requests, so the batch only drains while
requests run; the app therefore flushes on shutdown (Cloud Run sends SIGTERM and
allows a grace period).
"""

import logging
from functools import lru_cache

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from chef_backend.config import Settings, get_settings

logger = logging.getLogger(__name__)


def parse_headers(value: str) -> dict[str, str] | None:
    """Parse "Name=value,Other-Name=value", or None if any part is malformed.

    The OpenTelemetry SDK has a parser for this format, but it logs malformed parts, and
    these hold the API key.
    """
    headers: dict[str, str] = {}
    for part in value.split(","):
        name, _, content = part.partition("=")
        if not name.strip() or not content.strip():
            return None
        headers[name.strip()] = content.strip()
    return headers


def build_tracer_provider(settings: Settings) -> TracerProvider | None:
    """A provider exporting traces, or None when tracing is not configured."""
    if not settings.traces_endpoint or settings.traces_headers is None:
        if settings.environment == "prod":
            logger.warning("Tracing is not configured; AI calls are not traced")
        return None

    headers = parse_headers(settings.traces_headers.get_secret_value())
    if headers is None:
        # Tracing is optional, so a bad value must not stop the AI calls.
        logger.error("CHEF_TRACES_HEADERS is malformed; AI calls are not traced")
        return None

    exporter = OTLPSpanExporter(endpoint=settings.traces_endpoint, headers=headers)
    provider = TracerProvider(
        resource=Resource.create(
            {
                "service.name": "chef-backend",
                # Keeps local and test traces apart from production in the receiver.
                "deployment.environment.name": settings.environment,
            }
        )
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))
    return provider


@lru_cache
def get_tracer_provider() -> TracerProvider | None:
    return build_tracer_provider(get_settings())


def shutdown_tracing() -> None:
    """Export buffered spans before the instance stops."""
    provider = get_tracer_provider()
    if provider is not None:
        provider.shutdown()
