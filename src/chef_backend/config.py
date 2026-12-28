from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from environment variables (prefix CHEF_).

    Secrets are never given defaults here. In Cloud Run they are injected from
    Secret Manager; locally they come from an untracked .env file.
    """

    model_config = SettingsConfigDict(env_prefix="CHEF_", env_file=".env", extra="ignore")

    environment: str = "local"
    gcp_project_id: str | None = None

    # AI proxy. The key comes from Secret Manager as an env var; the main chat prompt
    # is private and mounted from Secret Manager as a file (locally: an untracked file).
    berget_api_key: SecretStr | None = None
    berget_base_url: str = "https://api.berget.ai/v1"
    berget_timeout_seconds: float = 60.0
    chat_prompt_file: Path | None = None

    beta_interaction_limit: int = 20
    # Daily per-user budgets (Europe/Stockholm days) for calls the beta quota does
    # not count: background AI purposes and text-to-speech.
    daily_ai_uncounted_call_limit: int = 50
    daily_tts_char_limit: int = 25_000
    daily_image_limit: int = 20
    daily_recipe_save_limit: int = 20

    # Recipe images: generated with Vertex AI (ADC) and stored in Cloud Storage for
    # Firebase. The bucket name is project-specific config, so it has no default.
    storage_bucket: str | None = None
    # A second bucket that may hold the same images while they move between buckets.
    # Nothing is uploaded to it, but deleting an image removes it from both.
    storage_legacy_bucket: str | None = None
    vertex_location: str = "global"
    image_model: str = "gemini-3.1-flash-image"

    # Recipe embeddings for similarity search (Vertex AI, ADC). An EU region rather than
    # the global endpoint, so recipe text is processed in the EU.
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    embedding_location: str = "europe-north1"
    # Texts per Vertex request. gemini-embedding-001 may accept only one; requests then
    # run a few at a time in parallel instead.
    embedding_batch_size: int = 1

    # Public base URL of this service: the MCP resource and OAuth issuer identifier.
    # Project-specific (the Cloud Run URL), so the default is for local runs only.
    public_base_url: str = "http://localhost:8080"

    # MCP sign-in. Registered OAuth clients may only redirect to these URIs (plus http
    # loopback for local clients such as Claude Code), so a self-registered client
    # cannot have a user's authorization code sent to its own site.
    mcp_redirect_uri_allowlist: list[str] = [
        "https://claude.ai/api/mcp/auth_callback",
        "https://claude.com/api/mcp/auth_callback",
    ]
    # Browser origins allowed to call /mcp (CORS and the MCP Origin check), e.g. MCP
    # Inspector's "http://localhost:6274" in Direct mode. Clients that are not browsers
    # (Claude.ai, Claude Code) send no Origin and need no entry. Exact origins only.
    mcp_allowed_origins: list[str] = []
    # The Firebase web app the login page signs in with. Public values (they ship in
    # every web page) but project-specific, so they come from the environment.
    firebase_web_api_key: str | None = None
    firebase_web_app_id: str | None = None

    # Tracing over OTLP/HTTP, to Langfuse or any other receiver. Optional: without
    # endpoint and headers the backend runs untraced. The headers carry the API key and
    # use the format of OTEL_EXPORTER_OTLP_HEADERS: "Name=value,Other-Name=value".
    traces_endpoint: str | None = None
    traces_headers: SecretStr | None = None
    # Firebase user IDs whose prompts, replies and user ID may be stored in traces, e.g.
    # the developer's own account. Everyone else's calls are traced as metrics only.
    traces_content_user_ids: list[str] = []


@lru_cache
def get_settings() -> Settings:
    return Settings()
