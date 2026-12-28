"""Settings of the public recipe pages: only what reading a few recipes needs."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class WebSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CHEF_", env_file=".env", extra="ignore")

    environment: str = "local"
    gcp_project_id: str | None = None
    # The bucket recipe images live in. Without it no image is shown.
    storage_bucket: str | None = None
    # Comma-separated ids of the only recipes that are public. Sharing a recipe in the
    # app is not permission to publish it here: users were told that other Chef users
    # can see it, not everyone.
    public_recipe_ids: str = ""


@lru_cache
def get_web_settings() -> WebSettings:
    return WebSettings()
