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
    # The Firebase web app that signs visitors in (public values, not secrets). With both
    # set, signed-in users can read their own and the community's recipes; without them
    # only the public recipes exist.
    firebase_web_api_key: str | None = None
    firebase_web_app_id: str | None = None
    # Adds the page where visitors create an account. Needs sign-in (above), and the privacy
    # policy must cover it before it is turned on. This hides the page only: what Firebase
    # Auth accepts is set in the Firebase project.
    web_account_creation: bool = False


@lru_cache
def get_web_settings() -> WebSettings:
    return WebSettings()
