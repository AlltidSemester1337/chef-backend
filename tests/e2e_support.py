"""Helpers for the browser tests (tests/e2e) that need no browser.

Everything here talks to the local emulators only, with a "demo-*" project id.
"""

import os
import secrets
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from google.cloud import firestore

PROJECT_ID = "demo-chef-backend"
STORAGE_BUCKET = f"{PROJECT_ID}.firebasestorage.app"
FAKE_API_KEY = "fake-api-key"
FAKE_APP_ID = "fake-app-id"
EMULATOR_VARIABLES = ("FIRESTORE_EMULATOR_HOST", "FIREBASE_AUTH_EMULATOR_HOST")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
SERVE_SCRIPT = Path(__file__).parent / "e2e" / "serve.py"


def emulator_host(variable: str) -> str:
    """host:port of a running emulator. Anything that is not this machine is refused."""
    host = os.environ.get(variable, "")
    if urlsplit(f"//{host}").hostname not in LOOPBACK_HOSTS:
        raise RuntimeError(
            f"{variable} must name a local emulator, got {host!r}. "
            "See 'Browser tests' in README.md."
        )
    return host


def firestore_client() -> firestore.Client:
    emulator_host("FIRESTORE_EMULATOR_HOST")
    return firestore.Client(project=PROJECT_ID)


def clear_emulators() -> None:
    """Delete every document and account of the demo project."""
    urls = (
        f"http://{emulator_host('FIRESTORE_EMULATOR_HOST')}/emulator/v1/projects/{PROJECT_ID}"
        "/databases/(default)/documents",
        f"http://{emulator_host('FIREBASE_AUTH_EMULATOR_HOST')}/emulator/v1/projects/{PROJECT_ID}"
        "/accounts",
    )
    for url in urls:
        httpx.delete(url, timeout=10).raise_for_status()


def recipe_document(title: str, **fields: Any) -> dict[str, Any]:
    """A synthetic recipe as the app stores it. Override or add fields by Firestore name."""
    return {
        "uid": "synthetic-owner",
        "title": title,
        "summary": f"A synthetic recipe: {title.lower()}.",
        "servings": "4",
        "prepTime": "10 minutes",
        "cookingTime": "20 minutes",
        "difficulty": "EASY",
        "isFavourite": False,
        "ingredients": [{"name": "tomatoes", "quantity": "500", "unit": "g"}],
        "instructions": ["Chop.", "Simmer."],
    } | fields


def seed_recipe(recipe_id: str, document: Mapping[str, Any]) -> None:
    firestore_client().collection("recipes").document(recipe_id).set(dict(document))


@dataclass(frozen=True)
class EmulatorUser:
    uid: str
    email: str
    # Only exists in the Auth emulator; kept out of reprs so it does not end up in logs.
    password: str = field(repr=False)


def _auth_api(path: str) -> str:
    host = emulator_host("FIREBASE_AUTH_EMULATOR_HOST")
    return f"http://{host}/identitytoolkit.googleapis.com/v1/{path}"


def create_verified_user(email: str = "cook@example.com") -> EmulatorUser:
    """An account with a verified email address in the Auth emulator."""
    password = secrets.token_urlsafe(16)
    response = httpx.post(
        _auth_api(f"projects/{PROJECT_ID}/accounts"),
        # The emulator's stand-in for an administrator's credential.
        headers={"Authorization": "Bearer owner"},
        json={"email": email, "password": password, "emailVerified": True},
        timeout=10,
    )
    response.raise_for_status()
    return EmulatorUser(uid=response.json()["localId"], email=email, password=password)


def id_token_for(user: EmulatorUser) -> str:
    """Sign in with the password, as the browser does, and return the ID token."""
    response = httpx.post(
        _auth_api("accounts:signInWithPassword"),
        params={"key": FAKE_API_KEY},
        json={"email": user.email, "password": user.password, "returnSecureToken": True},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()["idToken"]


@contextmanager
def web_app(public_recipe_ids: tuple[str, ...], tls_dir: Path | None = None) -> Iterator[str]:
    """Run the recipe web app as its own process against the emulators; yields its base URL.

    The process is configured by environment variables only, as when deployed. It inherits no
    CHEF_ or Google settings, runs outside the repository (so no .env) and cannot load
    Google credentials.
    """
    with tempfile.TemporaryDirectory(prefix="chef-e2e-") as directory:
        env = {
            name: value
            for name, value in os.environ.items()
            if not name.startswith(("CHEF_", "GOOGLE_", "GCLOUD_", "CLOUDSDK_"))
        }
        env |= {name: emulator_host(name) for name in EMULATOR_VARIABLES}
        env |= {
            "HOME": directory,
            "CLOUDSDK_CONFIG": directory,
            "CHEF_ENVIRONMENT": "test",
            "CHEF_GCP_PROJECT_ID": PROJECT_ID,
            "CHEF_STORAGE_BUCKET": STORAGE_BUCKET,
            "CHEF_PUBLIC_RECIPE_IDS": ",".join(public_recipe_ids),
            "CHEF_FIREBASE_WEB_API_KEY": FAKE_API_KEY,
            "CHEF_FIREBASE_WEB_APP_ID": FAKE_APP_ID,
        }
        command = [sys.executable, str(SERVE_SCRIPT)]
        if tls_dir:
            command += [str(tls_dir / "cert.pem"), str(tls_dir / "key.pem")]
        process = subprocess.Popen(  # noqa: S603 - our own interpreter and script
            command, cwd=directory, env=env, stdout=subprocess.PIPE, text=True
        )
        try:
            assert process.stdout is not None
            # Printed once the socket listens: connections queue until uvicorn takes them.
            port = process.stdout.readline().strip()
            if not port.isdigit():
                raise RuntimeError("The web app did not start; see its output above")
            yield f"{'https' if tls_dir else 'http'}://127.0.0.1:{port}"
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
