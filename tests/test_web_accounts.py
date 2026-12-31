"""Creating an account, resetting a password and signing in on their own pages."""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_web import Tags
from test_web_sign_in import FakeSessions, client_for, directives, recipes, signed_in

from chef_backend.web.config import WebSettings
from chef_backend.web.emulator import VARIABLE

WEB = Path(__file__).parents[1] / "src" / "chef_backend" / "web"
SCRIPTS = ("firebase.js", "signin.js", "reset.js", "signup.js")
FORM_PAGES = ("/signin", "/reset", "/signup")


@pytest.fixture(autouse=True)
def no_emulator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(VARIABLE, raising=False)


def creating(**settings: Any) -> TestClient:
    return client_for(recipes(), web_account_creation=True, **settings)


def inputs(html: str) -> dict[str, dict[str, str | None]]:
    return {str(a["id"]): a for t, a in Tags(html).tags if t == "input"}


def links(html: str) -> set[str]:
    return {str(a["href"]) for t, a in Tags(html).tags if t == "a"}


# The switch


def test_account_creation_is_off_by_default() -> None:
    assert WebSettings.model_fields["web_account_creation"].default is False


def test_with_account_creation_off_there_is_no_way_to_it() -> None:
    client = client_for(recipes())

    assert client.get("/signup").status_code == 404
    assert client.get("/signup.js").status_code == 404
    for path in ("/", "/signin", "/reset", "/r/shared"):
        found = links(client.get(path).text)
        assert "/signup" not in found
        assert not any("delete-account" in link for link in found)
    assert "/signin" not in links(client.get("/").text)


def test_without_sign_in_there_are_no_account_pages(caplog: pytest.LogCaptureFixture) -> None:
    client = creating(firebase_web_api_key=None)

    for path in (*FORM_PAGES, *(f"/{name}" for name in SCRIPTS)):
        assert client.get(path).status_code == 404
    assert "/signup" not in links(client.get("/").text)
    assert "Account creation is off" in caplog.text


# The pages


@pytest.mark.parametrize("path", FORM_PAGES)
def test_a_form_page(path: str) -> None:
    response = creating().get(path)

    assert response.status_code == 200
    assert response.headers["cache-control"] == "private, no-store"
    assert response.headers["referrer-policy"] == "strict-origin"
    assert response.headers["x-frame-options"] == "DENY"
    policy = directives(response.headers["content-security-policy"])
    assert policy["script-src"] == "'self' https://www.gstatic.com"
    assert policy["form-action"] == "'none'"
    assert policy["connect-src"] == (
        "'self' https://identitytoolkit.googleapis.com https://securetoken.googleapis.com"
    )
    tags = Tags(response.text).tags
    assert {a["for"] for t, a in tags if t == "label"} == set(inputs(response.text))
    assert inputs(response.text)["email"]["type"] == "email"
    assert any(a.get("role") == "alert" for _, a in tags)
    assert "data-emulator" not in response.text
    assert any("privacy-policy" in link for link in links(response.text))
    assert any("delete-account" in link for link in links(response.text))


@pytest.mark.parametrize(
    ("path", "password"),
    [("/signin", "current-password"), ("/signup", "new-password"), ("/reset", None)],
)
def test_password_managers_get_the_right_hints(path: str, password: str | None) -> None:
    fields = inputs(creating().get(path).text)

    assert fields["email"]["autocomplete"] == "username"
    if password is None:
        assert "password" not in fields
    else:
        assert fields["password"]["type"] == "password"
        assert fields["password"]["autocomplete"] == password


def test_creating_an_account_is_linked_from_the_start_and_sign_in_pages() -> None:
    client = creating()

    start = client.get("/")
    assert {"/signup", "/signin"} <= links(start.text)
    assert start.headers["cache-control"] == "public, max-age=300"
    assert "set-cookie" not in start.headers
    for path in ("/signin", "/r/shared"):
        assert "/signup" in links(client.get(path).text)


@pytest.mark.parametrize(("path", "then"), [("/signin", "home"), ("/r/shared", "reload")])
def test_where_signing_in_leads_is_set_by_the_page(path: str, then: str) -> None:
    client = creating()

    for query in ("", "?next=https://evil.example/", "?then=//evil.example"):
        html = client.get(path + query).text
        assert f'data-then="{then}"' in html
        assert "evil.example" not in html


# The start page after signing in


def test_the_start_page_knows_that_you_are_signed_in() -> None:
    response = signed_in(recipes()).get("/")

    assert "signed in" in response.text
    assert 'action="/signout"' in response.text
    assert response.headers["cache-control"] == "private, no-store"
    assert response.headers["vary"] == "Cookie"
    assert "form-action 'self'" in response.headers["content-security-policy"]


@pytest.mark.parametrize("fake", [FakeSessions(cookies={}), FakeSessions(error=RuntimeError("x"))])
def test_an_unusable_session_leaves_the_start_page_as_it_is(fake: FakeSessions) -> None:
    response = signed_in(recipes(), fake).get("/")

    assert response.status_code == 200
    assert response.text == client_for(recipes()).get("/").text
    assert response.headers["cache-control"] == "public, max-age=300"
    # So a browser does not reuse this copy once there is a cookie.
    assert response.headers["vary"] == "Cookie"


# The scripts


@pytest.mark.parametrize("name", SCRIPTS)
def test_a_script_is_served_and_stores_nothing(name: str) -> None:
    response = creating().get(f"/{name}")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/javascript")
    for forbidden in ("localStorage", "sessionStorage", "indexedDB", "document.cookie"):
        assert forbidden not in response.text
    for forbidden in ("innerHTML", "location.search", "location.href", "URLSearchParams"):
        assert forbidden not in response.text


def test_addresses_with_an_account_get_the_same_answer() -> None:
    create = (WEB / "signup.js").read_text()
    reset = (WEB / "reset.js").read_text()

    assert 'error.code !== "auth/email-already-in-use"' in create
    assert 'error.code !== "auth/user-not-found"' in reset


# The Auth emulator


def test_the_emulator_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(VARIABLE, "127.0.0.1:9099")

    response = creating().get("/signup")

    assert 'data-emulator="http://127.0.0.1:9099"' in response.text
    policy = directives(response.headers["content-security-policy"])
    assert policy["connect-src"].endswith(" http://127.0.0.1:9099")


@pytest.mark.parametrize("environment", ["prod", "PROD", " prod "])
@pytest.mark.parametrize("key", ["test-web-api-key", None])
def test_the_service_refuses_to_start_with_the_emulator_in_prod(
    monkeypatch: pytest.MonkeyPatch, environment: str, key: str | None
) -> None:
    monkeypatch.setenv(VARIABLE, "127.0.0.1:9099")

    with pytest.raises(RuntimeError, match="must not be set in prod"):
        creating(environment=environment, firebase_web_api_key=key)


@pytest.mark.parametrize(
    "host",
    ["127.0.0.1", "http://127.0.0.1:9099", "a:1; script-src *", "a:1 https://evil.example"],
)
def test_an_emulator_host_must_be_host_and_port(monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    monkeypatch.setenv(VARIABLE, host)

    with pytest.raises(RuntimeError, match="host:port"):
        creating()
