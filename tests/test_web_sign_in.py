"""Sign-in on the recipe pages (chef_backend.web), with fakes for Firebase and Firestore."""

import logging
import re
import time
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from firebase_admin import auth  # pyright: ignore[reportMissingTypeStubs]
from test_web import BUCKET, FakeRepository, Tags, make_recipe

from chef_backend.web import sessions as sessions_module
from chef_backend.web.config import WebSettings
from chef_backend.web.main import create_app
from chef_backend.web.sessions import (
    COOKIE_NAME,
    SESSION_LIFETIME,
    Claims,
    FirebaseSessions,
    InvalidCredentialError,
)

BASE_URL = "https://testserver"
VISITOR = "synthetic-visitor-uid"
SECRET_TITLE = "Grandmothers private stew"
SAME_ORIGIN = {"Sec-Fetch-Site": "same-origin"}


@pytest.fixture(autouse=True)
def no_emulator(monkeypatch: pytest.MonkeyPatch) -> None:
    # The whole suite may run next to the Auth emulator; these tests describe the service
    # without it.
    monkeypatch.delenv("FIREBASE_AUTH_EMULATOR_HOST", raising=False)


def claims(**overrides: Any) -> Claims:
    return {
        "uid": VISITOR,
        "email": "visitor@example.com",
        "email_verified": True,
        "auth_time": time.time(),
        "firebase": {"sign_in_provider": "password"},
    } | overrides


@dataclass
class FakeSessions:
    """ID tokens and cookies are just keys; anything unknown is forged or expired."""

    id_tokens: dict[str, Claims] = field(default_factory=lambda: {"good-token": claims()})
    cookies: dict[str, Claims] = field(default_factory=lambda: {"good-cookie": claims()})
    created: list[tuple[str, timedelta]] = field(default_factory=list[tuple[str, timedelta]])
    error: Exception | None = None

    def verify_id_token(self, token: str) -> Claims:
        if token not in self.id_tokens:
            raise InvalidCredentialError("invalid ID token")
        return self.id_tokens[token]

    def create_session_cookie(self, id_token: str, lifetime: timedelta) -> str:
        if self.error:
            raise self.error
        self.created.append((id_token, lifetime))
        return "good-cookie"

    def verify_session_cookie(self, cookie: str) -> Claims:
        if self.error:
            raise self.error
        if cookie not in self.cookies:
            raise InvalidCredentialError("invalid session cookie")
        return self.cookies[cookie]


def recipes() -> FakeRepository:
    return FakeRepository(
        [
            make_recipe("open"),
            make_recipe("shared", title="Shared pie", isFavourite=True),
            make_recipe("mine", title="My secret soup", uid=VISITOR, isFavourite=False),
            make_recipe("theirs", title=SECRET_TITLE, isFavourite=False),
        ]
    )


def client_for(
    repository: FakeRepository, fake: FakeSessions | None = None, **settings: Any
) -> TestClient:
    values: dict[str, Any] = {
        "public_recipe_ids": "open",
        "storage_bucket": BUCKET,
        "gcp_project_id": "demo-chef",
        "firebase_web_api_key": "test-web-api-key",
        "firebase_web_app_id": "1:123:web:abc",
    } | settings
    fake = fake or FakeSessions()
    app = create_app(WebSettings(**values), lambda: repository, lambda: fake)
    return TestClient(app, base_url=BASE_URL)


def signed_in(repository: FakeRepository, fake: FakeSessions | None = None) -> TestClient:
    client = client_for(repository, fake)
    client.cookies.set(COOKIE_NAME, "good-cookie")
    return client


def directives(policy: str) -> dict[str, str]:
    return dict(item.strip().split(" ", 1) for item in policy.split(";"))


# Public recipes


@pytest.mark.parametrize("with_cookie", [False, True])
def test_a_public_recipe_needs_no_sign_in_and_stays_cacheable(with_cookie: bool) -> None:
    client = (signed_in if with_cookie else client_for)(recipes())

    response = client.get("/r/open")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "public, max-age=300"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "form-action 'none'" in response.headers["content-security-policy"]
    assert not Tags(response.text).names() & {"form", "script"}
    assert "set-cookie" not in response.headers


# Without a session


def test_every_unlisted_id_gets_the_same_sign_in_page_without_a_read() -> None:
    repository = recipes()
    client = client_for(repository)

    pages = [client.get(f"/r/{rid}") for rid in ("shared", "mine", "theirs", "missing")]

    assert {p.status_code for p in pages} == {401}
    assert len({p.text for p in pages}) == 1
    assert len({str(sorted(p.headers.items())) for p in pages}) == 1
    assert repository.reads == []
    text = pages[0].text
    for leak in (SECRET_TITLE, "Shared pie", "og:", "<img", "twitter:"):
        assert leak not in text


def test_the_sign_in_page() -> None:
    response = client_for(recipes()).get("/r/shared")

    tags = Tags(response.text).tags
    inputs = {a["id"] for t, a in tags if t == "input"}
    assert inputs == {a["for"] for t, a in tags if t == "label"} == {"email", "password"}
    assert [a["src"] for t, a in tags if t == "script"] == ["/signin.js"]
    assert "docs/beta.md" in response.text
    assert response.headers["cache-control"] == "private, no-store"
    assert response.headers["referrer-policy"] == "strict-origin"
    assert response.headers["x-frame-options"] == "DENY"
    policy = directives(response.headers["content-security-policy"])
    assert policy == {
        "default-src": "'none'",
        "script-src": "'self' https://www.gstatic.com",
        "style-src": "'self'",
        "font-src": "'self'",
        "connect-src": "'self' https://identitytoolkit.googleapis.com "
        "https://securetoken.googleapis.com",
        "base-uri": "'none'",
        "form-action": "'none'",
        "frame-ancestors": "'none'",
    }


def test_the_sign_in_page_takes_no_redirect_target() -> None:
    client = client_for(recipes())

    plain = client.get("/r/shared").text
    for query in ("?next=https://evil.example/", "?redirect=//evil.example", "?next=/r/x"):
        assert client.get(f"/r/shared{query}").text == plain
    assert "evil.example" not in plain
    # The script reloads its own address: there is nothing an attacker could point elsewhere.
    script = client.get("/signin.js").text
    assert "window.location.reload()" in script
    assert "location.assign" not in script and "location.href" not in script


@pytest.mark.parametrize("path", ["/r/a.b", "/r/bad%20id", "/r/" + "x" * 500])
def test_a_malformed_id_is_just_not_found(path: str) -> None:
    repository = recipes()

    response = client_for(repository).get(path)

    assert response.status_code == 404
    assert repository.reads == []


# With a session


@pytest.mark.parametrize(("recipe_id", "title"), [("shared", "Shared pie"), ("mine", "My secret")])
def test_a_signed_in_user_sees_shared_and_own_recipes(recipe_id: str, title: str) -> None:
    response = signed_in(recipes()).get(f"/r/{recipe_id}")

    assert response.status_code == 200
    assert title in response.text
    assert VISITOR not in response.text
    assert response.headers["cache-control"] == "private, no-store"
    assert response.headers["referrer-policy"] == "same-origin"
    policy = directives(response.headers["content-security-policy"])
    assert policy["default-src"] == "'none'"
    assert policy["form-action"] == "'self'"
    assert "script-src" not in policy and "connect-src" not in policy
    page = Tags(response.text)
    assert "script" not in page.names()
    assert ("form", {"method": "post", "action": "/signout"}) in page.tags


@pytest.mark.parametrize("recipe_id", ["theirs", "missing"])
def test_a_recipe_the_user_may_not_see_is_not_found(recipe_id: str) -> None:
    client = signed_in(recipes())

    response = client.get(f"/r/{recipe_id}")

    assert response.status_code == 404
    assert response.text == client.get("/r/missing").text
    assert SECRET_TITLE not in response.text
    assert response.headers["cache-control"] == "private, no-store"
    assert 'action="/signout"' in response.text


def test_every_view_is_checked_and_nothing_private_is_cached() -> None:
    repository = recipes()
    fake = FakeSessions()
    client = signed_in(repository, fake)

    assert client.get("/r/mine").status_code == 200
    assert client.get("/r/mine").status_code == 200
    assert repository.reads == ["mine", "mine"]

    # Someone else, after the owner has read it: the check runs again.
    fake.cookies["good-cookie"] = claims(uid="synthetic-other-uid")
    assert client.get("/r/mine").status_code == 404
    client.cookies.clear()
    assert client.get("/r/mine").status_code == 401


@pytest.mark.parametrize(
    "cookie",
    ["expired-or-forged", "", "x" * 9000],
)
def test_an_unusable_cookie_is_no_session(cookie: str) -> None:
    repository = recipes()
    client = client_for(repository)
    client.cookies.set(COOKIE_NAME, cookie)

    response = client.get("/r/mine")

    assert response.status_code == 401
    assert response.text == client_for(repository).get("/r/mine").text
    assert repository.reads == []


@pytest.mark.parametrize(
    "bad",
    [
        claims(firebase={"sign_in_provider": "anonymous"}),
        claims(email_verified=False),
        claims(uid=""),
    ],
)
def test_a_cookie_of_a_refused_account_is_no_session(bad: Claims) -> None:
    repository = recipes()

    response = signed_in(repository, FakeSessions(cookies={"good-cookie": bad})).get("/r/shared")

    assert response.status_code == 401
    assert repository.reads == []


@pytest.mark.parametrize("failing", ["sessions", "repository"])
def test_a_failure_is_reported_without_details(
    failing: str, caplog: pytest.LogCaptureFixture
) -> None:
    repository = recipes()
    fake = FakeSessions()
    error = RuntimeError(f"boom good-cookie {VISITOR}")
    if failing == "sessions":
        fake.error = error
    else:
        repository.error = error

    with caplog.at_level(logging.DEBUG, logger="chef_backend"):
        response = signed_in(repository, fake).get("/r/shared")

    assert response.status_code == 503
    assert response.headers["cache-control"] == "private, no-store"
    assert "boom" not in response.text
    assert "RuntimeError" in caplog.text
    assert VISITOR not in caplog.text and "good-cookie" not in caplog.text


# Creating a session


def test_a_fresh_sign_in_gets_a_session_cookie() -> None:
    fake = FakeSessions()
    client = client_for(recipes(), fake)

    response = client.post("/session", json={"idToken": "good-token"}, headers=SAME_ORIGIN)

    assert response.status_code == 204
    assert response.headers["cache-control"] == "private, no-store"
    assert fake.created == [("good-token", SESSION_LIFETIME)]
    cookie = response.headers["set-cookie"].lower()
    assert cookie.startswith("__host-chef_session=good-cookie;")
    for attribute in ("httponly", "secure", "samesite=lax", "path=/", "max-age=86400"):
        assert attribute in cookie
    assert "domain" not in cookie
    assert client.get("/r/mine").status_code == 200


@pytest.mark.parametrize(
    ("token_claims", "status", "reason"),
    [
        (None, 401, "invalid_id_token"),
        (claims(firebase={"sign_in_provider": "anonymous"}), 403, "anonymous_not_allowed"),
        (claims(email_verified=False), 403, "email_not_verified"),
        (claims(auth_time=time.time() - 3600), 403, "sign_in_too_old"),
        (claims(auth_time=None), 403, "sign_in_too_old"),
    ],
)
def test_no_session_for_a_refused_token(
    token_claims: Claims | None, status: int, reason: str
) -> None:
    fake = FakeSessions(id_tokens={"token": token_claims} if token_claims else {})

    response = client_for(recipes(), fake).post(
        "/session", json={"idToken": "token"}, headers=SAME_ORIGIN
    )

    assert response.status_code == status
    assert response.json() == {"detail": reason}
    assert "set-cookie" not in response.headers
    assert fake.created == []


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"idToken": ""},
        {"idToken": "secret-token" * 1000},
        {"idToken": "good-token", "next": "https://evil.example/"},
    ],
)
def test_a_bad_body_is_rejected_without_repeating_it(body: dict[str, str]) -> None:
    response = client_for(recipes()).post("/session", json=body, headers=SAME_ORIGIN)

    assert response.status_code == 400
    assert response.json() == {"detail": "invalid_request"}
    assert "set-cookie" not in response.headers


def test_a_failure_to_create_the_cookie_is_logged_without_the_token(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeSessions(error=PermissionError("good-token visitor@example.com"))

    with caplog.at_level(logging.DEBUG, logger="chef_backend"):
        response = client_for(recipes(), fake).post(
            "/session", json={"idToken": "good-token"}, headers=SAME_ORIGIN
        )

    assert response.status_code == 503
    assert "set-cookie" not in response.headers
    assert "PermissionError" in caplog.text
    assert "good-token" not in caplog.text and "@" not in caplog.text


# Cross-site requests


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site"},
        {"Sec-Fetch-Site": "none"},
        {"Sec-Fetch-Site": "cross-site", "Origin": BASE_URL},
        {"Origin": "https://evil.example"},
        {"Origin": "https://testserver.evil.example"},
        {"Origin": "null"},
    ],
)
def test_cross_site_requests_are_refused(headers: dict[str, str]) -> None:
    fake = FakeSessions()
    client = client_for(recipes(), fake)

    created = client.post("/session", json={"idToken": "good-token"}, headers=headers)
    ended = client.post("/signout", headers=headers, follow_redirects=False)

    assert created.status_code == ended.status_code == 403
    assert "set-cookie" not in created.headers and "set-cookie" not in ended.headers
    assert fake.created == []


def test_the_origin_header_is_enough_for_older_browsers() -> None:
    response = client_for(recipes()).post(
        "/session", json={"idToken": "good-token"}, headers={"Origin": BASE_URL}
    )

    assert response.status_code == 204


# Sign-out


def test_sign_out_removes_the_cookie() -> None:
    fake = FakeSessions()
    client = client_for(recipes(), fake)
    client.post("/session", json={"idToken": "good-token"}, headers=SAME_ORIGIN)

    response = client.post("/signout", headers=SAME_ORIGIN, follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/"
    assert response.headers["cache-control"] == "private, no-store"
    cookie = response.headers["set-cookie"].lower()
    for attribute in ("__host-chef_session=", "max-age=0", "secure", "path=/"):
        assert attribute in cookie
    assert client.get("/r/mine").status_code == 401


@pytest.mark.parametrize("path", ["/session", "/signout"])
def test_the_session_endpoints_only_take_posts(path: str) -> None:
    assert client_for(recipes()).get(path).status_code == 405


# Not configured


@pytest.mark.parametrize(
    "missing", ["gcp_project_id", "firebase_web_api_key", "firebase_web_app_id"]
)
def test_without_the_settings_there_is_no_sign_in(missing: str) -> None:
    repository = recipes()
    client = client_for(repository, **{missing: None})
    client.cookies.set(COOKIE_NAME, "good-cookie")

    for rid in ("shared", "mine", "missing"):
        response = client.get(f"/r/{rid}")
        assert response.status_code == 404
        assert response.headers["cache-control"] == "public, max-age=60"
    assert repository.reads == []
    assert client.get("/r/open").status_code == 200
    assert client.get("/signin.js").status_code == 404
    for path in ("/session", "/signout"):
        assert client.post(path, headers=SAME_ORIGIN).status_code == 404


# The Firebase adapter


@pytest.mark.parametrize(
    "error",
    [
        auth.ExpiredSessionCookieError("expired", None),
        auth.InvalidSessionCookieError("forged"),
        ValueError("malformed"),
    ],
)
def test_sdk_rejections_become_invalid_credentials(
    error: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise error

    monkeypatch.setattr(sessions_module.auth, "verify_session_cookie", refuse)
    backend = FirebaseSessions.__new__(FirebaseSessions)
    monkeypatch.setattr(backend, "_app", None, raising=False)

    with pytest.raises(InvalidCredentialError):
        backend.verify_session_cookie("cookie")


def test_both_sign_in_scripts_load_the_same_firebase_version() -> None:
    source = Path(__file__).parents[1] / "src" / "chef_backend"

    versions = {
        version
        for name in ("web/firebase.js", "mcp_server/static/login.js")
        for version in re.findall(r"firebasejs/([\d.]+)/", (source / name).read_text())
    }

    assert len(versions) == 1
