"""Sign-in for the recipe pages: a Firebase session cookie, no state of our own.

The browser signs in with Firebase Auth, posts the ID token to /session and gets it back as
a session cookie signed by Google. The service needs no secret and stores nothing, so it can
scale to zero.

Cookies are verified with Google's public keys only. A revoked, disabled or deleted account
therefore keeps reading until its cookie expires (SESSION_LIFETIME). Checking on every view
would need a call per page and permission to read user accounts.

This is deliberately separate from chef_backend.auth, which belongs to the API: these pages
must not import its settings or routes.
"""

import time
from datetime import timedelta
from typing import Any, Protocol, cast

# firebase_admin ships without type stubs; its untyped calls are confined to FirebaseSessions.
import firebase_admin  # pyright: ignore[reportMissingTypeStubs]
from firebase_admin import auth  # pyright: ignore[reportMissingTypeStubs]

Claims = dict[str, Any]

# "__Host-" makes browsers insist on Secure, Path=/ and no Domain (this host only).
COOKIE_NAME = "__Host-chef_session"
SESSION_LIFETIME = timedelta(hours=24)
# A cookie is only issued for a password that was just typed, so that an ID token that has
# leaked cannot be turned into a longer lived session later.
MAX_SIGN_IN_AGE_SECONDS = 300
MAX_TOKEN_CHARS = 8192


class InvalidCredentialError(Exception):
    """An ID token or session cookie that failed verification."""


class SignInRefusedError(Exception):
    """A valid ID token of a sign-in that may not use the pages. `reason` goes to the page."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class SessionBackend(Protocol):
    """What the pages need from Firebase. Failures of ours or Google's raise anything else."""

    def verify_id_token(self, token: str) -> Claims: ...

    def create_session_cookie(self, id_token: str, lifetime: timedelta) -> str: ...

    def verify_session_cookie(self, cookie: str) -> Claims: ...


def _refusal(claims: Claims) -> str | None:
    """Why this account may not sign in, or None. The same rules as the MCP sign-in."""
    firebase_claims: Claims = claims.get("firebase") or {}
    if firebase_claims.get("sign_in_provider") == "anonymous":
        return "anonymous_not_allowed"
    if claims.get("email_verified") is not True:
        return "email_not_verified"
    return None


def start_session(backend: SessionBackend, id_token: str, now: float | None = None) -> str:
    """The session cookie for a fresh sign-in."""
    claims = backend.verify_id_token(id_token)
    if reason := _refusal(claims):
        raise SignInRefusedError(reason)
    auth_time = claims.get("auth_time")
    now = time.time() if now is None else now
    if not isinstance(auth_time, int | float) or now - auth_time > MAX_SIGN_IN_AGE_SECONDS:
        raise SignInRefusedError("sign_in_too_old")
    return backend.create_session_cookie(id_token, SESSION_LIFETIME)


def session_uid(backend: SessionBackend, cookie: str | None) -> str | None:
    """Who the cookie says is signed in, or None."""
    if not cookie or len(cookie) > MAX_TOKEN_CHARS:
        return None
    try:
        claims = backend.verify_session_cookie(cookie)
    except InvalidCredentialError:
        return None
    uid = claims.get("uid")
    if _refusal(claims) or not isinstance(uid, str) or not uid:
        return None
    return uid


class FirebaseSessions:
    """SessionBackend backed by the Firebase Admin SDK, with ADC.

    Verifying needs no permission; creating a cookie needs firebaseauth.users.createSession.
    """

    def __init__(self, project_id: str) -> None:
        self._app = firebase_admin.initialize_app(  # pyright: ignore[reportUnknownMemberType]
            options={"projectId": project_id, "httpTimeout": 10}, name="chef-web"
        )

    def verify_id_token(self, token: str) -> Claims:
        try:
            claims = auth.verify_id_token(token, app=self._app)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        except (auth.InvalidIdTokenError, ValueError):
            # No cause: the SDK's messages can quote the token.
            raise InvalidCredentialError("invalid ID token") from None
        return cast(Claims, claims)

    def create_session_cookie(self, id_token: str, lifetime: timedelta) -> str:
        cookie = auth.create_session_cookie(id_token, expires_in=lifetime, app=self._app)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        return cast(str, cookie)

    def verify_session_cookie(self, cookie: str) -> Claims:
        try:
            claims = auth.verify_session_cookie(cookie, app=self._app)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        except (auth.InvalidSessionCookieError, auth.ExpiredSessionCookieError, ValueError):
            raise InvalidCredentialError("invalid session cookie") from None
        return cast(Claims, claims)
