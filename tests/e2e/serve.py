"""Starts the recipe web app for the browser tests: `python serve.py [certfile keyfile]`.

Listens on a free port of 127.0.0.1 and prints the port number. Adds one route of the
tests' own, COOKIE_PATH, to the app.
"""

import socket
import sys
from typing import NoReturn

import google.auth
import google.auth._default
import uvicorn
from fastapi import Request, Response

# Sets a cookie like the session cookie and tells whether the browser sent it back.
COOKIE_PATH = "/__e2e__/cookie"
PROBE_COOKIE = "__Host-e2e_probe"


def _cookie_probe(request: Request) -> Response:
    sent = "sent" if PROBE_COOKIE in request.cookies else "not sent"
    response = Response(sent, media_type="text/plain")
    response.set_cookie(PROBE_COOKIE, "1", secure=True, httponly=True, samesite="lax")
    return response


def _no_credentials(*_args: object, **_kwargs: object) -> NoReturn:
    raise RuntimeError("the browser tests must not use Google credentials")


def main() -> None:
    # Before the app is imported, like tests/conftest.py: the emulators need no credentials.
    google.auth.default = _no_credentials
    google.auth._default.default = _no_credentials  # pyright: ignore[reportPrivateUsage]

    from chef_backend.web.main import app

    app.add_api_route(COOKIE_PATH, _cookie_probe)

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    print(listener.getsockname()[1], flush=True)

    certfile, keyfile = sys.argv[1:3] if len(sys.argv) > 2 else (None, None)
    config = uvicorn.Config(
        app,
        ssl_certfile=certfile,
        ssl_keyfile=keyfile,
        log_level="warning",
    )
    uvicorn.Server(config).run(sockets=[listener])


if __name__ == "__main__":
    main()
