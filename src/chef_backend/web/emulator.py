"""Opt-in use of the Firebase Auth emulator, for local runs and tests."""

import os
import re

VARIABLE = "FIREBASE_AUTH_EMULATOR_HOST"


def auth_emulator_origin(environment: str) -> str | None:
    """The emulator's origin if FIREBASE_AUTH_EMULATOR_HOST is set, otherwise None.

    Read from the process environment, not from .env: the Firebase Admin SDK reads it there,
    and with it set accepts unsigned tokens. So in prod the service refuses to start instead
    of ignoring it.
    """
    host = os.environ.get(VARIABLE)
    if not host:
        return None
    if environment.strip().lower() == "prod":
        raise RuntimeError(f"{VARIABLE} must not be set in prod")
    # It ends up in the Content-Security-Policy, so nothing but a host and a port.
    if not re.fullmatch(r"[A-Za-z0-9.-]+:[0-9]{1,5}", host):
        raise RuntimeError(f"{VARIABLE} must be host:port")
    return f"http://{host}"
