"""What the harness promises the tests, checked in each browser."""

from e2e_support import emulator_host
from playwright.sync_api import Page, expect
from serve import COOKIE_PATH


def test_the_browser_keeps_a_cookie_like_the_session_cookie(page: Page) -> None:
    page.goto(COOKIE_PATH)
    expect(page.locator("body")).to_have_text("not sent")

    page.reload()

    expect(page.locator("body")).to_have_text("sent")


def test_the_sign_in_page_can_call_the_auth_emulator(page: Page) -> None:
    page.goto("/r/e2e-private-stew")

    # The same URL form as the Firebase SDK uses against the emulator.
    ready = page.evaluate(
        "url => fetch(url).then(response => response.json())",
        f"http://{emulator_host('FIREBASE_AUTH_EMULATOR_HOST')}/",
    )

    assert ready["authEmulator"]["ready"] is True
