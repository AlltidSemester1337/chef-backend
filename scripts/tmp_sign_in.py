from conftest import SHARED_RECIPE_ID
from e2e_support import EmulatorUser
from playwright.sync_api import Page, expect


def test_tmp_sign_in_through_the_real_page(page: Page, verified_user: EmulatorUser) -> None:
    page.on("console", lambda message: print("console:", message.text))
    page.goto(f"/r/{SHARED_RECIPE_ID}")
    page.get_by_label("Email").fill(verified_user.email)
    page.get_by_label("Password").fill(verified_user.password)
    page.get_by_role("button", name="Sign in").click()
    expect(page.get_by_role("heading", level=1)).to_have_text("Community stew", timeout=20000)
    page.goto("/")
    expect(page.get_by_role("button", name="Sign out")).to_be_visible()
