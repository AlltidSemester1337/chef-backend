"""The pages a visitor without an account sees, in real browsers."""

import re

from playwright.sync_api import Page, expect


def test_start_page_lists_the_public_recipes(page: Page) -> None:
    page.goto("/")

    expect(page.get_by_role("heading", level=3)).to_have_text(["Tomato soup", "Lentil salad"])
    expect(page.get_by_text("Community stew")).to_have_count(0)


def test_a_public_recipe_opens_from_the_start_page(page: Page) -> None:
    page.goto("/")

    page.get_by_role("link", name="Tomato soup").click()

    expect(page).to_have_url(re.compile(r"/r/e2e-public-soup$"))
    expect(page.get_by_role("heading", level=1)).to_have_text("Tomato soup")
    expect(page.get_by_role("listitem").filter(has_text="500 g tomatoes")).to_be_visible()


def test_an_unknown_page_is_not_found(page: Page) -> None:
    # A dot cannot be part of a recipe id. A well-formed unknown id asks for sign-in instead,
    # so that visitors cannot tell which recipes exist.
    response = page.goto("/r/no.such.recipe")

    assert response is not None and response.status == 404
    expect(page.get_by_role("heading", level=1)).to_have_text("We couldn\u2019t find that page")


def test_a_non_public_recipe_asks_for_sign_in(page: Page) -> None:
    response = page.goto("/r/e2e-shared-stew")

    assert response is not None and response.status == 401
    expect(page.get_by_role("heading", level=1)).to_have_text("Sign in to see this recipe")
    expect(page.get_by_text("Community stew")).to_have_count(0)
