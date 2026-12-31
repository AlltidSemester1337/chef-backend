"""The public recipe pages (chef_backend.web), with a fake repository."""

import hashlib
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

import pytest
from fastapi.testclient import TestClient
from jinja2 import Environment, PackageLoader, StrictUndefined

from chef_backend.main import create_app as create_api_app
from chef_backend.recipes.models import Recipe, RecipeVariant
from chef_backend.web.catalog import (
    CACHE_SECONDS,
    MAX_PUBLIC_RECIPES,
    PublicCatalog,
    parse_recipe_ids,
)
from chef_backend.web.config import WebSettings
from chef_backend.web.main import PRIVACY_URL, create_app
from chef_backend.web.pages import recipe_page, safe_image_url

BUCKET = "demo-chef.firebasestorage.app"
IMAGE_URL = f"https://firebasestorage.googleapis.com/v0/b/{BUCKET}/o/recipes%2Fabc.jpg?alt=media"
OWNER_UID = "synthetic-owner-uid"
PRIVACY_LINK = f'<a href="{PRIVACY_URL}">Privacy policy</a>'


@pytest.fixture(autouse=True)
def no_emulator(monkeypatch: pytest.MonkeyPatch) -> None:
    # The whole suite may run next to the Auth emulator; these tests describe the service
    # without it.
    monkeypatch.delenv("FIREBASE_AUTH_EMULATOR_HOST", raising=False)


def make_recipe(recipe_id: str = "soup", **fields: Any) -> Recipe:
    return Recipe.model_validate(
        {
            "id": recipe_id,
            "uid": OWNER_UID,
            "title": "Tomato soup",
            "summary": "A warm soup.",
            "servings": "4",
            "prepTime": "10 minutes",
            "cookingTime": "25 minutes",
            "difficulty": "EASY",
            "imageUrl": IMAGE_URL,
            "isFavourite": True,
            "ingredients": [{"name": "tomatoes", "quantity": "500", "unit": "g"}],
            "instructions": ["Chop.", "Simmer."],
            "tipsAndTricks": "Add basil.",
            "aiGenerated": True,
            "aiModel": "synthetic-model",
        }
        | fields
    )


@dataclass
class FakeRepository:
    recipes: list[Recipe] = field(default_factory=lambda: [make_recipe()])
    reads: list[str] = field(default_factory=list[str])
    error: Exception | None = None

    def get(self, recipe_id: str) -> Recipe | None:
        self.reads.append(recipe_id)
        if self.error:
            raise self.error
        return next((r for r in self.recipes if r.id == recipe_id), None)

    def list_by_owner(self, uid: str) -> list[Recipe]:
        raise AssertionError("the public pages only read single recipes")

    def list_community(self) -> list[Recipe]:
        raise AssertionError("the public pages only read single recipes")

    def list_variants(self, recipe_id: str) -> list[RecipeVariant]:
        raise AssertionError("the public pages only read single recipes")


def client_for(repository: FakeRepository, ids: str = "soup", **settings: Any) -> TestClient:
    values: dict[str, Any] = {"public_recipe_ids": ids, "storage_bucket": BUCKET} | settings
    return TestClient(create_app(WebSettings(**values), lambda: repository))


class Tags(HTMLParser):
    def __init__(self, html: str) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.feed(html)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))

    def meta(self, key: str) -> str | None:
        for tag, attrs in self.tags:
            if tag == "meta" and key in (attrs.get("name"), attrs.get("property")):
                return attrs.get("content")
        return None

    def names(self) -> set[str]:
        return {tag for tag, _ in self.tags}


def test_recipe_page_shows_the_recipe() -> None:
    response = client_for(FakeRepository()).get("/r/soup")

    assert response.status_code == 200
    for text in (
        "Tomato soup",
        "A warm soup.",
        "Servings",
        "10 minutes",
        "25 minutes",
        "Easy",
        "<strong>500 g</strong> tomatoes",
        "Simmer.",
        "Add basil.",
        "AI-generated recipe",
        "AI-generated image",
    ):
        assert text in response.text


@pytest.mark.parametrize(
    ("stored", "shown"),
    [
        (
            "- - Storage: Keep it cold.\n- - Leftover ideas:\n- - Grain bowl: add rice.",
            ["Storage: Keep it cold.", "Leftover ideas:", "Grain bowl: add rice."],
        ),
        (
            "* Salt early.\n\n•Rest it.\n- • * Serve warm.",
            ["Salt early.", "Rest it.", "Serve warm."],
        ),
        ("Salt early.\nRest it.\n\nServe warm.", ["Salt early.", "Rest it.", "Serve warm."]),
        ("- Keep it cold\n  for two days.\n- Reheat.", ["Keep it cold for two days.", "Reheat."]),
        ("Add basil.", ["Add basil."]),
        ("- - Add basil.", ["Add basil."]),
        ("", []),
        (" \n- \n- - \n", []),
        (
            "- Bake 20-25 minutes in a sugar-free glaze.\n-5 °C is cold enough.",
            ["Bake 20-25 minutes in a sugar-free glaze. -5 °C is cold enough."],
        ),
        (
            "Bake 20-25 minutes.\n**Note:** semi-soft.",
            ["Bake 20-25 minutes.", "**Note:** semi-soft."],
        ),
    ],
)
def test_tips_are_split_without_bullets(stored: str, shown: list[str]) -> None:
    assert recipe_page(make_recipe(tipsAndTricks=stored), BUCKET).tips == shown


def test_several_tips_are_a_list_and_one_is_a_paragraph() -> None:
    several = make_recipe(tipsAndTricks="- - Salt early.\n- - Rest it.")

    text = client_for(FakeRepository([several])).get("/r/soup").text

    assert '<ul class="tips" role="list">' in text
    assert "<p>Salt early.</p>" in text
    assert "- -" not in text
    single = client_for(FakeRepository()).get("/r/soup").text
    assert "<p>Add basil.</p>" in single
    assert 'class="tips"' not in single
    empty = client_for(FakeRepository([make_recipe(tipsAndTricks="- ")])).get("/r/soup").text
    assert "Tips and tricks" not in empty


def test_link_preview_tags() -> None:
    page = Tags(client_for(FakeRepository()).get("/r/soup").text)

    assert page.meta("og:title") == page.meta("twitter:title") == "Tomato soup"
    assert page.meta("og:description") == page.meta("twitter:description") == "A warm soup."
    assert page.meta("og:image") == page.meta("twitter:image") == IMAGE_URL
    assert page.meta("twitter:card") == "summary_large_image"
    assert page.meta("robots") == "noindex"


def test_who_created_the_recipe_is_not_in_the_output() -> None:
    client = client_for(FakeRepository())

    for path in ("/", "/r/soup"):
        text = client.get(path).text
        assert OWNER_UID not in text
        assert "synthetic-model" not in text


@pytest.mark.parametrize("origin", [False, None])
def test_recipe_text_of_unknown_or_human_origin_is_not_labelled(origin: bool | None) -> None:
    repository = FakeRepository([make_recipe(aiGenerated=origin)])

    assert "AI-generated recipe" not in client_for(repository).get("/r/soup").text


def test_missing_fields_are_left_out() -> None:
    bare = Recipe.model_validate({"id": "bare", "title": "Bare recipe"})
    client = client_for(FakeRepository([bare]), ids="bare")

    response = client.get("/r/bare")

    assert response.status_code == 200
    page = Tags(response.text)
    assert not page.names() & {"img", "dl", "h2", "ol"}
    assert page.meta("og:image") is None
    assert page.meta("twitter:card") == "summary"
    assert page.meta("og:description") == "A recipe from Chef."
    assert "AI-generated" not in response.text
    assert "None" not in response.text
    assert client.get("/").status_code == 200


def test_hostile_recipe_text_is_escaped() -> None:
    attack = '"><script>alert(1)</script>{{ 1234*4321 }}'
    hostile = make_recipe(
        title=attack,
        summary=attack,
        servings=attack,
        tipsAndTricks=attack,
        ingredients=[{"name": attack}],
        instructions=[attack],
    )
    client = client_for(FakeRepository([hostile]))

    for path in ("/", "/r/soup"):
        response = client.get(path)
        assert "<script" not in response.text
        assert "&lt;script&gt;" in response.text
        assert "script" not in Tags(response.text).names()
        assert "5332114" not in response.text


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example/recipes/abc.jpg",
        f"http://firebasestorage.googleapis.com/v0/b/{BUCKET}/o/recipes%2Fabc.jpg",
        "https://firebasestorage.googleapis.com/v0/b/other-bucket/o/recipes%2Fabc.jpg",
        f"https://firebasestorage.googleapis.com.evil.example/v0/b/{BUCKET}/o/a.jpg",
        f"https://user@storage.googleapis.com/{BUCKET}/recipes/abc.jpg",
        f"https://storage.googleapis.com/{BUCKET}/../other-bucket/abc.jpg",
        f"https://storage.googleapis.com/{BUCKET}/%2e%2e/other-bucket/abc.jpg",
        f"https://storage.googleapis.com/{BUCKET}/a.jpg\n",
        f'https://storage.googleapis.com/{BUCKET}/a.jpg" onerror="x',
        "javascript:alert(1)",
        "data:image/png;base64,AAAA",
    ],
)
def test_foreign_image_url_is_dropped(url: str) -> None:
    client = client_for(FakeRepository([make_recipe(imageUrl=url)]))

    for path in ("/", "/r/soup"):
        page = Tags(client.get(path).text)
        assert "img" not in page.names()
        assert page.meta("og:image") is None


@pytest.mark.parametrize(
    "url",
    [
        IMAGE_URL,
        f"{IMAGE_URL}&token=0000-1111",
        f"https://storage.googleapis.com/{BUCKET}/recipes/abc.jpg",
    ],
)
def test_own_bucket_image_url_is_kept(url: str) -> None:
    assert safe_image_url(url, BUCKET) == url


def test_without_a_bucket_no_image_is_shown() -> None:
    response = client_for(FakeRepository(), storage_bucket=None).get("/r/soup")

    assert "<img" not in response.text
    assert "img-src 'none'" in response.headers["content-security-policy"]


@pytest.mark.parametrize(
    "path",
    [
        "/r/unlisted",
        "/r/bad%20id",
        "/r/a.b",
        "/r/" + "x" * 500,
        "/r/soup%2Fvariants",
        "/r/soup/",
        "/r/",
        "/r/gone",
        "/nothing",
        "/v1/recipes",
        "/v1/me",
        "/mcp",
        "/docs",
        "/openapi.json",
        "/health",
    ],
)
def test_everything_else_is_the_same_404_page(path: str) -> None:
    client = client_for(FakeRepository(), ids="soup,gone")

    response = client.get(path, follow_redirects=False)

    assert response.status_code == 404
    assert response.text == client.get("/r/unlisted").text
    assert "find that page" in response.text


def test_unlisted_and_malformed_ids_are_never_read() -> None:
    # "private" exists and is shared in the app, which does not make it public.
    repository = FakeRepository([make_recipe(), make_recipe("private")])
    client = client_for(repository, ids="soup, bad/id, ..")

    for path in ("/r/private", "/r/unknown", "/r/bad%2Fid", "/r/a.b"):
        assert client.get(path).status_code == 404
    assert repository.reads == []

    client.get("/")
    assert repository.reads == ["soup"]


def test_no_recipe_is_public_by_default() -> None:
    assert WebSettings.model_fields["public_recipe_ids"].default == ""
    repository = FakeRepository()
    client = client_for(repository, ids="")

    assert client.get("/r/soup").status_code == 404
    start = client.get("/")
    assert start.status_code == 200
    assert "Recipes to try" not in start.text
    assert "docs/beta.md" in start.text
    assert repository.reads == []


def test_start_page_lists_the_recipes_in_order() -> None:
    repository = FakeRepository([make_recipe("a", title="Alpha"), make_recipe("b", title="Beta")])

    text = client_for(repository, ids="b,a,gone").get("/").text

    assert text.index('href="/r/b"') < text.index('href="/r/a"')
    assert "/r/gone" not in text


def test_id_list_is_cleaned_and_capped() -> None:
    assert parse_recipe_ids(" a ,,b,a, c/d ,") == ("a", "b")
    assert len(parse_recipe_ids(",".join(f"r{n}" for n in range(50)))) == MAX_PUBLIC_RECIPES


def test_reads_are_cached_for_a_while() -> None:
    now = 0.0
    repository = FakeRepository()
    catalog = PublicCatalog(("soup", "gone"), lambda: repository, clock=lambda: now)

    for _ in range(3):
        catalog.get("soup")
        catalog.get("gone")
    assert repository.reads == ["soup", "gone"]

    now = CACHE_SECONDS + 1
    catalog.get("soup")
    assert repository.reads == ["soup", "gone", "soup"]


def test_a_failed_read_is_not_cached() -> None:
    repository = FakeRepository(error=TimeoutError("slow"))
    client = client_for(repository)

    response = client.get("/r/soup")
    assert response.status_code == 503
    assert PRIVACY_LINK in response.text
    assert response.headers["cache-control"] == "no-store"
    assert "slow" not in response.text
    start = client.get("/")
    assert start.status_code == 200
    assert start.headers["cache-control"] == "no-store"

    repository.error = None
    assert client.get("/r/soup").status_code == 200


@pytest.mark.parametrize(
    ("path", "status", "cache"),
    [
        ("/", 200, "public, max-age=300"),
        ("/r/soup", 200, "public, max-age=300"),
        ("/r/unlisted", 404, "public, max-age=60"),
        ("/style.css", 200, "public, max-age=3600"),
        ("/robots.txt", 200, "public, max-age=3600"),
        ("/favicon.ico", 204, "public, max-age=3600"),
    ],
)
def test_headers(path: str, status: int, cache: str) -> None:
    client = client_for(FakeRepository())

    for method in ("GET", "HEAD"):
        response = client.request(method, path)
        assert response.status_code == status
        assert response.headers["cache-control"] == cache
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["referrer-policy"] == "no-referrer"
        assert response.headers["x-robots-tag"] == "noindex"
        assert "set-cookie" not in response.headers
        assert response.headers["content-security-policy"] == (
            "default-src 'none'; style-src 'self'; font-src 'self'; "
            f"img-src https://firebasestorage.googleapis.com/v0/b/{BUCKET}/o/ "
            f"https://storage.googleapis.com/{BUCKET}/; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        )


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
def test_only_get_and_head(method: str) -> None:
    client = client_for(FakeRepository())

    for path in ("/", "/r/soup"):
        response = client.request(method, path)
        assert response.status_code == 405
        assert response.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize("path", ["/", "/r/soup", "/r/unlisted"])
def test_every_page_links_to_the_privacy_policy(path: str) -> None:
    assert PRIVACY_LINK in client_for(FakeRepository()).get(path).text


def test_robots_lets_preview_bots_read_the_pages() -> None:
    text = client_for(FakeRepository()).get("/robots.txt").text

    assert "Allow: /" in text
    assert "Disallow" not in text


def test_no_scripts_or_third_party_resources() -> None:
    client = client_for(FakeRepository())

    for path in ("/", "/r/soup"):
        for tag, attrs in Tags(client.get(path).text).tags:
            assert tag not in {"script", "iframe", "form"}
            assert "style" not in attrs
            if tag == "link":
                assert (attrs["href"] or "").startswith("/style.css?v=")
    css = client.get("/style.css").text
    assert "@import" not in css
    # The stylesheet loads nothing but our own fonts.
    urls = re.findall(r"url\(([^)]*)\)", css)
    assert urls
    assert all(url.startswith('"/fonts/') for url in urls)


def test_production_refuses_to_start_without_a_project() -> None:
    def broken() -> FakeRepository:
        raise RuntimeError("CHEF_GCP_PROJECT_ID must be set")

    app = create_app(WebSettings(environment="prod"), broken)

    with pytest.raises(RuntimeError), TestClient(app):
        pass


def test_starts_alone_without_secrets_and_without_the_api(tmp_path: os.PathLike[str]) -> None:
    # A clean process: no CHEF_ setting, no .env, and none of the API's modules.
    script = """
import sys
from fastapi.testclient import TestClient
from chef_backend.web.main import app

with TestClient(app) as client:
    assert client.get("/").status_code == 200
    assert client.get("/r/anything").status_code == 404
loaded = [m for m in sys.modules if m.startswith("chef_backend.")]
allowed = ("chef_backend.web", "chef_backend.recipes")
assert all(m.startswith(allowed) for m in loaded), loaded
paths = {route.path for route in app.routes}
expected = {"/", "/r/{recipe_id}", "/style.css", "/fonts/{name}", "/robots.txt", "/favicon.ico"}
assert paths == expected, paths
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CHEF_", "GOOGLE_"))}

    result = subprocess.run(  # noqa: S603 - our own interpreter and a fixed script
        [sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr


def test_the_api_has_none_of_the_public_pages() -> None:
    client = TestClient(create_api_app())

    for path in ("/", "/r/soup", "/style.css", "/robots.txt"):
        assert client.get(path).status_code == 404
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/health").status_code == 200


def font_urls(client: TestClient) -> list[str]:
    return re.findall(r'url\("(/fonts/[^"]+)"\)', client.get("/style.css").text)


def test_the_fonts_are_served_by_us_and_kept_by_the_browser() -> None:
    client = client_for(FakeRepository())

    urls = font_urls(client)

    assert len(urls) == 4
    for url in urls:
        # The content's digest is in the name, so a changed file gets a new address.
        assert re.fullmatch(r"/fonts/figtree-[a-z]+\.[0-9a-f]{12}\.woff2", url)
        for method in ("GET", "HEAD"):
            response = client.request(method, url)
            assert response.status_code == 200
            assert response.headers["content-type"] == "font/woff2"
            assert response.headers["cache-control"] == "public, max-age=31536000, immutable"
            assert response.headers["x-content-type-options"] == "nosniff"
        assert client.get(url).content.startswith(b"wOF2")


def test_the_font_licence_is_served_with_the_fonts() -> None:
    response = client_for(FakeRepository()).get("/fonts/OFL.txt")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "The Figtree Project Authors" in response.text
    assert "SIL OPEN FONT LICENSE Version 1.1" in response.text


@pytest.mark.parametrize(
    "path", ["/fonts/figtree-regular.woff2", "/fonts/nothing", "/fonts/..%2Fmain.py"]
)
def test_only_the_fonts_are_served_from_the_font_address(path: str) -> None:
    assert client_for(FakeRepository()).get(path).status_code == 404


def test_a_new_stylesheet_gets_a_new_address() -> None:
    client = client_for(FakeRepository())

    links = [a for tag, a in Tags(client.get("/").text).tags if tag == "link"]

    css = client.get(links[0]["href"] or "")
    assert css.status_code == 200
    digest = hashlib.sha256(css.content).hexdigest()[:12]
    assert links[0]["href"] == f"/style.css?v={digest}"


def test_ingredients_and_instructions_are_tabs_without_javascript() -> None:
    page = Tags(client_for(FakeRepository()).get("/r/soup").text)

    assert "script" not in page.names()
    radios = [a for tag, a in page.tags if tag == "input"]
    assert [a["type"] for a in radios] == ["radio", "radio"]
    assert len({a["name"] for a in radios}) == 1
    # Ingredients is the tab that is open first.
    assert ["checked" in a for a in radios] == [True, False]
    labels = [a["for"] for tag, a in page.tags if tag == "label"]
    assert labels == [a["id"] for a in radios]
    assert ("div", "group", "Recipe sections") in [
        (tag, a.get("role"), a.get("aria-label")) for tag, a in page.tags
    ]


def test_both_tabs_are_printed_with_their_headings() -> None:
    client = client_for(FakeRepository())

    text = client.get("/r/soup").text
    css = client.get("/style.css").text

    assert '<h2 class="visually-hidden">Ingredients</h2>' in text
    assert '<h2 class="visually-hidden">Instructions</h2>' in text
    printed = css[css.index("@media print") :]
    assert ".tabs-panels > .tabs-panel { display: block !important; }" in printed


@pytest.mark.parametrize(
    ("field", "heading"), [("instructions", "Ingredients"), ("ingredients", "Instructions")]
)
def test_one_of_the_two_needs_no_tabs(field: str, heading: str) -> None:
    empty: dict[str, Any] = {field: []}
    client = client_for(FakeRepository([make_recipe(**empty)]))

    text = client.get("/r/soup").text

    assert f"<h2>{heading}</h2>" in text
    assert "<input" not in text
    assert "Servings: 4" in text


@pytest.mark.parametrize(
    ("prep", "cooking", "shown"),
    [
        ("10 minutes", "25 minutes", "Prep 10 minutes, cook 25 minutes"),
        ("10 minutes", "", "Prep 10 minutes"),
        (" ", "25 minutes", "Cook 25 minutes"),
        ("", "", ""),
    ],
)
def test_times_are_one_line_as_in_the_app(prep: str, cooking: str, shown: str) -> None:
    assert recipe_page(make_recipe(prepTime=prep, cookingTime=cooking), BUCKET).times == shown


@pytest.mark.parametrize(
    ("stored", "shown"),
    [("4", "Servings: 4"), ("4 servings", "4 servings"), (" 1 Serving", "1 Serving"), ("", "")],
)
def test_servings_are_named_once(stored: str, shown: str) -> None:
    assert recipe_page(make_recipe(servings=stored), BUCKET).servings == shown


@pytest.mark.parametrize("path", ["/", "/r/soup", "/r/unlisted"])
def test_the_bottom_navigation_is_not_shown_yet(path: str) -> None:
    assert "<nav" not in client_for(FakeRepository()).get(path).text


def test_the_bottom_navigation_is_ready_to_be_shown() -> None:
    templates = Environment(
        loader=PackageLoader("chef_backend.web", "templates"),
        autoescape=True,
        undefined=StrictUndefined,
    )

    html = templates.get_template("bottom_nav.html").render(current="collections")

    links = [a for tag, a in Tags(html).tags if tag == "a"]
    assert [a["href"] for a in links] == ["/", "/generate", "/collections"]
    assert [a.get("aria-current") for a in links] == [None, None, "page"]


@pytest.mark.parametrize("path", ["/", "/r/soup", "/r/unlisted"])
def test_no_inline_styles_or_handlers(path: str) -> None:
    for _, attrs in Tags(client_for(FakeRepository()).get(path).text).tags:
        assert not [name for name in attrs if name == "style" or name.startswith("on")]
