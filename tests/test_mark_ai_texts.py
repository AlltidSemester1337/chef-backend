"""scripts/mark_ai_texts.py: which stored texts get marked, and that nothing else changes.

The Firestore tests are skipped unless FIRESTORE_EMULATOR_HOST is set (see
tests/test_quota_firestore.py).
"""

import os
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from google.cloud import firestore
from mark_ai_texts import TO_MARK, decide, mark_texts

SINCE = datetime(2026, 8, 2, tzinfo=UTC)
BEFORE = SINCE - timedelta(microseconds=1)

needs_emulator = pytest.mark.skipif(
    "FIRESTORE_EMULATOR_HOST" not in os.environ, reason="needs the Firestore emulator"
)


@pytest.mark.parametrize(
    ("collection", "data"),
    [
        ("recipes", {"updatedAt": SINCE}),
        ("recipes", {"updatedAt": SINCE, "aiGenerated": None}),
        ("variants", {"createdAt": SINCE}),
        ("chat_history", {"createdAt": SINCE, "role": "model"}),
        ("liked_messages", {"likedAt": SINCE}),
    ],
)
def test_texts_without_an_origin_are_marked(collection: str, data: dict[str, Any]) -> None:
    assert decide(collection, data, SINCE) == TO_MARK


@pytest.mark.parametrize(
    ("collection", "data"),
    [
        ("recipes", {"updatedAt": SINCE, "aiGenerated": True}),
        ("recipes", {"updatedAt": SINCE, "aiGenerated": False}),
        ("recipes", {"updatedAt": BEFORE}),
        ("recipes", {}),
        ("recipes", {"updatedAt": "2026-10-01T00:00:00Z"}),
        ("chat_history", {"createdAt": SINCE, "role": "user"}),
        ("chat_history", {"createdAt": SINCE}),
    ],
)
def test_other_texts_are_left_alone(collection: str, data: dict[str, Any]) -> None:
    assert decide(collection, data, SINCE).startswith("skipped")


@needs_emulator
def test_a_dry_run_changes_nothing_and_apply_only_adds_the_mark() -> None:
    # A project of its own: the script goes through every document.
    client = firestore.Client(project=f"demo-{uuid.uuid4().hex[:12]}")
    unmarked: dict[str, dict[str, Any]] = {
        "recipes/new": {"title": "Soup", "updatedAt": SINCE},
        "recipes/new/variants/v1": {"label": "Mild", "createdAt": SINCE},
        "users/u1/chat_history/reply": {
            "role": "model",
            "parts": [{"text": "Try soup."}],
            "createdAt": SINCE,
        },
        "users/u1/liked_messages/l1": {"text": "Try soup.", "likedAt": SINCE},
    }
    others: dict[str, dict[str, Any]] = {
        "recipes/old": {"title": "Stew", "updatedAt": BEFORE},
        "recipes/known": {
            "updatedAt": SINCE,
            "aiGenerated": True,
            "aiModel": "vendor/some-model",
        },
        "users/u1/chat_history/question": {"role": "user", "createdAt": SINCE},
    }
    for path, data in (unmarked | others).items():
        client.document(path).set(data)

    def stored() -> dict[str, Any]:
        return {path: client.document(path).get().to_dict() for path in unmarked | others}

    dry_run = mark_texts(client, since=SINCE, apply=False)
    assert stored() == unmarked | others
    assert {c: n for (c, result), n in dry_run.items() if result == TO_MARK} == {
        "recipes": 1,
        "variants": 1,
        "chat_history": 1,
        "liked_messages": 1,
    }

    applied = mark_texts(client, since=SINCE, apply=True)
    assert sum(n for (_, result), n in applied.items() if result == "marked") == 4
    marked = {path: data | {"aiGenerated": True} for path, data in unmarked.items()}
    assert stored() == marked | others

    again = mark_texts(client, since=SINCE, apply=True)
    assert all(result.startswith("skipped") for _, result in again)
