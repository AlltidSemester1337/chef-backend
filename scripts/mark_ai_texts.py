"""One-off: mark stored recipes, variants and chat replies as AI-generated.

New texts are marked when they are saved. This adds aiGenerated: true to texts from --since
or later that have no origin yet. aiModel is left out: which model wrote them is not known.
Run it after the app version that writes the mark is released, so that replies saved by
older versions are included. Take a backup first. Runs locally with Application Default
Credentials, and only counts what it would do unless --apply is given:

    gcloud auth application-default login
    uv run python scripts/mark_ai_texts.py --project your-gcp-project-id
    uv run python scripts/mark_ai_texts.py --project your-gcp-project-id --apply

Safe to run again: texts with an origin are skipped. Only the fields needed for the decision
are read, never the texts themselves, and no user IDs are printed.
"""

import argparse
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from google.api_core.exceptions import NotFound
from google.cloud import firestore

# Collection -> its time field. See .ai/firestore-schema.md in the Android repository.
TIME_FIELDS = {
    "recipes": "updatedAt",
    "variants": "createdAt",
    "chat_history": "createdAt",
    "liked_messages": "likedAt",
}
# The marking duty covers content generated from this date.
DEFAULT_SINCE = "2026-08-02"
TO_MARK = "to mark"


def decide(collection: str, data: Mapping[str, Any], since: datetime) -> str:
    """TO_MARK, or why the document is left alone."""
    if data.get("aiGenerated") is not None:
        return "skipped: has an origin"
    if collection == "chat_history" and data.get("role") != "model":
        return "skipped: written by the user"
    time = data.get(TIME_FIELDS[collection])
    if not isinstance(time, datetime):
        return "skipped: no date"
    if time < since:
        return "skipped: before the start date"
    return TO_MARK


def mark_texts(
    client: firestore.Client, *, since: datetime, apply: bool
) -> Counter[tuple[str, str]]:
    """Counts per collection and result."""
    results: Counter[tuple[str, str]] = Counter()
    for collection, time_field in TIME_FIELDS.items():
        query: Any = client.collection_group(collection).select([time_field, "role", "aiGenerated"])
        # A list first, so that the writes cannot affect the query.
        for snapshot in list(query.stream()):
            result = decide(collection, snapshot.to_dict(), since)
            if result == TO_MARK and apply:
                try:
                    # update, not set: a document deleted in the meantime must stay deleted.
                    snapshot.reference.update({"aiGenerated": True})
                    result = "marked"
                except NotFound:
                    result = "skipped: deleted in the meantime"
            results[collection, result] += 1
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--project", required=True, help="GCP project ID")
    parser.add_argument("--since", default=DEFAULT_SINCE, help="first date, YYYY-MM-DD")
    parser.add_argument("--apply", action="store_true", help="write the marks")
    args = parser.parse_args()

    since = datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=UTC)
    results = mark_texts(firestore.Client(project=args.project), since=since, apply=args.apply)
    for (collection, result), count in sorted(results.items()):
        print(f"{collection:15} {count:5} {result}")


if __name__ == "__main__":
    main()
