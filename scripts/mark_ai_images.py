"""One-off: mark stored recipe images as AI-generated, without changing their pixels.

New images are marked when they are created (chef_backend.ai_marking). This adds the same
mark to images stored before that, created on or after --since. Runs locally with
Application Default Credentials, and only lists what it would do unless --apply is given:

    gcloud auth application-default login
    uv run python scripts/mark_ai_images.py --project your-gcp-project-id --bucket your-bucket
    uv run python scripts/mark_ai_images.py --project ... --bucket ... --apply

Safe to run again: marked images are skipped. An overwritten image keeps its URL and
download token, and can be restored while the bucket's soft-delete period lasts.
"""

import argparse
import io
from collections import Counter
from datetime import UTC, datetime
from typing import Any

from google.cloud import storage  # pyright: ignore[reportMissingTypeStubs]
from PIL import Image

from chef_backend.ai_marking import mark_jpeg

PREFIX = "recipes/"
# The marking duty covers content generated from this date.
DEFAULT_SINCE = "2026-08-02"


def pixels(jpeg: bytes) -> bytes:
    with Image.open(io.BytesIO(jpeg)) as image:
        return image.tobytes()


def mark_blob(blob: Any, *, apply: bool) -> str:
    """Mark one stored image; returns what happened, for the summary."""
    original: bytes = blob.download_as_bytes(if_generation_match=blob.generation)
    try:
        marked = mark_jpeg(original)
    except ValueError as error:
        return f"skipped: {error}"
    if marked == original:
        return "already marked"
    if pixels(marked) != pixels(original):
        return "skipped: the pixels would change"
    if not apply:
        return "would mark"
    # An overwrite only keeps the properties that are set again. The metadata holds the
    # download token that the image URL may depend on.
    for name in ("metadata", "content_disposition", "cache_control"):
        value = getattr(blob, name)
        if value is not None:
            setattr(blob, name, value)
    # Fails instead of overwriting if the object changed after it was read.
    blob.upload_from_string(
        marked, content_type=blob.content_type, if_generation_match=blob.generation
    )
    return "marked"


def mark_images(bucket: Any, *, since: datetime, apply: bool) -> Counter[str]:
    results: Counter[str] = Counter()
    # A list first: overwriting while paging through the listing could revisit objects.
    for blob in list(bucket.list_blobs(prefix=PREFIX)):
        if blob.content_type != "image/jpeg":
            result = "skipped: not an image/jpeg object"
        elif blob.time_created < since:
            result = "skipped: created before the start date"
        else:
            result = mark_blob(blob, apply=apply)
            print(f"{blob.name}: {result}")
        results[result] += 1
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--project", required=True, help="GCP project ID")
    parser.add_argument("--bucket", required=True, help="Cloud Storage bucket with the images")
    parser.add_argument("--since", default=DEFAULT_SINCE, help="first creation date, YYYY-MM-DD")
    parser.add_argument("--apply", action="store_true", help="overwrite the images")
    args = parser.parse_args()

    since = datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=UTC)
    bucket = storage.Client(project=args.project).bucket(args.bucket)  # pyright: ignore[reportUnknownMemberType]
    for result, count in mark_images(bucket, since=since, apply=args.apply).most_common():
        print(f"{count:4} {result}")


if __name__ == "__main__":
    main()
