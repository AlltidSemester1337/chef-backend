"""AI-generated images carry a machine-readable mark, also those marked afterwards."""

import io
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from xml.etree import ElementTree

import pytest
from mark_ai_images import mark_images
from PIL import Image

from chef_backend.ai_marking import mark_jpeg
from chef_backend.images import to_jpeg

SINCE = datetime(2026, 8, 2, tzinfo=UTC)
# Spelled out, not imported: this is the contract with those who read the images.
SOURCE_TYPE_TAG = "{http://iptc.org/std/Iptc4xmpExt/2008-02-29/}DigitalSourceType"
AI_GENERATED = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"


def encoded(image_format: str = "JPEG", **options: Any) -> bytes:
    output = io.BytesIO()
    Image.linear_gradient("L").convert("RGB").save(output, format=image_format, **options)
    return output.getvalue()


def source_types(jpeg: bytes) -> list[str | None]:
    """The Digital Source Types in the image's XMP, read by Pillow and a real XML parser."""
    with Image.open(io.BytesIO(jpeg)) as image:
        xmp = image.info.get("xmp")
    if xmp is None:
        return []
    root = ElementTree.fromstring(xmp)  # noqa: S314 (our own XML)
    return [element.text for element in root.iter(SOURCE_TYPE_TAG)]


def pixels(jpeg: bytes) -> bytes:
    with Image.open(io.BytesIO(jpeg)) as image:
        return image.tobytes()


# --- New images ----------------------------------------------------------------


@pytest.mark.parametrize(
    "image",
    [
        encoded("PNG"),
        encoded("JPEG"),
        encoded("JPEG", xmp=b"<x:xmpmeta xmlns:x='adobe:ns:meta/'/>"),
    ],
    ids=["png", "jpeg", "jpeg with other xmp"],
)
def test_a_generated_image_is_marked_as_ai_generated(image: bytes) -> None:
    assert source_types(to_jpeg(image)) == [AI_GENERATED]


# --- mark_jpeg -----------------------------------------------------------------


@pytest.mark.parametrize(
    "jpeg",
    [
        encoded(),
        encoded(comment=b"hello"),
        encoded(progressive=True),
    ],
    ids=["plain", "comment", "progressive"],
)
def test_marking_a_jpeg_keeps_its_pixels(jpeg: bytes) -> None:
    marked = mark_jpeg(jpeg)

    assert source_types(jpeg) == []
    assert source_types(marked) == [AI_GENERATED]
    assert pixels(marked) == pixels(jpeg)


def test_existing_exif_is_kept() -> None:
    exif = Image.Exif()
    exif[0x010E] = "a description"

    with Image.open(io.BytesIO(mark_jpeg(encoded(exif=exif)))) as image:
        assert image.getexif()[0x010E] == "a description"


def test_a_marked_jpeg_is_left_alone() -> None:
    marked = mark_jpeg(encoded())

    assert mark_jpeg(marked) == marked
    assert mark_jpeg(to_jpeg(encoded())) == to_jpeg(encoded())


@pytest.mark.parametrize(
    "data",
    [b"", encoded("PNG"), b"\xff\xd8", encoded()[:30], encoded(xmp=b"<other/>")],
    ids=["empty", "png", "only a header", "truncated", "other xmp"],
)
def test_data_that_cannot_be_marked_is_rejected(data: bytes) -> None:
    with pytest.raises(ValueError):
        mark_jpeg(data)


# --- scripts/mark_ai_images.py -------------------------------------------------


@dataclass
class FakeBlob:
    """Like a Cloud Storage object: an upload keeps only properties set on the blob since."""

    name: str
    data: bytes
    time_created: datetime = SINCE
    content_type: str = "image/jpeg"
    generation: int = 7
    metadata: dict[str, str] | None = None
    content_disposition: str | None = None
    cache_control: str | None = None
    uploads: int = 0
    changed: set[str] = field(default_factory=set[str])

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if "changed" in self.__dict__:
            self.changed.add(name)

    def download_as_bytes(self, *, if_generation_match: int) -> bytes:
        assert if_generation_match == self.generation
        return self.data

    def upload_from_string(
        self, data: bytes, *, content_type: str, if_generation_match: int
    ) -> None:
        assert if_generation_match == self.generation
        kept = set(self.changed)
        for name in ("metadata", "content_disposition", "cache_control"):
            if name not in kept:
                setattr(self, name, None)
        self.data, self.content_type = data, content_type
        self.uploads += 1


class FakeBucket:
    def __init__(self, *blobs: FakeBlob) -> None:
        self.blobs = blobs

    def list_blobs(self, *, prefix: str) -> list[FakeBlob]:
        return [blob for blob in self.blobs if blob.name.startswith(prefix)]


def test_the_script_marks_a_stored_image_and_keeps_its_download_token() -> None:
    image = encoded()
    blob = FakeBlob("recipes/a.jpg", image, metadata={"token": "t"}, content_disposition="inline")

    results = mark_images(FakeBucket(blob), since=SINCE, apply=True)

    assert results == {"marked": 1}
    assert source_types(blob.data) == [AI_GENERATED]
    assert pixels(blob.data) == pixels(image)
    assert (blob.metadata, blob.content_disposition) == ({"token": "t"}, "inline")
    assert blob.content_type == "image/jpeg"


def test_the_script_changes_nothing_without_apply() -> None:
    blob = FakeBlob("recipes/a.jpg", encoded())

    assert mark_images(FakeBucket(blob), since=SINCE, apply=False) == {"would mark": 1}
    assert blob.uploads == 0


def test_the_script_can_run_again() -> None:
    blob = FakeBlob("recipes/a.jpg", encoded())
    mark_images(FakeBucket(blob), since=SINCE, apply=True)

    assert mark_images(FakeBucket(blob), since=SINCE, apply=True) == {"already marked": 1}
    assert blob.uploads == 1


@pytest.mark.parametrize(
    "blob",
    [
        FakeBlob("recipes/old.jpg", encoded(), time_created=datetime(2026, 8, 1, tzinfo=UTC)),
        FakeBlob("recipes/clip.mp4", b"video", content_type="video/mp4"),
        FakeBlob("recipes/really-a-png.jpg", encoded("PNG")),
        FakeBlob("videos/a.jpg", encoded()),
    ],
    ids=["before the start date", "not a jpeg object", "not jpeg data", "another folder"],
)
def test_the_script_leaves_other_objects_alone(blob: FakeBlob) -> None:
    results = mark_images(FakeBucket(blob), since=SINCE, apply=True)

    assert blob.uploads == 0
    assert "marked" not in results
