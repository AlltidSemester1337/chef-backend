"""Machine-readable marking of AI-generated images (EU AI Act, article 50(2)).

The mark is the IPTC property Digital Source Type, stored as XMP metadata in the JPEG.
It is a widely read convention, but plain metadata: anyone can strip it.
https://cv.iptc.org/newscodes/digitalsourcetype/
"""

DIGITAL_SOURCE_TYPE = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"

AI_GENERATED_XMP = (
    '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
    '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
    '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    '<rdf:Description rdf:about=""'
    ' xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/">'
    f"<Iptc4xmpExt:DigitalSourceType>{DIGITAL_SOURCE_TYPE}</Iptc4xmpExt:DigitalSourceType>"
    "</rdf:Description></rdf:RDF></x:xmpmeta>"
    '<?xpacket end="r"?>'
).encode()

_START_OF_IMAGE = b"\xff\xd8"
_APP0 = 0xE0
_APP1 = 0xE1
_START_OF_SCAN = 0xDA
_XMP_HEADER = b"http://ns.adobe.com/xap/1.0/\x00"
_EXIF_HEADER = b"Exif\x00\x00"


def mark_jpeg(jpeg: bytes) -> bytes:
    """Add the mark to an existing JPEG without re-encoding it: the pixels stay identical.

    Returns the data unchanged if it is already marked. Raises ValueError if it is not a
    JPEG, or already has other XMP metadata (a file may only have one XMP segment).
    """
    if not jpeg.startswith(_START_OF_IMAGE):
        raise ValueError("not a JPEG")
    insert_at = position = len(_START_OF_IMAGE)
    while True:
        # Each segment: 0xFF, marker, two-byte length (which counts itself), payload.
        header = jpeg[position : position + 4]
        if len(header) < 4 or header[0] != 0xFF:
            raise ValueError("malformed JPEG")
        marker = header[1]
        if marker == _START_OF_SCAN:
            break
        end = position + 2 + int.from_bytes(header[2:])
        payload = jpeg[position + 4 : end]
        if marker == _APP1 and payload.startswith(_XMP_HEADER):
            if DIGITAL_SOURCE_TYPE.encode() in payload:
                return jpeg
            raise ValueError("has other XMP metadata")
        # JFIF and Exif must come first in the file, so the mark goes after them.
        if marker == _APP0 or (marker == _APP1 and payload.startswith(_EXIF_HEADER)):
            insert_at = end
        position = end
    content = _XMP_HEADER + AI_GENERATED_XMP
    segment = bytes([0xFF, _APP1]) + (len(content) + 2).to_bytes(2) + content
    return jpeg[:insert_at] + segment + jpeg[insert_at:]
