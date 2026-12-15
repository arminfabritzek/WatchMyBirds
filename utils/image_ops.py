from pathlib import Path
from typing import TYPE_CHECKING
from xml.sax.saxutils import escape as _xml_escape

import cv2
import numpy as np

if TYPE_CHECKING:
    from core.event_metadata import EventMetadata

# laplacian_sharpness() downsamples to this long-side first: bigger crops have
# more raw Laplacian variance at the same perceptual sharpness, so a fixed
# resolution makes scores comparable across crop sizes.
_SHARPNESS_REF_LONG_SIDE = 256


def resize_model_input(
    image: np.ndarray,
    *,
    width: int,
    height: int,
) -> np.ndarray:
    """Resize an in-memory image for a model while preserving channel order."""

    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)


def resize_square_crop(crop: np.ndarray, size: int) -> np.ndarray:
    """Resize a square crop to ``size``, shrinking or enlarging smoothly."""
    # INTER_AREA enlarges like nearest-neighbour, which makes small birds blocky.
    interpolation = cv2.INTER_AREA if crop.shape[0] >= size else cv2.INTER_CUBIC
    return cv2.resize(crop, (size, size), interpolation=interpolation)


def create_square_crop(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    margin_percent: float = 0.2,
    pad_color: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """
    Creates a square crop centered on the object defined by bbox, adding padding if necessary
    so that the output is always a full square with the object centered.

    Args:
        image (np.ndarray): The source image.
        bbox (tuple): Bounding box as (x1, y1, x2, y2).
        margin_percent (float): Extra margin percentage to add around the bbox.
        pad_color (tuple): Color for padding (default is black).

    Returns:
        np.ndarray: The square cropped image.
    """
    bx1, by1, bx2, by2 = bbox
    cx = (bx1 + bx2) / 2
    cy = (by1 + by2) / 2
    bbox_width = bx2 - bx1
    bbox_height = by2 - by1
    bbox_side = max(bbox_width, bbox_height)
    new_side = int(bbox_side * (1 + margin_percent))
    desired_x1 = int(cx - new_side / 2)
    desired_y1 = int(cy - new_side / 2)
    desired_x2 = desired_x1 + new_side
    desired_y2 = desired_y1 + new_side
    image_h, image_w = image.shape[:2]
    crop_x1 = max(0, desired_x1)
    crop_y1 = max(0, desired_y1)
    crop_x2 = min(image_w, desired_x2)
    crop_y2 = min(image_h, desired_y2)
    crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
    pad_left = crop_x1 - desired_x1
    pad_top = crop_y1 - desired_y1
    pad_right = desired_x2 - crop_x2
    pad_bottom = desired_y2 - crop_y2
    square_crop = cv2.copyMakeBorder(
        crop,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=pad_color,
    )
    return square_crop


def context_crop_box(
    width: int,
    height: int,
    bbox: tuple[float, float, float, float],
    *,
    margin: float = 0.35,
    aspect: float = 4 / 3,
    min_width: int = 320,
) -> tuple[int, int, int, int]:
    """Pixel box ``(x1, y1, x2, y2)`` around a fractional bbox ``(x, y, w, h)``.

    The box keeps ``aspect``, adds ``margin`` of the bird's size as context,
    is at least ``min_width`` wide (a tiny bird keeps some surroundings rather
    than being blown up), and is shifted, not padded, to stay inside the image.
    The whole bird box always stays inside the crop.
    """
    bx, by, bw, bh = (float(value) for value in bbox)
    center_x = (bx + bw / 2) * width
    center_y = (by + bh / 2) * height
    crop_w = max(bw * width * (1 + margin), bh * height * (1 + margin) * aspect)
    crop_w = max(crop_w, float(min_width))
    crop_h = crop_w / aspect
    if crop_w > width:
        crop_w, crop_h = float(width), width / aspect
    if crop_h > height:
        crop_w, crop_h = min(height * aspect, float(width)), float(height)
    # A bird larger than the frame allows at ``aspect`` is never cut off; the
    # crop then leaves the aspect and the page letterboxes it.
    crop_w = max(crop_w, min(float(width), bw * width))
    crop_h = max(crop_h, min(float(height), bh * height))
    x1 = min(max(center_x - crop_w / 2, 0.0), width - crop_w)
    y1 = min(max(center_y - crop_h / 2, 0.0), height - crop_h)
    return round(x1), round(y1), round(x1 + crop_w), round(y1 + crop_h)


def encode_context_crop(
    image_path: str | Path,
    bbox: tuple[float, float, float, float],
    *,
    max_width: int = 1280,
    quality: int = 86,
) -> bytes | None:
    """WebP of the bird with context at the source's own resolution.

    Never upscales: a small crop stays small and the browser scales it once.
    Returns ``None`` when the image cannot be read.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    height, width = image.shape[:2]
    x1, y1, x2, y2 = context_crop_box(width, height, bbox)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    if crop.shape[1] > max_width:
        scale = max_width / crop.shape[1]
        crop = cv2.resize(
            crop,
            (max_width, max(1, round(crop.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, encoded = cv2.imencode(".webp", crop, [int(cv2.IMWRITE_WEBP_QUALITY), quality])
    return encoded.tobytes() if ok else None


def generate_preview_thumbnail(
    original_path: str, output_path: str, size: int = 256
) -> bool:
    """
    Generates a center-cropped square preview thumbnail.
    Used for orphan images without detection bounding boxes.

    Args:
        original_path: Absolute path to original image
        output_path: Absolute path to save the thumbnail
        size: Output thumbnail size in pixels (default 256)

    Returns:
        True if successful, False otherwise
    """
    try:
        image = cv2.imread(original_path)
        if image is None:
            return False

        h, w = image.shape[:2]

        # Center crop to square
        side = min(h, w)
        x1 = (w - side) // 2
        y1 = (h - side) // 2
        square = image[y1 : y1 + side, x1 : x1 + side]

        # Resize to target size
        thumb = cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)

        # Ensure output directory exists
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        # Save as WebP
        cv2.imwrite(output_path, thumb, [int(cv2.IMWRITE_WEBP_QUALITY), 80])
        return True
    except Exception:
        return False


def laplacian_sharpness(crop_bgr: np.ndarray) -> float:
    """Variance of the Laplacian on grayscale. Higher = sharper.

    Normalised by downsampling the crop to a fixed long-side
    (`_SHARPNESS_REF_LONG_SIDE` = 256 px) before applying the
    Laplacian. This makes the score comparable across bbox sizes —
    a small distant bird and a large close-up at the same
    perceptual sharpness produce scores within ~15% of each other
    instead of differing by an order of magnitude.

    Args:
        crop_bgr: BGR image as a numpy array (cv2.imread output).
            Can be any size; will be downsampled if larger than the
            reference long-side.

    Returns:
        A non-negative float. Empirical range on bird crops is
        roughly 0–5000; clearly sharp portraits land 800+, motion-
        blurred frames land below 200. The score is *aux signal*,
        not a hard pass/fail threshold — interpretation is up to
        the consumer.

    Edge cases:
        - Empty or zero-size input → returns 0.0.
        - Color crops are converted to grayscale internally.
        - Float vs uint8 input both work; the function casts to
          uint8 grayscale.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0

    img = crop_bgr
    # Cast to uint8 BEFORE cvtColor; cv2 cvtColor only accepts
    # uint8 / uint16 / float32 — not float64. Doing the cast first
    # also makes the variance reference deterministic.
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    # Convert to grayscale if 3+ channels.
    if img.ndim == 3 and img.shape[2] >= 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return 0.0

    # Downsample if long side exceeds reference.
    long_side = max(h, w)
    if long_side > _SHARPNESS_REF_LONG_SIDE:
        scale = _SHARPNESS_REF_LONG_SIDE / long_side
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def crop_brightness(crop_bgr: np.ndarray) -> float:
    """Mean luminance on grayscale, in [0.0, 255.0].

    Companion metric for ``laplacian_sharpness``. A very dark crop
    will always produce low sharpness scores — not because the
    image is blurry, but because there's not enough signal to
    measure. Storing brightness next to sharpness lets downstream
    consumers tell "blur" from "underexposed".

    Args:
        crop_bgr: BGR image as a numpy array.

    Returns:
        Mean grayscale luminance. 0.0 for a black image, ~255.0 for
        a fully white one. Returns 0.0 on empty input.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0

    img = crop_bgr
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    if img.ndim == 3 and img.shape[2] >= 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    if gray.size == 0:
        return 0.0
    return float(np.mean(gray))


# --------------------------------------------------------------------------
# XMP metadata burn-in for download/export copies.
#
# Hand-authored RDF/XMP packet passed to Pillow's ``Image.save(xmp=...)``.
# No IPTC-IIM, no ExifTool, no pyexiv2 — Pillow only — so the RPi/aarch64
# lane gains no new native dependency.
# The packet is written into in-memory COPIES served at download; on-disk
# originals are never touched.
# --------------------------------------------------------------------------

_XMP_NS = {
    "dc": "http://purl.org/dc/elements/1.1/",
    "dwc": "http://rs.tdwg.org/dwc/terms/",
    "xmp": "http://ns.adobe.com/xap/1.0/",
    "wmb": "https://watchmybirds.app/ns/1.0/",
}


def _rdf_bag(terms: list[str]) -> str:
    """Serialise a keyword list as an ``rdf:Bag`` body (one li per term)."""
    items = "".join(f"<rdf:li>{_xml_escape(t)}</rdf:li>" for t in terms if t)
    return f"<rdf:Bag>{items}</rdf:Bag>"


def build_xmp_packet(metadata: "EventMetadata") -> str:
    """Build an RDF/XMP packet string from an ``EventMetadata`` envelope.

    Writes (all optional, emitted only when populated):
      - ``dc:subject``      species keywords (rdf:Bag) — the iNat match key
      - ``dc:description``  composed "Common (Scientific)" caption
      - ``xmp:Label``       "Favorite" when any detection is starred
      - ``xmp:CreatorTool`` / ``dc:creator`` — provenance in standard fields
      - ``dwc:*``           per-species scientific/genus/class/kingdom
                            (class/kingdom gated on birds only)
      - ``wmb:*``           private provenance (schema version, models,
                            review status, favorite flag, per-detection
                            id/confidence)

    Accepts a ``core.event_metadata.EventMetadata``; typed loosely to keep
    this module free of a core import (image_ops is a leaf utility).
    Returns a UTF-8 XMP packet ready for ``Image.save(xmp=...)``.
    """
    ns_decls = " ".join(f'xmlns:{p}="{uri}"' for p, uri in _XMP_NS.items())

    body_parts: list[str] = []

    keywords = metadata.subject_keywords()
    if keywords:
        body_parts.append(f"<dc:subject>{_rdf_bag(keywords)}</dc:subject>")

    caption = metadata.primary_caption()
    if caption:
        body_parts.append(f"<dc:description>{_xml_escape(caption)}</dc:description>")

    label = metadata.xmp_label()
    if label:
        body_parts.append(f"<xmp:Label>{_xml_escape(label)}</xmp:Label>")

    # Class B — provenance in standard fields (CreatorTool, dc:creator).
    if metadata.creator_tool:
        body_parts.append(
            f"<xmp:CreatorTool>{_xml_escape(metadata.creator_tool)}</xmp:CreatorTool>"
        )
    if metadata.creator:
        body_parts.append(
            f"<dc:creator><rdf:Seq><rdf:li>{_xml_escape(metadata.creator)}"
            f"</rdf:li></rdf:Seq></dc:creator>"
        )

    for entry in metadata.species:
        if entry.scientific:
            body_parts.append(
                f"<dwc:scientificName>{_xml_escape(entry.scientific)}"
                f"</dwc:scientificName>"
            )
        if entry.genus:
            body_parts.append(f"<dwc:genus>{_xml_escape(entry.genus)}</dwc:genus>")
        # Aves/Animalia only for birds; squirrels/martens get no dwc class.
        if entry.dwc_class:
            body_parts.append(f"<dwc:class>{_xml_escape(entry.dwc_class)}</dwc:class>")
        if entry.dwc_kingdom:
            body_parts.append(
                f"<dwc:kingdom>{_xml_escape(entry.dwc_kingdom)}</dwc:kingdom>"
            )

    body_parts.append(
        f"<wmb:metadataSchemaVersion>{int(metadata.schema_version)}"
        f"</wmb:metadataSchemaVersion>"
    )
    if metadata.detector_model:
        body_parts.append(
            f"<wmb:detectorModel>{_xml_escape(metadata.detector_model)}"
            f"</wmb:detectorModel>"
        )
    if metadata.classifier_model:
        body_parts.append(
            f"<wmb:classifierModel>{_xml_escape(metadata.classifier_model)}"
            f"</wmb:classifierModel>"
        )
    if metadata.review_status:
        body_parts.append(
            f"<wmb:reviewStatus>{_xml_escape(metadata.review_status)}"
            f"</wmb:reviewStatus>"
        )
    if metadata.is_favorite:
        body_parts.append("<wmb:isFavorite>true</wmb:isFavorite>")
    for entry in metadata.species:
        if entry.detection_id is not None:
            body_parts.append(
                f"<wmb:detectionId>{int(entry.detection_id)}</wmb:detectionId>"
            )
        if entry.confidence is not None:
            body_parts.append(
                f"<wmb:confidence>{float(entry.confidence):.4f}</wmb:confidence>"
            )
    body = "".join(body_parts)
    return (
        '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        f'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        f'<rdf:Description rdf:about="" {ns_decls}>'
        f"{body}"
        "</rdf:Description></rdf:RDF></x:xmpmeta>"
        '<?xpacket end="w"?>'
    )


def save_jpeg_copy_with_metadata(src_path: str | Path, xmp_packet: str) -> bytes:
    """Return JPEG bytes of ``src_path`` with ``xmp_packet`` injected.

    Reads the on-disk original, preserves its existing EXIF (ingest-time
    DateTimeOriginal + GPS), strips the camera/maker author chrome that is
    irrelevant for an exported copy, injects the XMP packet, and returns the
    re-encoded bytes. **The source file is never written** — burn-in happens
    only into this in-memory copy.

    Raises ``FileNotFoundError`` if the source is missing; lets other Pillow
    errors propagate so the caller can fall back to serving the raw original.
    """
    import io

    from PIL import Image

    src_path = Path(src_path)
    with Image.open(src_path) as img:
        # Preserve ingest-time EXIF (datetime + GPS) verbatim so iNat still
        # reads observation date/location off the copy.
        exif = img.info.get("exif")
        save_kwargs: dict = {
            "format": "JPEG",
            "quality": "keep",
            "xmp": xmp_packet.encode("utf-8"),
        }
        if exif:
            save_kwargs["exif"] = exif

        buffer = io.BytesIO()
        img.save(buffer, **save_kwargs)
        return buffer.getvalue()
