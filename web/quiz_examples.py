"""Example pictures shown next to Review quiz questions.

The image source is pluggable: ``quiz_example_image`` asks an ordered list of
sources and the first hit wins:

1. a checked reference photo (``assets/reference_species``, Wikimedia Commons,
   checked by eye or by the station's classifier, see its ``CREDITS.md``;
   shown with its credit line),
2. the station's own starred photo of the species,
3. the genus illustration (``Columba_sp.``).

Only confirmed photos are deliberately not used, because some were confirmed
wrongly. A user's own choice per species can go in front later without
touching the quiz.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
ASSET_DIR = ASSETS / "review_species"
REFERENCE_DIR = ASSETS / "reference_species"
_EXTENSIONS = ("webp", "jpg", "jpeg", "png", "avif")


@dataclass(frozen=True)
class PhotoCredit:
    artist: str
    license: str
    source_url: str
    license_url: str = ""


@dataclass(frozen=True)
class ExampleImage:
    url: str
    source: str
    label: str
    credit: PhotoCredit | None = None


@dataclass(frozen=True)
class ReferencePhoto:
    image: str
    credit: PhotoCredit


def _is_key(value: str) -> bool:
    return bool(value) and value.replace("_", "").isalpha()


@lru_cache(maxsize=1)
def reference_photos() -> dict[str, ReferencePhoto]:
    """Bundled reference photos by species key, aliases included.

    A photo without a complete credit is never shown. ``aliases`` cover keys the
    app uses for the same species (``Picoides_pubescens`` for the photo filed as
    ``Dryobates_pubescens``, ``squirrel`` for ``Sciurus_vulgaris``).
    """
    try:
        entries = json.loads((REFERENCE_DIR / "credits.json").read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    photos: dict[str, ReferencePhoto] = {}
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        species = str(entry.get("species") or "")
        image = str(entry.get("image") or "")
        artist = str(entry.get("artist") or "")
        license_name = str(entry.get("license") or "")
        source_url = str(entry.get("source_url") or "")
        aliases = entry.get("aliases") or []
        if not (
            image == f"{species}.webp"
            and _is_key(species)
            and artist
            and license_name
            and source_url.startswith("https://commons.wikimedia.org/")
            and isinstance(aliases, list)
            and all(isinstance(alias, str) and _is_key(alias) for alias in aliases)
            and (REFERENCE_DIR / image).is_file()
        ):
            continue
        photo = ReferencePhoto(
            image,
            PhotoCredit(
                artist=artist,
                license=license_name,
                source_url=source_url,
                license_url=str(entry.get("license_url") or ""),
            ),
        )
        for key in (species, *aliases):
            photos.setdefault(key, photo)
    return photos


ExampleSource = Callable[
    [str, Mapping[str, Mapping[str, object]]], "ExampleImage | None"
]


def reference_photo(
    species_key: str, favorites: Mapping[str, Mapping[str, object]]
) -> ExampleImage | None:
    photo = reference_photos().get(species_key)
    if photo is None:
        return None
    return ExampleImage(
        f"/assets/reference_species/{photo.image}",
        "reference_photo",
        "Example",
        photo.credit,
    )


def station_favorite(
    species_key: str, favorites: Mapping[str, Mapping[str, object]]
) -> ExampleImage | None:
    favorite = favorites.get(species_key)
    url = str((favorite or {}).get("url") or "")
    return ExampleImage(url, "station_favorite", "Your station") if url else None


def _genus_art_url(species_key: str) -> str:
    genus = species_key.split("_", 1)[0]
    if not genus.isalpha():
        return ""
    for extension in _EXTENSIONS:
        name = f"{genus}_sp..{extension}"
        if (ASSET_DIR / name).is_file():
            return f"/assets/review_species/{name}"
    return ""


def genus_art(
    species_key: str, favorites: Mapping[str, Mapping[str, object]]
) -> ExampleImage | None:
    url = _genus_art_url(species_key)
    return ExampleImage(url, "genus_art", "Genus illustration") if url else None


EXAMPLE_SOURCES: tuple[ExampleSource, ...] = (
    reference_photo,
    station_favorite,
    genus_art,
)


def has_static_example(species_key: str) -> bool:
    return species_key in reference_photos() or bool(_genus_art_url(species_key))


def quiz_example_image(
    species_key: str,
    *,
    favorites: Mapping[str, Mapping[str, object]],
    sources: Sequence[ExampleSource] = EXAMPLE_SOURCES,
) -> ExampleImage | None:
    for source in sources:
        image = source(species_key, favorites)
        if image is not None:
            return image
    return None


def quiz_examples(
    species_keys: Sequence[str],
    *,
    favorites: Mapping[str, Mapping[str, object]],
    sources: Sequence[ExampleSource] = EXAMPLE_SOURCES,
) -> dict[str, ExampleImage | None]:
    """Examples per answer option; identical pictures would not tell them apart."""
    images = {
        key: quiz_example_image(key, favorites=favorites, sources=sources)
        for key in species_keys
    }
    urls = [image.url for image in images.values() if image is not None]
    if len(species_keys) > 1 and len(urls) != len(set(urls)):
        duplicated = {url for url in urls if urls.count(url) > 1}
        images = {
            key: None if image is not None and image.url in duplicated else image
            for key, image in images.items()
        }
    return images
