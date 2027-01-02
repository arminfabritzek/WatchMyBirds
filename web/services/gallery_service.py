"""
Gallery Service - Web Layer Service for Gallery Operations.

Thin wrapper over core.gallery_core that handles web-specific concerns
like request context and response formatting.
"""

from pathlib import Path

from core import gallery_core


def get_detections_for_date(date_str_iso: str) -> list[dict]:
    """
    Fetch detections for a specific date.

    Delegates to core.gallery_core.
    """
    return gallery_core.get_detections_for_date(date_str_iso)


def get_all_detections() -> list[dict]:
    """
    Fetch all active detections.

    Delegates to core.gallery_core.
    """
    return gallery_core.get_all_detections()


def get_captured_detections() -> list[dict]:
    """
    Get captured detections with caching.

    Delegates to core.gallery_core.
    """
    return gallery_core.get_captured_detections()


def is_favorite(det: dict) -> bool:
    """True when a detection is manually marked as favorite."""
    return gallery_core.is_favorite(det)


def get_captured_detections_by_date() -> dict[str, list]:
    """
    Get detections grouped by date.

    Delegates to core.gallery_core.
    """
    return gallery_core.get_captured_detections_by_date()


def get_daily_covers(common_names: dict[str, str] | None = None) -> dict[str, dict]:
    """
    Get daily cover images for gallery overview.

    Delegates to core.gallery_core.
    """
    return gallery_core.get_daily_covers(common_names)


def get_daily_species_summary(
    date_iso: str, common_names: dict[str, str] | None = None
) -> list[dict]:
    """
    Get per-species counts for a date.

    Delegates to core.gallery_core.
    """
    return gallery_core.get_daily_species_summary(date_iso, common_names)


def group_detections_into_observations(detections: list[dict]) -> list[dict]:
    """Group detections into observations (visit clusters)."""
    return gallery_core.group_detections_into_observations(detections)


def group_concurrent_observations(
    observations: list[dict],
    *,
    window_minutes: float = 5.0,
) -> list[list[dict]]:
    """Bucket observations into concurrent-visit windows for the Subgallery."""
    return gallery_core.group_concurrent_observations(
        observations, window_minutes=window_minutes
    )


def summarize_observations(
    detections: list[dict],
    min_score: float = 0.0,
) -> dict:
    """Summarize detections via the gallery observation model."""
    return gallery_core.summarize_observations(detections, min_score=min_score)


def build_species_story_board(
    detections: list[dict],
    since_timestamp: str = "",
    total_limit: int = 12,
    featured_count: int = 3,
    excluded_species: set[str] | None = None,
) -> dict[str, list[dict]]:
    """Build the observation-based Best of Species board."""
    return gallery_core.build_species_story_board(
        detections,
        since_timestamp=since_timestamp,
        total_limit=total_limit,
        featured_count=featured_count,
        excluded_species=excluded_species,
    )


def invalidate_cache() -> None:
    """Invalidate gallery cache."""
    from web.services import cache_service

    gallery_core.invalidate_cache()
    cache_service.invalidate("analytics.")


# --- Thumbnail Generation ---


def generate_preview_thumbnail(
    original_path: str | Path, preview_path: str | Path, size: int = 256
) -> bool:
    """Generate a preview thumbnail."""
    return gallery_core.generate_preview_thumbnail(original_path, preview_path, size)


def get_image_paths(output_dir: str, filename: str) -> dict[str, Path]:
    """Get resolved paths for an image file."""
    return gallery_core.get_image_paths(output_dir, filename)


# --- Sibling Detections ---


def get_sibling_detections(original_name: str) -> list[dict]:
    """Get sibling detections for an image."""
    return gallery_core.get_sibling_detections(original_name)


def get_sibling_detections_batch(image_filenames: list[str]) -> dict[str, list[dict]]:
    """Batch variant: fetch siblings for many image filenames in one query.

    Used by the index route to avoid one connection-open + one query per
    detection card with sibling_count > 1.
    """
    return gallery_core.get_sibling_detections_batch(image_filenames)


# --- External Links ---


def get_species_wikipedia_url(
    common_name: str | None,
    scientific_name: str | None = None,
    locale: str = "de",
) -> str | None:
    """Get Wikipedia URL for species."""
    return gallery_core.get_species_wikipedia_url(common_name, scientific_name, locale)


def regenerate_derivative(
    output_dir: str, filename_rel: str, type: str = "thumb"
) -> bool:
    """Regenerate a missing derivative."""
    return gallery_core.regenerate_derivative(output_dir, filename_rel, type)


def get_species_covers(
    *,
    min_score: float,
    favorites_only: bool,
    selection: dict[str, str] | None = None,
    rotate_favorites: bool = False,
) -> list[dict]:
    return gallery_core.get_species_covers(
        min_score=min_score,
        favorites_only=favorites_only,
        selection=selection,
        rotate_favorites=rotate_favorites,
    )


def get_species_page(
    species: str,
    *,
    min_score: float,
    favorites_only: bool,
    page: int,
    per_page: int,
    selection: dict[str, str] | None = None,
) -> tuple[list[dict], int, int]:
    return gallery_core.get_species_page(
        species,
        min_score=min_score,
        favorites_only=favorites_only,
        page=page,
        per_page=per_page,
        selection=selection,
    )


def get_favorite_species() -> list[str]:
    return gallery_core.get_favorite_species()


def get_photos_by_id(detection_ids: list[int]) -> list[dict]:
    return gallery_core.get_photos_by_id(detection_ids)


def get_favorites_page(
    *,
    species: str | None,
    species_order: list[str] | None,
    page: int,
    per_page: int,
) -> tuple[list[dict], int, int]:
    return gallery_core.get_favorites_page(
        species=species,
        species_order=species_order,
        page=page,
        per_page=per_page,
    )


def get_gallery_month(
    *, month: str | None, target: str | None, page: int | None
) -> dict:
    return gallery_core.get_gallery_month(month=month, target=target, page=page)
