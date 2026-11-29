from __future__ import annotations

import logging
import os
import random
from datetime import datetime
from pathlib import Path

from flask import send_from_directory

from config import get_config
from core.species_colours import assign_species_colours
from utils.species_names import (
    is_human_unknown_species_source,
    load_common_names,
    resolve_common_name,
    species_key_from_candidates,
)
from web.security import safe_log_value as _slv
from web.services import db_service, gallery_service, human_label_service

logger = logging.getLogger(__name__)

UNKNOWN_SPECIES_KEY = "Unknown_species"
IMAGE_CACHE_SECONDS = 30 * 24 * 60 * 60
ASSET_CACHE_SECONDS = 7 * 24 * 60 * 60

# Mutable runtime state: a single dict object, mutated in place so that every
# importer observing ``view_helpers.COMMON_NAMES`` sees locale changes live.
COMMON_NAMES: dict[str, str] = {}


def init_common_names(locale: str | None = None) -> None:
    if locale is None:
        locale = get_config().get("SPECIES_COMMON_NAME_LOCALE", "DE")
    refresh_common_names(locale)


def refresh_common_names(locale: str) -> None:
    new_names = load_common_names(locale)
    COMMON_NAMES.clear()
    COMMON_NAMES.update(new_names)


# ---- static file serving (shared by media_bp + pages_bp /assets) -----------


def send_cached_static_file(
    directory: str | os.PathLike,
    filename: str,
    *,
    max_age: int,
    private: bool = True,
    immutable: bool = False,
):
    response = send_from_directory(
        directory,
        filename,
        conditional=True,
        max_age=max_age,
    )
    visibility = "private" if private else "public"
    cache_control = f"{visibility}, max-age={max_age}"
    if immutable:
        cache_control += ", immutable"
    response.headers["Cache-Control"] = cache_control
    return response


def _contained_static_path(root_path: Path, relative: str) -> Path | None:
    """Resolve ``relative`` under ``root_path`` or return None if it escapes.

    Rejects NUL bytes, parent refs, and absolute inputs, then proves containment
    via resolve()+relative_to. The returned Path is inside ``root_path`` by
    construction (modelled as a path-injection barrier for CodeQL).
    """
    if (
        not isinstance(relative, str)
        or not relative
        or "\x00" in relative
        or ".." in relative.split("/")
        or ".." in relative.split("\\")
        or relative.startswith("/")
        or relative.startswith("\\")
    ):
        return None
    safe_rel = os.path.normpath(relative).replace("\\", "/").lstrip("/")
    if safe_rel.startswith("..") or "/../" in safe_rel:
        return None
    try:
        candidate = (root_path / safe_rel).resolve()
        candidate.relative_to(root_path)
    except (ValueError, OSError):
        return None
    return candidate


def send_contained_upload(
    root: os.PathLike,
    relative: str,
    *,
    max_age: int,
    private: bool = True,
    immutable: bool = False,
):
    root_path = Path(root).resolve()
    candidate = _contained_static_path(root_path, relative)
    if candidate is None or not candidate.is_file():
        return "Not found", 404
    rel = candidate.relative_to(root_path).as_posix()
    return send_cached_static_file(
        root_path,
        rel,
        max_age=max_age,
        private=private,
        immutable=immutable,
    )


# ---- detection view-model helpers ------------------------------------------


def get_species_key(det: dict | None) -> str:
    if not det:
        return UNKNOWN_SPECIES_KEY

    species_key = det.get("species_key")
    if species_key:
        return species_key

    manual_species = det.get("human_species_key")
    if manual_species:
        return manual_species

    return species_key_from_candidates(
        cls_class_name=det.get("cls_class_name"),
        od_class_name=det.get("od_class_name"),
        species_source=det.get("human_species_source"),
    )


def get_common_name(species_key: str | None) -> str:
    return resolve_common_name(species_key or UNKNOWN_SPECIES_KEY, COMMON_NAMES)


def _detection_has_human_unknown_species(det: dict) -> bool:
    """Mirror ``detection_modal.html``'s ``has_human_unknown_species`` guard.

    Two independent signals both mean "a person withdrew this species":
    ``species_source`` in the ``manual_unknown``/``manual_wrong`` set (the
    canonical human-label facts path), or a legacy ``human_review_state`` of
    ``reviewed_unknown`` (the Gallery-only review-state overlay). Either one
    must suppress the species key and the old CLS guess — this is the guard
    fixed in 461f9918; dropping either branch resurrects a withdrawn species.
    """
    if is_human_unknown_species_source(det.get("human_species_source")):
        return True
    return det.get("human_review_state") == "reviewed_unknown"


def enrich_modal_review_states(detections: list[dict]) -> None:
    rows: list[dict] = []
    seen: set[int] = set()

    def collect(items: list[dict]) -> None:
        for item in items:
            if id(item) in seen:
                continue
            seen.add(id(item))
            rows.append(item)
            collect(item.get("siblings") or [])

    collect(detections)
    ids = [int(row["detection_id"]) for row in rows if row.get("detection_id")]
    if not ids:
        return
    with db_service.closing_connection() as conn:
        states = human_label_service.fetch_detection_review_states(conn, ids)
    for row in rows:
        if row.get("manual_object_id"):
            continue
        state = states.get(int(row.get("detection_id") or 0))
        if state is None:
            continue
        answer = str(state["state"])
        row["human_review_state"] = answer
        row["human_reviewed"] = bool(state["reviewed"])
        row["human_bbox_verdict"] = state.get("bbox_verdict")
        row["human_species_key"] = state.get("species_key")
        row.pop("human_common_name", None)
        row["provenance"] = (
            "human_confirmed"
            if answer == "confirmed"
            else "manually_identified"
            if answer == "corrected"
            else "human_unknown"
            if answer == "reviewed_unknown"
            else "model_proposal"
        )
        if answer in {"confirmed", "corrected"} and state.get("species_key"):
            species_key = str(state["species_key"])
            row["species_key"] = species_key
            row["common_name"] = get_common_name(species_key)
            row["human_common_name"] = row["common_name"]
            row["needs_review"] = False


def build_current_detection_payload(det: dict) -> dict:
    """Build the bird editor's ``current_detection`` payload in Python.

    Single source for the fallback chain that ``detection_modal.html``
    previously composed as a Jinja literal. Field names, fallback order and
    the unknown-species guard match that literal exactly; see
    ``tests/test_detail_modal_unknown_species_head.py`` for the coverage.
    """
    has_human_unknown_species = _detection_has_human_unknown_species(det)
    has_manual_species_review = det.get("human_species_source") == "manual" and bool(
        det.get("human_species_key")
    )
    human_review_state = det.get("human_review_state") or "unreviewed"

    if has_human_unknown_species:
        species_key = None
    else:
        species_key = (
            det.get("human_species_key")
            or det.get("species_key")
            or det.get("human_species_key")
            or det.get("cls_class_name")
            or det.get("od_class_name")
        )

    if has_human_unknown_species:
        provenance = "human_unknown"
    elif human_review_state in ("corrected", "reviewed_unknown"):
        provenance = "manually_identified"
    elif human_review_state == "confirmed":
        provenance = "human_confirmed"
    elif has_manual_species_review:
        provenance = "manually_identified"
    else:
        provenance = "model_proposal"

    detection_id = det.get("detection_id")
    image_filename = det.get("image_filename") or det.get("original_name") or ""

    return {
        "detection_id": detection_id,
        "manual_object_id": det.get("manual_object_id"),
        "object_key": det.get("object_key") or f"detection:{detection_id}",
        "object_kind": "manual" if det.get("manual_object_id") else "detection",
        "revision": det.get("revision"),
        "image_filename": image_filename,
        "species_key": species_key,
        "common_name": det.get("human_common_name") or det.get("common_name"),
        "human_species_source": det.get("human_species_source"),
        "human_review_state": human_review_state,
        "human_bbox_verdict": det.get("human_bbox_verdict"),
        "object_status": det.get("object_status") or det.get("status") or "active",
        "needs_review": bool(det.get("needs_review", False)),
        "formatted_date": det.get("formatted_date"),
        "formatted_time": det.get("formatted_time"),
        "species_colour": det.get("species_colour"),
        "bbox_x": det.get("bbox_x"),
        "bbox_y": det.get("bbox_y"),
        "bbox_w": det.get("bbox_w"),
        "bbox_h": det.get("bbox_h"),
        "provenance": provenance,
        "od_class_name": det.get("od_class_name"),
        "od_confidence": det.get("od_confidence"),
        "cls_class_name": det.get("cls_class_name"),
        "cls_confidence": det.get("cls_confidence"),
        "is_favorite": det.get("is_favorite"),
    }


def build_detection_view_from_gallery_row(det_row: dict) -> dict:
    """Turn one raw ``fetch_detections_for_gallery`` row into a view dict.

    Mirrors the field derivation Gallery's ``enrich_detection`` performs per
    row (formatted date/time from the image timestamp, species key and
    common name, media URLs), minus the whole-day sibling lookup that
    single-detection surfaces like the box walkthrough do not need.
    """
    full_path = det_row.get("relative_path") or det_row.get(
        "optimized_name_virtual", ""
    )
    thumb_virtual = det_row.get("thumbnail_path_virtual")
    display_url = (
        f"/uploads/derivatives/thumbs/{thumb_virtual}"
        if thumb_virtual
        else f"/uploads/derivatives/optimized/{full_path}"
    )
    full_url = f"/uploads/derivatives/optimized/{full_path}"
    original_url = f"/uploads/originals/{full_path.replace('.webp', '.jpg')}"

    ts = det_row.get("image_timestamp", "") or ""
    if len(ts) >= 15:
        date_str = ts[:8]
        time_str = ts[9:15]
        formatted_date = f"{date_str[6:8]}.{date_str[4:6]}.{date_str[0:4]}"
        formatted_time = f"{time_str[0:2]}:{time_str[2:4]}:{time_str[4:6]}"
    else:
        formatted_date = ""
        formatted_time = ""

    species_key = get_species_key(det_row)
    return build_detection_view_dict(
        det_row,
        species_key=species_key,
        common_name=get_common_name(species_key),
        formatted_date=formatted_date,
        formatted_time=formatted_time,
        gallery_date=date_iso_from_timestamp(ts),
        siblings=[],
        sibling_count=det_row.get("sibling_count", 1) or 1,
        include_decision_state=True,
        extra={
            "display_path": display_url,
            "full_path": full_url,
            "original_path": original_url,
            "optimized_path": full_url,
        },
    )


def bbox_touches_edge(det: dict, margin: float = 0.01) -> bool:
    bx = det.get("bbox_x") or 0.0
    by = det.get("bbox_y") or 0.0
    bw = det.get("bbox_w") or 0.0
    bh = det.get("bbox_h") or 0.0
    if bw <= 0 or bh <= 0:
        return True

    return (
        bx <= margin
        or by <= margin
        or (bx + bw) >= (1.0 - margin)
        or (by + bh) >= (1.0 - margin)
    )


def is_favorite(det: dict) -> bool:
    return bool(int(det.get("is_favorite") or 0))


def is_gallery_eligible(det: dict) -> bool:
    return bool(int(det.get("is_gallery_eligible") or 0))


def date_iso_from_timestamp(ts: str) -> str:
    if not ts or len(ts) < 8:
        return ""
    return f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}"


def build_detection_view_dict(
    det: dict,
    *,
    species_key: str,
    common_name: str,
    formatted_date: str = "",
    formatted_time: str = "",
    gallery_date: str = "",
    siblings: list | None = None,
    sibling_count: int = 1,
    include_decision_state: bool = False,
    extra: dict | None = None,
) -> dict:
    payload = {
        "detection_id": det.get("detection_id"),
        "manual_object_id": det.get("manual_object_id"),
        "object_key": det.get("object_key")
        or (f"detection:{det.get('detection_id')}" if det.get("detection_id") else ""),
        "object_kind": det.get("object_kind") or "detection",
        "revision": det.get("revision"),
        "provenance": det.get("provenance"),
        "species_state": det.get("species_state"),
        "human_review_state": det.get("human_review_state") or "unreviewed",
        "species_key": species_key,
        "common_name": common_name,
        "od_class_name": det.get("od_class_name", ""),
        "od_confidence": det.get("od_confidence", 0.0) or 0.0,
        "cls_class_name": det.get("cls_class_name", ""),
        "cls_confidence": det.get("cls_confidence", 0.0) or 0.0,
        "score": det.get("score", 0.0) or 0.0,
        "review_status": det.get("review_status"),
        "human_species_key": det.get("human_species_key"),
        "human_species_source": det.get("human_species_source"),
        "formatted_date": formatted_date,
        "formatted_time": formatted_time,
        "gallery_date": gallery_date,
        "siblings": siblings or [],
        "sibling_count": sibling_count,
        "bbox_x": det.get("bbox_x", 0.0) or 0.0,
        "bbox_y": det.get("bbox_y", 0.0) or 0.0,
        "bbox_w": det.get("bbox_w", 0.0) or 0.0,
        "bbox_h": det.get("bbox_h", 0.0) or 0.0,
        "human_bbox_verdict": det.get("human_bbox_verdict"),
        "object_status": det.get("object_status") or det.get("status") or "active",
        "needs_review": bool(det.get("needs_review", False)),
        "is_favorite": is_favorite(det),
        "is_gallery_eligible": is_gallery_eligible(det),
        "original_present": (
            1
            if det.get("original_present", 1) is None
            else int(det.get("original_present", 1))
        ),
        "image_filename": (det.get("image_filename") or det.get("original_name") or ""),
    }
    for key in (
        "source_type",
        "warning",
        "origin",
        "answer",
        "answered",
        "conflict",
        "answered_at",
        "presence",
        "observation_count",
        "human_count",
        "automatic_count",
        "legacy_count",
        "days",
        "human_days",
        "automatic_days",
        "first_seen",
        "first_seen_date",
        "last_seen_date",
        "archive_last_seen_date",
        "last_seen",
        "archive_last_seen",
        "missing_originals",
        "media_status",
        "media_placeholder",
        "unknown_bird",
    ):
        if key in det:
            payload[key] = det[key]
    if include_decision_state:
        payload["decision_state"] = det.get("decision_state")
    if extra:
        payload.update(extra)
    return payload


# ---- DB-read page-data helpers ---------------------------------------------


def get_detections_for_date(date_str_iso):
    with db_service.closing_connection() as conn:
        rows = db_service.fetch_detections_for_gallery(
            conn, date_str_iso, order_by="time"
        )

        return [dict(row) for row in rows]


def delete_detections(detection_ids):
    with db_service.closing_connection() as conn:
        db_service.reject_detections(conn, detection_ids)
    return True


def get_all_detections():
    try:
        with db_service.closing_connection() as conn:
            rows = db_service.fetch_detections_for_gallery(conn, order_by="time")
            return [dict(row) for row in rows]
    except Exception as e:
        logger.error(f"Error reading detections from SQLite: {e}")
        return []


def get_daily_covers():
    try:
        return gallery_service.get_daily_covers(COMMON_NAMES)
    except Exception as e:
        logger.error(f"Error reading daily covers from SQLite: {e}")
    return {}


def get_daily_species_summary(date_iso: str):
    try:
        with db_service.closing_connection() as conn:
            rows = db_service.fetch_detection_species_summary(conn, date_iso)
    except Exception as exc:
        logger.error(
            "Error fetching daily species summary for %s [%s]",
            _slv(date_iso),
            type(exc).__name__,
            exc_info=True,
        )
        rows = []

    summary = []
    for row in rows:
        species = row["species"]
        count = row["count"]
        if not species:
            continue
        common_name = COMMON_NAMES.get(species, species.replace("_", " "))
        summary.append(
            {"species": species, "common_name": common_name, "count": int(count)}
        )
    return summary


def get_captured_detections():
    try:
        return gallery_service.get_all_detections()
    except Exception as e:
        logger.error(f"Error reading detections from SQLite: {e}")
        return []


def get_captured_detections_by_date():
    detections = get_captured_detections()
    detections_by_date = {}
    for det in detections:
        ts = det["image_timestamp"]

        if len(ts) >= 8:
            date_str = ts[:8]
            formatted_date = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"
            if formatted_date not in detections_by_date:
                detections_by_date[formatted_date] = []
            detections_by_date[formatted_date].append(det)
    return detections_by_date


# ---- stream-media page-data helpers ----------------------------------------


def format_stream_timestamp(ts: str) -> str:
    if not ts:
        return "Unknown"
    try:
        return datetime.strptime(ts[:15], "%Y%m%d_%H%M%S").strftime("%d.%m.%Y %H:%M")
    except ValueError:
        return "Unknown"


def pick_cover_for_group(candidates: list[dict], **_kwargs) -> dict | None:
    from core.gallery_core import pick_cover_for_group as _pick_cover_for_group

    return _pick_cover_for_group(candidates)


def build_stream_media_payload(det: dict | None) -> dict:
    if not det:
        return {
            "detection_id": None,
            "display_path": "",
            "gallery_date": "",
            "is_favorite": False,
            "is_gallery_eligible": False,
            "score": 0.0,
        }

    full_path = det.get("relative_path") or det.get("optimized_name_virtual", "")
    thumb_virtual = det.get("thumbnail_path_virtual")
    if thumb_virtual:
        display_url = f"/uploads/derivatives/thumbs/{thumb_virtual}"
    else:
        display_url = f"/uploads/derivatives/optimized/{full_path}"

    ts = det.get("image_timestamp", "") or ""
    return {
        "detection_id": det.get("detection_id"),
        "display_path": display_url,
        "gallery_date": date_iso_from_timestamp(ts),
        "is_favorite": bool(int(det.get("is_favorite") or 0)),
        "is_gallery_eligible": bool(int(det.get("is_gallery_eligible") or 0)),
        "score": float(det.get("score") or 0.0),
    }


# ---- best-species story-board cluster --------------------------------------


def enrich_species_board(board: dict[str, list[dict]]) -> dict[str, list[dict]]:
    enriched_board = {"featured": [], "grid": []}
    for section in ("featured", "grid"):
        for item in board.get(section, []):
            species_key = item.get("species_key") or UNKNOWN_SPECIES_KEY
            primary = item.get("primary_detection")
            primary_payload = build_stream_media_payload(primary)
            story_frames = []
            for story_det in item.get("story_detections", []):
                frame_payload = build_stream_media_payload(story_det)
                frame_payload["detection_id"] = story_det.get("detection_id")
                story_frames.append(frame_payload)

            enriched_board[section].append(
                {
                    "species_key": species_key,
                    "common_name": get_common_name(species_key),
                    "latin_name": species_key,
                    "visit_count": int(item.get("visit_count") or 0),
                    "last_seen_timestamp": item.get("last_seen_timestamp") or "",
                    "last_seen_display": format_stream_timestamp(
                        item.get("last_seen_timestamp") or ""
                    ),
                    "is_favorite_available": bool(item.get("is_favorite_available")),
                    "best_cover_score": float(item.get("best_cover_score") or 0.0),
                    "detection_id": primary_payload["detection_id"],
                    "display_path": primary_payload["display_path"],
                    "gallery_date": primary_payload["gallery_date"],
                    "is_favorite": primary_payload["is_favorite"],
                    "is_gallery_eligible": primary_payload["is_gallery_eligible"],
                    "score": primary_payload["score"],
                    "story_frames": story_frames,
                }
            )
    colour_map = assign_species_colours(
        [
            item.get("species_key") or UNKNOWN_SPECIES_KEY
            for section in ("featured", "grid")
            for item in enriched_board.get(section, [])
        ]
    )
    for section in ("featured", "grid"):
        for item in enriched_board.get(section, []):
            slot = colour_map.get(item.get("species_key") or UNKNOWN_SPECIES_KEY)
            item["species_colour"] = slot
            for frame in item.get("story_frames", []):
                frame["species_colour"] = slot
    return enriched_board


def fetch_best_species_pools(
    *,
    total_limit: int = 12,
    frames_per_species: int = 20,
) -> tuple[list[dict], list[dict]]:
    with db_service.closing_connection() as conn:
        rows = db_service.fetch_species_story_board_candidates(
            conn,
            total_limit=total_limit,
            frames_per_species=frames_per_species,
            excluded_species={UNKNOWN_SPECIES_KEY},
        )

    pools_by_species: dict[str, dict] = {}
    ordered_species: list[str] = []
    modal_rows_by_id: dict[int, dict] = {}

    for row in rows:
        det = dict(row)
        species_key = det.get("species_key") or UNKNOWN_SPECIES_KEY
        if species_key not in pools_by_species:
            pools_by_species[species_key] = {
                "species_key": species_key,
                "total_species_count": int(det.get("total_species_count") or 0),
                "visit_count": int(det.get("visit_count") or 0),
                "last_seen_timestamp": det.get("last_seen_timestamp") or "",
                "best_cover_score": float(det.get("best_cover_score") or 0.0),
                "is_favorite_available": bool(
                    int(det.get("is_favorite_available") or 0)
                ),
                "human_confirmed": bool(int(det.get("human_confirmed") or 0)),
                "candidates": [],
            }
            ordered_species.append(species_key)

        pools_by_species[species_key]["candidates"].append(det)

        det_id = int(det.get("detection_id") or 0)
        if det_id != 0:
            modal_rows_by_id.setdefault(det_id, det)

    species_pools = [pools_by_species[species] for species in ordered_species]
    return species_pools, list(modal_rows_by_id.values())


def render_best_species_board(
    species_pools: list[dict],
    *,
    total_limit: int = 12,
    featured_count: int = 3,
    frame_count: int = 4,
    rng: random.Random | None = None,
) -> dict[str, list[dict]]:
    """Show species a person starred or confirmed, in a new order per response.

    A person's star or species answer rules out a misidentified species without
    any station-specific threshold. Stations without such answers keep the
    most visited species first.
    """
    from core.gallery_core import _choose_story_board_frames, person_checked_photo_key

    rng = rng or random.Random()
    starred = [pool for pool in species_pools if pool.get("is_favorite_available")]
    confirmed = [
        pool
        for pool in species_pools
        if pool.get("human_confirmed") and not pool.get("is_favorite_available")
    ]
    rng.shuffle(starred)
    rng.shuffle(confirmed)
    chosen = (starred + confirmed) or species_pools
    board_items: list[dict] = []
    for pool in chosen[:total_limit]:
        candidates = pool.get("candidates") or []
        primary, frames = _choose_story_board_frames(
            candidates,
            rng=rng,
            frame_count=frame_count,
            key=person_checked_photo_key,
            rotate_lead=True,
        )
        board_items.append(
            {
                "species_key": pool["species_key"],
                "visit_count": pool["visit_count"],
                "last_seen_timestamp": pool["last_seen_timestamp"],
                "best_cover_score": pool["best_cover_score"],
                "is_favorite_available": pool["is_favorite_available"],
                "primary_detection": primary or (candidates[0] if candidates else None),
                "story_detections": frames,
            }
        )

    return {
        "featured": board_items[:featured_count],
        "grid": board_items[featured_count:total_limit],
    }


def fetch_favorite_pool(limit: int = 48) -> list[dict]:
    with db_service.closing_connection() as conn:
        return db_service.fetch_favorite_sample(conn, limit=limit)


def pick_favorite_strip(
    pool: list[dict], *, count: int = 6, rng: random.Random | None = None
) -> list[dict]:
    """Up to ``count`` distinct starred images, taking species in turn."""
    rng = rng or random.Random()
    by_species: dict[str, list[dict]] = {}
    for row in pool:
        by_species.setdefault(get_species_key(row), []).append(row)
    queues = [rng.sample(rows, len(rows)) for rows in by_species.values()]
    rng.shuffle(queues)
    picked: list[dict] = []
    seen_images: set[str] = set()
    while len(picked) < count and (queues := [queue for queue in queues if queue]):
        for queue in queues:
            if len(picked) >= count:
                break
            row = queue.pop()
            image = str(row.get("image_filename") or row.get("object_key"))
            if image not in seen_images:
                seen_images.add(image)
                picked.append(row)
    return picked


def build_station_views(rows: list[dict]) -> list[dict]:
    from web.services import station_service

    siblings = gallery_service.get_sibling_detections_batch(
        sorted({str(row["image_filename"]) for row in rows})
    )
    result = []
    for row in rows:
        timestamp = str(row.get("timestamp") or row.get("image_timestamp") or "")
        compact = timestamp.replace("-", "").replace(":", "").replace("T", "_")
        date_iso = (
            f"{compact[:4]}-{compact[4:6]}-{compact[6:8]}" if len(compact) >= 8 else ""
        )
        companions = [
            build_detection_view_dict(
                item,
                species_key=get_species_key(item),
                common_name=get_common_name(get_species_key(item)),
                include_decision_state=True,
            )
            for item in siblings.get(str(row["image_filename"]), [])
        ]
        item = build_detection_view_dict(
            row,
            species_key=get_species_key(row),
            common_name=get_common_name(get_species_key(row)),
            formatted_date=date_iso,
            formatted_time=f"{compact[9:11]}:{compact[11:13]}:{compact[13:15]}"
            if len(compact) >= 15
            else "",
            gallery_date=date_iso,
            siblings=companions,
            sibling_count=len(companions),
            include_decision_state=True,
            extra=station_service.media_paths(row),
        )
        item["proposal_common_name"] = get_common_name(
            row.get("proposed_species") or "Unknown_species"
        )
        result.append(item)
    enrich_modal_review_states(result)
    for item, row in zip(result, rows, strict=True):
        if row.get("image_statement"):
            labels = []
            if row.get("image_presence") == "absent":
                labels.append("No birds in full image")
            elif row.get("image_presence") == "present":
                labels.append("Bird in full image")
            if row.get("detector_miss"):
                labels.append("Bird missed by the detector")
            item.update(
                image_statement=True,
                modal_key=f"image-{row['subject_id']}",
                review_label=" · ".join(labels),
                common_name=" · ".join(labels),
            )
        elif row.get("manual_object_id") and row.get("status") != "active":
            item.update(
                retracted_manual=True,
                review_label="Manually added bird withdrawn",
                common_name="Manually added bird withdrawn",
            )
        elif row.get("presence") == "absent":
            item.update(
                review_label="No bird",
                common_name="No bird",
                species_key="Unknown_species",
            )
        elif row.get("answer") == "wrong":
            item["review_label"] = "Wrong species"
        else:
            item["review_label"] = item["common_name"]
    return result


def build_station_review_events(groups: list[dict]) -> list[dict]:
    colours = assign_species_colours(
        [group["species"] for group in groups if group["species"]]
    )
    events = []
    for group in groups:
        detections = build_station_views(group["rows"])
        members = []
        for det in detections:
            det["ordinary_review"] = True
            members.append(
                {
                    **det,
                    "best_detection_id": det["detection_id"],
                    "filename": det["image_filename"],
                    "context_only": False,
                    "candidate_species": det.get("proposed_species"),
                    "candidate_species_common": det["proposal_common_name"],
                    "thumb_url": det["display_path"],
                    "full_url": det["full_path"],
                    "optimized_url": det["optimized_path"] or det["full_path"],
                    "species_colour": colours.get(group["species"]),
                    "modal_detection": det,
                }
            )
        events.append(
            {
                **group,
                "members": members,
                "ordinary_review": True,
                "candidate_species": group["species"],
                "selected_species": group["species"],
                "candidate_species_common": get_common_name(
                    group["species"] or "Unknown_species"
                ),
                "species_colour": colours.get(group["species"]),
                "photo_count": len(members),
                "window_date": group["day"],
                "window_time": f"{group['start'][9:11]}:{group['start'][11:13]} - {group['end'][9:11]}:{group['end'][11:13]}",
            }
        )
    return events
