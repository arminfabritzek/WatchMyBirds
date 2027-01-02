"""Visit clips for the web pages: lookup, deletion and status."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from typing import Any

from config import get_config
from core import visit_clips
from web.services import db_service, path_service


def _paths() -> Any:
    return path_service.get_path_manager(str(get_config()["OUTPUT_DIR"]))


def attach_clips(views: Iterable[dict[str, Any]]) -> None:
    """Set ``clip`` on photo view rows, with one query for the whole page."""
    rows = list(views)
    names = {str(row["image_filename"]) for row in rows if row.get("image_filename")}
    paths = _paths()
    with db_service.closing_connection() as conn:
        found = visit_clips.clips_for_photos(conn, names)
    clips: dict[int, dict[str, Any]] = {}
    for clip in found.values():
        # After a recovery from USB the rows are back, the files are not.
        if (
            clip["clip_id"] in clips
            or not paths.get_clip_path(clip["filename"]).is_file()
        ):
            continue
        seconds = round(clip["duration_s"])
        clips[clip["clip_id"]] = {
            "clip_id": clip["clip_id"],
            "url": f"/uploads/clips/{paths.get_clip_path(clip['filename']).parent.name}"
            f"/{clip['filename']}",
            "codec": clip["codec"],
            "length": f"{seconds // 60}:{seconds % 60:02d}",
        }
    for row in rows:
        clip = found.get(str(row.get("image_filename")))
        row["clip"] = clips.get(clip["clip_id"]) if clip is not None else None


def visit_clip_photo(cover: dict[str, Any], photos: list[dict[str, Any]]) -> dict:
    """The photo whose clip a visit tile plays: the cover, else the best one."""
    if cover.get("clip"):
        return cover
    with_clip = [photo for photo in photos if photo.get("clip")]
    return max(with_clip, key=lambda photo: photo.get("score") or 0, default=cover)


def delete_clip(clip_id: int) -> bool:
    """Delete one clip and leave its photos alone. False if the file remains."""
    with db_service.closing_connection() as conn:
        return not visit_clips.delete_clips(conn, _paths(), [clip_id]).errors


def status(detection_manager: Any) -> dict[str, Any]:
    with db_service.closing_connection() as conn:
        totals = visit_clips.clip_totals(conn, date.today())
    return {**detection_manager.clips.status(), **totals}
