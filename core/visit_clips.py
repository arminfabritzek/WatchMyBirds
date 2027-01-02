"""Stored visit clips: tables, links to photos, which ones stay, deletion.

A clip belongs to photos, not to a species or a calculated visit, because both
change with corrections. Only checked clips ever get here (see
``detectors.clip_coordinator``). A clip without any photo has no way to be
reached in the gallery and is removed.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from utils.cover_selection import cover_sort_key
from utils.path_manager import PathManager

logger = logging.getLogger(__name__)

# Fixed values instead of settings: 20 clips cover the best of every species on
# a normal day, and 30 days match the default life of original photos. At
# 4 Mbit/s this is about 5 GB, which fits a 32 GB card next to the photos.
CLIPS_PER_DAY = 20
KEEP_DAYS = 30
# Limits the current day until the nightly choice, about 0.9 GB at 4 Mbit/s.
MAX_CLIPS_TODAY = 100
# Clips end well before photo saving would pause.
SPACE_ABOVE_PHOTO_RESERVE = 1024**3

_CLIP_NAME = re.compile(r"\d{8}_\d{6}_\d{6}\.mp4")
_PART_SUFFIX = ".part"
# SQLite's default limit for variables is higher; this keeps statements small.
_CHUNK = 500


def init_visit_clips_schema(conn: sqlite3.Connection) -> None:
    """Install the clip tables. They stay empty while the switch is off."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS visit_clips (
            clip_id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL UNIQUE,
            source_id INTEGER,
            started_at REAL NOT NULL,
            first_bird_at REAL NOT NULL,
            duration_s REAL NOT NULL,
            size_bytes INTEGER NOT NULL,
            codec TEXT NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            checked_frames INTEGER NOT NULL CHECK(checked_frames > 0),
            detector_model_id TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS visit_clip_images (
            clip_id INTEGER NOT NULL
                REFERENCES visit_clips(clip_id) ON DELETE CASCADE,
            image_filename TEXT NOT NULL
                REFERENCES images(filename) ON DELETE CASCADE,
            PRIMARY KEY (clip_id, image_filename)
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_visit_clip_images_image "
        "ON visit_clip_images(image_filename)"
    )


@dataclass(frozen=True)
class NewClip:
    source_id: int | None
    # Unix time, so a clock change cannot reorder clips.
    started_at: float
    first_bird_at: float
    duration_s: float
    codec: str
    width: int
    height: int
    checked_frames: int
    detector_model_id: str


def clip_filename(started_at: float) -> str:
    """Local start time as file name, in the style of the photos."""
    return datetime.fromtimestamp(started_at).strftime("%Y%m%d_%H%M%S_%f") + ".mp4"


def _chunks(values: Iterable[object]) -> Iterable[list[object]]:
    items = list(values)
    for start in range(0, len(items), _CHUNK):
        yield items[start : start + _CHUNK]


# ---------------------------------------------------------------------------
# Publishing
# ---------------------------------------------------------------------------


def publish_clip(
    conn: sqlite3.Connection,
    paths: PathManager,
    staged: Path,
    clip: NewClip,
    photos: Iterable[str],
) -> int | None:
    """Move a checked clip into the archive and link it; None without a photo.

    The file comes first. A crash in between leaves a file without a row, which
    ``reconcile_clips`` removes; the other order would offer a missing video.
    """
    filename = clip_filename(clip.started_at)
    target = paths.get_clip_path(filename)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(filename + _PART_SUFFIX)
    moved = False
    try:
        with staged.open("rb") as source, part.open("xb") as copy:
            shutil.copyfileobj(source, copy, 1024 * 1024)
            copy.flush()
            os.fsync(copy.fileno())
        size = part.stat().st_size
        with conn:
            values = {"filename": filename, "size_bytes": size, **asdict(clip)}
            cursor = conn.execute(
                f"INSERT INTO visit_clips({', '.join(values)}) "
                f"VALUES ({', '.join(':' + name for name in values)})",
                values,
            )
            clip_id = int(cursor.lastrowid or 0)
            if link_photos(conn, clip_id, photos) == 0:
                raise LookupError("no photo of this visit is stored")
            os.replace(part, target)
            moved = True
    except LookupError:
        part.unlink(missing_ok=True)
        return None
    except BaseException:
        part.unlink(missing_ok=True)
        if moved:
            target.unlink(missing_ok=True)
        raise
    return clip_id


def link_photos(conn: sqlite3.Connection, clip_id: int, photos: Iterable[str]) -> int:
    """Link photos that still exist; the caller owns the transaction."""
    return sum(
        conn.execute(
            """INSERT OR IGNORE INTO visit_clip_images(clip_id, image_filename)
            SELECT c.clip_id, i.filename FROM visit_clips c, images i
            WHERE c.clip_id = ? AND i.filename = ?""",
            (clip_id, name),
        ).rowcount
        for name in photos
    )


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------


def clips_for_photos(
    conn: sqlite3.Connection, photos: Iterable[str]
) -> dict[str, sqlite3.Row]:
    """Return the clip of each photo; the one that started closest to it wins."""
    found: dict[str, sqlite3.Row] = {}
    for names in _chunks(dict.fromkeys(photos)):
        for row in conn.execute(
            f"""SELECT l.image_filename, c.* FROM visit_clip_images l
            JOIN visit_clips c ON c.clip_id = l.clip_id
            WHERE l.image_filename IN ({",".join("?" for _ in names)})
            ORDER BY c.started_at""",
            names,
        ):
            found[str(row["image_filename"])] = row
    return found


def clip_totals(conn: sqlite3.Connection, today: date) -> dict[str, int]:
    row = conn.execute(
        """SELECT COUNT(*), COALESCE(SUM(size_bytes), 0),
        COALESCE(SUM(substr(filename, 1, 8) = ?), 0) FROM visit_clips""",
        (today.strftime("%Y%m%d"),),
    ).fetchone()
    return {"stored": row[0], "stored_bytes": row[1], "stored_today": row[2]}


# ---------------------------------------------------------------------------
# Deletion
# ---------------------------------------------------------------------------


@dataclass
class ClipRemoval:
    clips: int = 0
    freed_bytes: int = 0
    errors: int = 0

    def add(self, other: ClipRemoval) -> None:
        self.clips += other.clips
        self.freed_bytes += other.freed_bytes
        self.errors += other.errors


def delete_clips(
    conn: sqlite3.Connection, paths: PathManager, clip_ids: Iterable[int]
) -> ClipRemoval:
    """Delete files, then rows. A file that cannot be deleted keeps its row."""
    removal = ClipRemoval()
    for clip_id in list(clip_ids):
        row = conn.execute(
            "SELECT filename FROM visit_clips WHERE clip_id = ?", (clip_id,)
        ).fetchone()
        if row is None:
            continue
        path = paths.contained_path(paths.get_clip_path(str(row[0])), paths.clips_dir)
        try:
            if path is None:
                raise ValueError("clip path leaves the clip folder")
            size = path.stat().st_size
            path.unlink()
            removal.freed_bytes += size
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            logger.warning("Visit clip %s could not be deleted: %s", clip_id, exc)
            removal.errors += 1
            continue
        with conn:
            conn.execute("DELETE FROM visit_clips WHERE clip_id = ?", (clip_id,))
        removal.clips += 1
    return removal


def remove_unlinked_clips(conn: sqlite3.Connection, paths: PathManager) -> ClipRemoval:
    """Delete clips whose last photo is gone. Never raises: callers delete photos."""
    try:
        orphans = [
            row[0]
            for row in conn.execute(
                """SELECT c.clip_id FROM visit_clips c WHERE NOT EXISTS (
                    SELECT 1 FROM visit_clip_images l JOIN images i
                    ON i.filename = l.image_filename WHERE l.clip_id = c.clip_id)"""
            )
        ]
        return delete_clips(conn, paths, orphans)
    except sqlite3.Error as exc:
        logger.warning("Clips without photos were not removed: %s", exc)
        return ClipRemoval(errors=1)


def reconcile_clips(
    conn: sqlite3.Connection, paths: PathManager, *, spare_newest_seconds: float = 0.0
) -> ClipRemoval:
    """Make files and rows agree again after a crash, a restore or a merge.

    ``spare_newest_seconds`` protects a clip that is being published right now.
    """
    removal = remove_unlinked_clips(conn, paths)
    known = {}
    for row in conn.execute("SELECT clip_id, filename FROM visit_clips"):
        known[str(row[1])] = int(row[0])
    newest = datetime.now().timestamp() - spare_newest_seconds
    present = set()
    for path in paths.clips_dir.glob("????-??-??/*"):
        name = path.name.removesuffix(_PART_SUFFIX)
        # Only files this module could have written.
        if not _CLIP_NAME.fullmatch(name) or paths.get_clip_path(name).parent != (
            path.parent
        ):
            continue
        if path.name in known:
            present.add(path.name)
            continue
        try:
            info = path.stat()
            if info.st_mtime <= newest or not spare_newest_seconds:
                path.unlink()
                removal.freed_bytes += info.st_size
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("Unknown clip file could not be deleted: %s", exc)
            removal.errors += 1
    missing = [clip_id for name, clip_id in known.items() if name not in present]
    removal.add(delete_clips(conn, paths, missing))
    for folder in paths.clips_dir.glob("????-??-??"):
        try:
            folder.rmdir()
        except OSError:
            # Still holds clips.
            pass
    return removal


# ---------------------------------------------------------------------------
# Which clips stay
# ---------------------------------------------------------------------------

# A photo in the trash can come back, so its star still counts.
_STARRED = """EXISTS (SELECT 1 FROM visit_clip_images l JOIN detections d
    ON d.image_filename = l.image_filename
    WHERE l.clip_id = c.clip_id AND d.is_favorite = 1)"""


def _ranked_unstarred(conn: sqlite3.Connection, day: str) -> list[int]:
    """Clips of one day, best first: the best of each species, then the rest."""
    clips = [
        int(row[0])
        for row in conn.execute(
            f"""SELECT c.clip_id FROM visit_clips c
            WHERE substr(c.filename, 1, 8) = ? AND NOT {_STARRED}
            ORDER BY c.started_at DESC""",
            (day,),
        )
    ]
    links: dict[str, list[int]] = {}
    for ids in _chunks(clips):
        for clip_id, name in conn.execute(
            f"""SELECT clip_id, image_filename FROM visit_clip_images
            WHERE clip_id IN ({",".join("?" for _ in ids)})""",
            ids,
        ):
            links.setdefault(str(name), []).append(int(clip_id))
    best: dict[int, tuple] = {}
    by_species: dict[str, dict[int, tuple]] = {}
    for names in _chunks(links):
        cursor = conn.execute(
            f"""SELECT image_filename, timestamp, species_key, is_favorite,
            quality_gallery_ok, ptz_origin, is_gallery_eligible, aesthetic_score,
            score, bbox_quality FROM current_observations
            WHERE active AND image_filename IN ({",".join("?" for _ in names)})""",
            names,
        )
        columns = [column[0] for column in cursor.description]
        for values in cursor:
            row = dict(zip(columns, tuple(values), strict=True))
            key = cover_sort_key(row)
            species = str(row["species_key"])
            for clip_id in links[str(row["image_filename"])]:
                best[clip_id] = max(best.get(clip_id, key), key)
                if species != "Unknown_species":
                    ranking = by_species.setdefault(species, {})
                    ranking[clip_id] = max(ranking.get(clip_id, key), key)
    first = {max(ranking, key=ranking.__getitem__) for ranking in by_species.values()}
    # Clips with only trashed photos have no key and leave first.
    return sorted(
        clips,
        key=lambda clip_id: (clip_id in first, clip_id in best, best.get(clip_id, ())),
        reverse=True,
    )


def trim_day(
    conn: sqlite3.Connection, paths: PathManager, day: date, limit: int
) -> ClipRemoval:
    return delete_clips(
        conn, paths, _ranked_unstarred(conn, day.strftime("%Y%m%d"))[limit:]
    )


def apply_retention(
    conn: sqlite3.Connection,
    paths: PathManager,
    today: date,
    *,
    stop_requested: Callable[[], bool] = lambda: False,
) -> ClipRemoval:
    """Nightly choice for every finished day. Starred photos keep their clip."""
    first_kept = (today - timedelta(days=KEEP_DAYS)).strftime("%Y%m%d")
    expired = conn.execute(
        f"""SELECT c.clip_id FROM visit_clips c
        WHERE substr(c.filename, 1, 8) < ? AND NOT {_STARRED}""",
        (first_kept,),
    ).fetchall()
    removal = delete_clips(conn, paths, [row[0] for row in expired])
    days = conn.execute(
        """SELECT substr(filename, 1, 8) AS day FROM visit_clips
        WHERE day < ? GROUP BY day HAVING COUNT(*) > ?""",
        (today.strftime("%Y%m%d"), CLIPS_PER_DAY),
    ).fetchall()
    for row in days:
        if stop_requested():
            break
        ranked = _ranked_unstarred(conn, str(row[0]))
        removal.add(delete_clips(conn, paths, ranked[CLIPS_PER_DAY:]))
    return removal


def free_space_from_clips(
    conn: sqlite3.Connection,
    paths: PathManager,
    *,
    target_bytes: int,
    free_bytes: Callable[[], int],
) -> ClipRemoval:
    """Delete the oldest unstarred clips until ``target_bytes`` are free."""
    removal = ClipRemoval()
    for row in conn.execute(
        f"""SELECT c.clip_id FROM visit_clips c WHERE NOT {_STARRED}
        ORDER BY c.started_at"""
    ).fetchall():
        if free_bytes() >= target_bytes:
            break
        removal.add(delete_clips(conn, paths, [row[0]]))
    return removal


def nightly_work_exists() -> bool:
    """Also true after the switch went off, until the last clip has expired.

    A power failure can leave a file without a row, so files count as well.
    """
    from config import get_config
    from utils.db import closing_connection

    with closing_connection() as conn:
        if conn.execute("SELECT 1 FROM visit_clips LIMIT 1").fetchone() is not None:
            return True
    clips_dir = PathManager(str(get_config()["OUTPUT_DIR"])).clips_dir
    return any(
        _CLIP_NAME.fullmatch(path.name.removesuffix(_PART_SUFFIX))
        for path in clips_dir.glob("????-??-??/*")
    )


def run_nightly(*, stop_requested: Callable[[], bool] = lambda: False) -> ClipRemoval:
    """Repair, then keep only the best clips of every finished day."""
    from config import get_config
    from utils.db import closing_connection

    paths = PathManager(str(get_config()["OUTPUT_DIR"]))
    with closing_connection() as conn:
        # An hour is far longer than storing one clip takes.
        removal = reconcile_clips(conn, paths, spare_newest_seconds=3600)
        removal.add(
            apply_retention(conn, paths, date.today(), stop_requested=stop_requested)
        )
    return removal
