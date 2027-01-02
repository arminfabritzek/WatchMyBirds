"""Nightly photo thinning: keep the best photos of each visit and day.

A busy feeder can produce thousands of near-identical photos of one species a
day. Once a capture day is complete, this module decides once which of its
camera photos stay and lists the rest for removal:

* visits are runs of one species with no pause longer than its event profile
  allows (``core.event_intelligence``), split at the capture day;
* each visit keeps at most ``per_visit`` photos and each species at most
  ``per_day`` photos a day. Places are handed out round by round — every visit
  its best photo first, then its second best — and when a round has more
  visits than places left, the visits are picked evenly over the day. Early
  visits therefore cannot use up the day's places;
* photos are ranked like species covers, with the crop sharpness inserted
  after the aesthetic score, so OpenCLIP scores count where they exist;
* favorites, answered or manually drawn photos, trash, imports and the best
  originals of each species are protected and count toward both limits. So is
  every photo with a bird whose species is not automatically confirmed: those
  wait in Review, and thinning must not decide for the reviewer.

Removal reuses the shared deletion planner (rule 8) under a write lock, so
any protection that appears after the decision still keeps the photo. Before
a photo's rows are removed, its observations are added to
``observation_rollups``; statistics read live rows plus that rollup.
"""

from __future__ import annotations

import logging
import sqlite3
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from config import photo_rule_number
from core.best_originals import best_original_keys, original_exists
from core.deletion_plan import THINNED_RULE, _time, plan_deletions
from core.event_intelligence import resolve_event_profile
from core.human_label_core import get_or_create_labeling_installation_id
from core.photo_preference import deletion_uses_stored_scores
from core.retention_core import (
    _remove_rows,
    _settings_from_config,
    _unlink_media,
    settings_for_plan,
)
from core.visit_clips import remove_unlinked_clips
from utils.cover_selection import cover_sort_key
from utils.db.connection import human_answers_migrated
from utils.path_manager import PathManager

logger = logging.getLogger(__name__)

# Only photos the station camera captured itself are thinned.
CAMERA_SOURCE_TYPE = "ipcam"
_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"


@dataclass(frozen=True)
class ThinningSettings:
    enabled_at: datetime | None
    per_visit: int
    per_day: int


def thinning_settings(settings: Mapping[str, Any]) -> ThinningSettings:
    """Read the switch, its activation stamp and both limits."""
    enabled_at = None
    if settings.get("THINNING_ENABLED") is True:
        enabled_at = _time(settings.get("THINNING_ENABLED_AT"))
    return ThinningSettings(
        enabled_at=enabled_at,
        per_visit=int(
            photo_rule_number("THINNING_PER_VISIT", settings.get("THINNING_PER_VISIT"))
        ),
        per_day=int(
            photo_rule_number("THINNING_PER_DAY", settings.get("THINNING_PER_DAY"))
        ),
    )


def local_stamp(moment: datetime) -> str:
    """Capture timestamps are naive local time; compare in that convention."""
    return moment.astimezone().strftime(_TIMESTAMP_FORMAT)


def _capture_time(value: object) -> datetime | None:
    try:
        return datetime.strptime(str(value)[:15], _TIMESTAMP_FORMAT)
    except ValueError:
        return None


@dataclass
class _Photo:
    filename: str
    captured: datetime
    eligible: bool
    # Best ranking key per species on this photo.
    keys: dict[str, tuple] = field(default_factory=dict)


@dataclass(frozen=True)
class VisitRecord:
    species_key: str
    start_timestamp: str
    end_timestamp: str
    images_total: int
    images_kept: int


@dataclass(frozen=True)
class DayDecision:
    day: str
    images_total: int
    removals: tuple[str, ...]
    visits: tuple[VisitRecord, ...]


def _rank_key(row: Mapping[str, Any]) -> tuple:
    cover = cover_sort_key(row)
    sharpness = row.get("sharpness_score")
    # Cover order up to the aesthetic score, then crop sharpness, then the
    # remaining cover criteria (detector score, box quality, time).
    return (*cover[:5], -1.0 if sharpness is None else float(sharpness), *cover[5:])


def _day_photos(
    conn: sqlite3.Connection,
    day: date,
    *,
    not_before: str,
    best_keys: frozenset[str],
    stored_scores: bool = True,
) -> dict[str, _Photo]:
    start = day.strftime("%Y%m%d") + "_000000"
    end = (day + timedelta(days=1)).strftime("%Y%m%d") + "_000000"
    lower = max(start, not_before)
    protected_images = {
        row[0]
        for row in conn.execute(
            """SELECT DISTINCT image_filename FROM current_human_label_facts
            WHERE image_filename IN (
                SELECT filename FROM images WHERE timestamp >= ? AND timestamp < ?)""",
            (lower, end),
        )
    }
    photos: dict[str, _Photo] = {}
    for row in conn.execute(
        """SELECT o.object_key, o.detection_id, o.manual_object_id,
        o.image_filename, o.timestamp, o.source_type, o.status, o.is_favorite,
        o.answered, o.has_current_answer, o.admitted, o.species_key,
        o.quality_gallery_ok,
        o.ptz_origin, o.is_gallery_eligible, o.aesthetic_score, o.score,
        o.bbox_quality, d.sharpness_score, d.clip_prompt_score, d.aesthetic_scorer
        FROM current_observations o
        LEFT JOIN detections d ON d.detection_id = o.detection_id
        WHERE o.timestamp >= ? AND o.timestamp < ?
        ORDER BY o.timestamp, o.object_key""",
        (lower, end),
    ):
        row = dict(row)
        if not stored_scores:
            # Switch night of a personal scorer: rank by the prompt pair. The
            # AI picks were all just chosen again with the new scorer and
            # outrank the score, so they must not decide either.
            row["is_gallery_eligible"] = 0
            if (row["aesthetic_scorer"] or "prompt") != "prompt":
                row["aesthetic_score"] = row["clip_prompt_score"]
        name = str(row["image_filename"])
        if row["source_type"] != CAMERA_SOURCE_TYPE:
            # Imports never take part, not even as protected photos.
            continue
        captured = _capture_time(row["timestamp"])
        if captured is None:
            continue
        photo = photos.get(name)
        if photo is None:
            photo = photos[name] = _Photo(
                name, captured, eligible=name not in protected_images
            )
        protected = (
            row["detection_id"] is None
            or row["status"] == "rejected"
            or bool(row["is_favorite"])
            or bool(row["answered"])
            or bool(row["has_current_answer"])
            or not row["admitted"]
            or row["object_key"] in best_keys
        )
        if protected:
            photo.eligible = False
        species = str(row["species_key"] or "Unknown_species")
        key = _rank_key(row)
        if species not in photo.keys or key > photo.keys[species]:
            photo.keys[species] = key
    return photos


def _visits(photos: list[_Photo], species: str) -> list[list[_Photo]]:
    profile = resolve_event_profile(species)
    gap = timedelta(minutes=profile.gap_minutes)
    longest = timedelta(minutes=profile.max_duration_minutes)
    visits: list[list[_Photo]] = []
    for photo in sorted(photos, key=lambda item: (item.captured, item.filename)):
        if (
            visits
            and photo.captured - visits[-1][-1].captured <= gap
            and photo.captured - visits[-1][0].captured <= longest
        ):
            visits[-1].append(photo)
        else:
            visits.append([photo])
    return visits


def _spread(items: list[Any], count: int) -> list[Any]:
    """Pick ``count`` items evenly over ``items``, which are in time order."""
    if count >= len(items):
        return list(items)
    return [items[int(index * len(items) / count)] for index in range(count)]


def select_day(
    photos: Mapping[str, _Photo], *, per_visit: int, per_day: int
) -> tuple[set[str], list[VisitRecord]]:
    """Return the kept photo names and one record per species visit."""
    by_species: dict[str, list[_Photo]] = defaultdict(list)
    for photo in photos.values():
        for species in photo.keys:
            by_species[species].append(photo)
    kept = {name for name, photo in photos.items() if not photo.eligible}
    visit_lists: list[tuple[str, list[_Photo]]] = []
    for species, members in sorted(by_species.items()):
        visits = _visits(members, species)
        visit_lists.extend((species, visit) for visit in visits)
        used = len({photo.filename for photo in members if not photo.eligible})
        counts = [sum(not photo.eligible for photo in visit) for visit in visits]
        queues = [
            sorted(
                (photo for photo in visit if photo.eligible),
                key=lambda photo, s=species: (photo.keys[s], photo.filename),
                reverse=True,
            )
            for visit in visits
        ]
        positions = [0] * len(visits)
        remaining = per_day - used
        while remaining > 0:
            open_visits = [
                index
                for index in range(len(visits))
                if counts[index] < per_visit and positions[index] < len(queues[index])
            ]
            if not open_visits:
                break
            for index in _spread(open_visits, remaining):
                kept.add(queues[index][positions[index]].filename)
                positions[index] += 1
                counts[index] += 1
                remaining -= 1
    records = [
        VisitRecord(
            species_key=species,
            start_timestamp=visit[0].captured.strftime(_TIMESTAMP_FORMAT),
            end_timestamp=visit[-1].captured.strftime(_TIMESTAMP_FORMAT),
            images_total=len(visit),
            images_kept=sum(photo.filename in kept for photo in visit),
        )
        for species, visit in visit_lists
    ]
    return kept, records


def decide_day(
    conn: sqlite3.Connection,
    day: date,
    settings: ThinningSettings,
    *,
    best_keys: frozenset[str],
    stored_scores: bool = True,
) -> DayDecision:
    """Decide one complete capture day without writing anything.

    ``stored_scores=False`` ranks by the prompt pair instead of a personal
    scorer that took over today (see ``deletion_uses_stored_scores``).
    """
    if settings.enabled_at is None:
        raise ValueError("Thinning is off")
    photos = _day_photos(
        conn,
        day,
        not_before=local_stamp(settings.enabled_at),
        best_keys=best_keys,
        stored_scores=stored_scores,
    )
    kept, visits = select_day(
        photos, per_visit=settings.per_visit, per_day=settings.per_day
    )
    removals = tuple(
        sorted(
            name
            for name, photo in photos.items()
            if photo.eligible and name not in kept
        )
    )
    return DayDecision(day.strftime("%Y%m%d"), len(photos), removals, tuple(visits))


def pending_days(
    conn: sqlite3.Connection, settings: ThinningSettings, now: datetime
) -> list[date]:
    """Complete capture days since activation that were never decided."""
    if settings.enabled_at is None:
        return []
    first = settings.enabled_at.astimezone().date()
    today = now.astimezone().date()
    decided = {row[0] for row in conn.execute("SELECT day FROM thinning_days")}
    days = []
    current = first
    while current < today:
        if current.strftime("%Y%m%d") not in decided:
            days.append(current)
        current += timedelta(days=1)
    return days


def _record_decision(
    conn: sqlite3.Connection,
    decision: DayDecision,
    settings: ThinningSettings,
    now: datetime,
) -> None:
    conn.execute(
        """INSERT INTO thinning_days
        (day, decided_at, per_visit, per_day, images_total, images_selected)
        VALUES (?,?,?,?,?,?)""",
        (
            decision.day,
            now.isoformat(),
            settings.per_visit,
            settings.per_day,
            decision.images_total,
            len(decision.removals),
        ),
    )
    conn.executemany(
        """INSERT INTO thinning_visits
        (day, species_key, start_timestamp, end_timestamp, images_total, images_kept)
        VALUES (?,?,?,?,?,?)""",
        [
            (
                decision.day,
                visit.species_key,
                visit.start_timestamp,
                visit.end_timestamp,
                visit.images_total,
                visit.images_kept,
            )
            for visit in decision.visits
        ],
    )
    conn.executemany(
        "INSERT OR IGNORE INTO thinning_candidates (image_filename, day) VALUES (?,?)",
        [(name, decision.day) for name in decision.removals],
    )


def _best_keys(
    conn: sqlite3.Connection, settings: Mapping[str, Any], paths: PathManager
) -> frozenset[str]:
    limit = settings_for_plan(dict(settings)).best_per_species
    return best_original_keys(conn, limit, media_exists=original_exists(paths))


def decide_pending_days(
    conn: sqlite3.Connection,
    output_dir: str,
    settings: Mapping[str, Any],
    now: datetime | None = None,
    *,
    stop_requested: Callable[[], bool] | None = None,
) -> list[DayDecision]:
    """Decide every complete, undecided day once, each in one transaction."""
    if conn.in_transaction:
        raise ValueError("Thinning requires its own transactions")
    now = now or datetime.now(UTC)
    thinning = thinning_settings(settings)
    days = pending_days(conn, thinning, now)
    if not days:
        return []
    paths = PathManager(str(Path(output_dir).resolve()))
    best_keys = _best_keys(conn, settings, paths)
    stored_scores = deletion_uses_stored_scores(conn, now)
    decisions = []
    for day in days:
        if stop_requested and stop_requested():
            break
        conn.execute("BEGIN IMMEDIATE")
        try:
            if conn.execute(
                "SELECT 1 FROM thinning_days WHERE day=?", (day.strftime("%Y%m%d"),)
            ).fetchone():
                conn.rollback()
                continue
            decision = decide_day(
                conn, day, thinning, best_keys=best_keys, stored_scores=stored_scores
            )
            _record_decision(conn, decision, thinning, now)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        decisions.append(decision)
    return decisions


_ROLLUP_SQL = """INSERT INTO observation_rollups
    (installation_id, species_key, hour, classifier_model_id, model_missing,
     admitted, unknown_bird, objects, first_timestamp, last_timestamp)
    VALUES (?,?,?,?,?,?,?,1,?,?)
    ON CONFLICT(installation_id, species_key, hour, classifier_model_id,
        model_missing, admitted, unknown_bird)
    DO UPDATE SET objects = objects + excluded.objects,
        first_timestamp = MIN(first_timestamp, excluded.first_timestamp),
        last_timestamp = MAX(last_timestamp, excluded.last_timestamp)"""


def _roll_up(
    conn: sqlite3.Connection, installation_id: str, detection_ids: list[int]
) -> int:
    """Move the statistics of observations about to be removed into the rollup."""
    if not detection_ids:
        return 0
    marks = ",".join("?" for _ in detection_ids)
    rows = conn.execute(
        f"""SELECT species_key, timestamp, classifier_model_id, admitted,
        unknown_bird FROM current_observations
        WHERE detection_id IN ({marks})""",
        detection_ids,
    ).fetchall()
    for row in rows:
        stamp = str(row["timestamp"])
        conn.execute(
            _ROLLUP_SQL,
            (
                installation_id,
                row["species_key"],
                stamp[:11],
                row["classifier_model_id"] or "",
                int(row["classifier_model_id"] is None),
                int(bool(row["admitted"])),
                int(bool(row["unknown_bird"])),
                stamp,
                stamp,
            ),
        )
    return len(rows)


def execute_removals(
    conn: sqlite3.Connection,
    output_dir: str,
    settings_provider: Callable[[], dict[str, Any]],
    now: datetime | None = None,
    *,
    batch_size: int = 200,
    stop_requested: Callable[[], bool] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Remove listed photos, one write-locked transaction each.

    Each photo is planned afresh under the lock. A photo that gained any
    protection since its day was decided, or was captured before the current
    activation stamp, leaves the list and stays. Files go before rows; a
    missing file does not stop the row cleanup.
    """
    if conn.in_transaction:
        raise ValueError("Thinning requires its own transactions")
    if not human_answers_migrated(conn):
        raise RuntimeError("Human-answer migration is incomplete; thinning is disabled")
    now = now or datetime.now(UTC)
    paths = PathManager(str(Path(output_dir).resolve()))
    result: dict[str, Any] = dict(
        removed_photos=0,
        kept_photos=0,
        deleted_files=0,
        missing_files=0,
        deleted_rows=0,
        rolled_up=0,
        freed_bytes=0,
        errors=0,
        stopped=False,
        disabled=False,
        pending=conn.execute("SELECT COUNT(*) FROM thinning_candidates").fetchone()[0],
    )
    current = settings_provider()
    best_keys = _best_keys(conn, current, paths)
    # Merges tell stations apart by this ID; see utils.restore.
    installation_id = get_or_create_labeling_installation_id(str(paths.base_dir))
    newest_fact = conn.execute(
        "SELECT COALESCE(MAX(fact_id), 0) FROM human_label_facts"
    ).fetchone()[0]
    after = ""
    while True:
        names = [
            row[0]
            for row in conn.execute(
                """SELECT image_filename FROM thinning_candidates
                WHERE image_filename > ? ORDER BY image_filename LIMIT ?""",
                (after, batch_size),
            )
        ]
        if not names:
            break
        after = names[-1]
        for name in names:
            if stop_requested and stop_requested():
                result["stopped"] = True
                break
            conn.execute("BEGIN IMMEDIATE")
            try:
                current = settings_provider()
                thinning = thinning_settings(current)
                if thinning.enabled_at is None:
                    result["disabled"] = True
                    conn.rollback()
                    break
                fact = conn.execute(
                    "SELECT COALESCE(MAX(fact_id), 0) FROM human_label_facts"
                ).fetchone()[0]
                if fact != newest_fact:
                    # A correction elsewhere can promote this photo among the
                    # best of its species.
                    best_keys = _best_keys(conn, current, paths)
                    newest_fact = fact
                removed = _remove_one(
                    conn,
                    paths,
                    installation_id,
                    name,
                    current,
                    thinning,
                    best_keys,
                    now,
                    result,
                )
                conn.execute(
                    "DELETE FROM thinning_candidates WHERE image_filename=?", (name,)
                )
                conn.commit()
                result["removed_photos" if removed else "kept_photos"] += 1
            except (OSError, ValueError, sqlite3.Error) as exc:
                logger.warning("Photo thinning failed for %s: %s", name, exc)
                conn.rollback()
                result["errors"] += 1
            except Exception:
                conn.rollback()
                raise
        if progress_callback:
            progress_callback(dict(result))
        if result["stopped"] or result["disabled"]:
            break
    if result["removed_photos"]:
        remove_unlinked_clips(conn, paths)
    result["pending"] = conn.execute(
        "SELECT COUNT(*) FROM thinning_candidates"
    ).fetchone()[0]
    return result


def _remove_one(
    conn: sqlite3.Connection,
    paths: PathManager,
    installation_id: str,
    name: str,
    settings: Mapping[str, Any],
    thinning: ThinningSettings,
    best_keys: frozenset[str],
    now: datetime,
    result: dict[str, Any],
) -> bool:
    image = conn.execute(
        "SELECT timestamp FROM images WHERE filename=?", (name,)
    ).fetchone()
    if image is None or thinning.enabled_at is None:
        return False
    if str(image["timestamp"]) < local_stamp(thinning.enabled_at):
        return False
    photo = next(
        plan_deletions(
            conn,
            settings_for_plan(dict(settings)),
            now,
            paths=paths,
            filenames=[name],
            automatic_deletion_enabled_at=thinning.enabled_at,
            best_keys=best_keys,
            thinned=frozenset({name}),
        ),
        None,
    )
    if photo is None or not photo.objects:
        return False
    if any(
        action.action != "delete" or action.rule != THINNED_RULE
        for action in photo.objects.values()
    ):
        return False
    if any(item.error for item in photo.files):
        raise ValueError("Photo contains an unsafe or unavailable media path")
    for item in photo.files:
        if not item.decision.due(now):
            continue
        try:
            result["freed_bytes"] += _unlink_media(paths, item.reference, item.category)
            result["deleted_files"] += 1
        except FileNotFoundError:
            result["missing_files"] += 1
    result["rolled_up"] += _roll_up(
        conn,
        installation_id,
        [
            int(row.key)
            for row in photo.rows
            if row.table == "detections" and row.decision.due(now)
        ],
    )
    result["deleted_rows"] += _remove_rows(conn, photo, now)
    return True


def run(
    *,
    stop_requested: Callable[[], bool] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Decide complete days, then remove the listed photos."""
    from config import get_config
    from utils.db import closing_connection

    output_dir = str(get_config()["OUTPUT_DIR"])
    settings = _settings_from_config()
    with closing_connection() as conn:
        decisions = decide_pending_days(
            conn, output_dir, settings, stop_requested=stop_requested
        )
        result = execute_removals(
            conn,
            output_dir,
            _settings_from_config,
            stop_requested=stop_requested,
            progress_callback=progress_callback,
        )
    result["decided_days"] = len(decisions)
    result["selected_photos"] = sum(len(item.removals) for item in decisions)
    return result


def status() -> dict[str, Any]:
    """Pending removals and the latest decided day, for Settings."""
    from utils.db import closing_connection

    with closing_connection() as conn:
        pending = conn.execute("SELECT COUNT(*) FROM thinning_candidates").fetchone()[0]
        latest = conn.execute(
            """SELECT day, images_total, images_selected FROM thinning_days
            ORDER BY day DESC LIMIT 1"""
        ).fetchone()
    return dict(pending=pending, latest=dict(latest) if latest else None)
