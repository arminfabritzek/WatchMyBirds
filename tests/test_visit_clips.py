"""Stored clips: links, which ones stay, and that none outlives its photos."""

from __future__ import annotations

import os
import re
import sqlite3
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from config import get_config
from core import photo_thinning, retention_core
from core.storage_accounting import _category
from core.storage_pressure import StoragePressure
from core.visit_clips import (
    CLIPS_PER_DAY,
    KEEP_DAYS,
    NewClip,
    apply_retention,
    clip_filename,
    clips_for_photos,
    delete_clips,
    free_space_from_clips,
    link_photos,
    nightly_work_exists,
    publish_clip,
    reconcile_clips,
    run_nightly,
    trim_day,
)
from tests import test_photo_thinning as thinning
from tests.retention_helpers import seed_image
from tests.test_photo_deletion_plan import case as case
from utils.db.connection import closing_connection
from utils.file_gc import hard_delete_detections
from utils.path_manager import PathManager
from web.services import nightly_job_hub
from web.services.nightly_jobs import ClipsJob

Case = tuple[sqlite3.Connection, PathManager]
DAY = datetime(2024, 1, 1, 8)
TODAY = date(2024, 1, 3)


def _photo(
    conn: sqlite3.Connection,
    paths: PathManager,
    moment: datetime,
    *,
    species: str = "Parus_major",
    score: float = 0.5,
    aesthetic: float | None = None,
    favorite: bool = False,
) -> str:
    name = moment.strftime("%Y%m%d_%H%M%S_%f") + ".jpg"
    seed_image(conn, name, paths.base_dir, favorite=favorite)
    conn.execute(
        """UPDATE detections SET od_class_name=?, score=?, aesthetic_score=?,
        decision_state='confirmed', decision_level='species'
        WHERE image_filename=?""",
        (species, score, aesthetic, name),
    )
    conn.commit()
    return name


def _clip(
    conn: sqlite3.Connection,
    paths: PathManager,
    photos: list[str],
    moment: datetime,
    *,
    size: int = 1000,
) -> int:
    staged = paths.base_dir / "staged.mp4"
    staged.write_bytes(b"v" * size)
    clip_id = publish_clip(
        conn,
        paths,
        staged,
        NewClip(
            source_id=None,
            started_at=moment.timestamp(),
            first_bird_at=moment.timestamp() + 5,
            duration_s=15.0,
            codec="h264",
            width=1920,
            height=1080,
            checked_frames=30,
            detector_model_id="model",
        ),
        photos,
    )
    staged.unlink()
    assert clip_id is not None
    return clip_id


def _visit(
    conn: sqlite3.Connection, paths: PathManager, moment: datetime, **photo: object
) -> int:
    return _clip(conn, paths, [_photo(conn, paths, moment, **photo)], moment)


def _ids(conn: sqlite3.Connection) -> set[int]:
    return {row[0] for row in conn.execute("SELECT clip_id FROM visit_clips")}


def _files(paths: PathManager) -> set[str]:
    return {path.name for path in paths.clips_dir.rglob("*") if path.is_file()}


def _agree(conn: sqlite3.Connection, paths: PathManager) -> bool:
    return _files(paths) == {
        row[0] for row in conn.execute("SELECT filename FROM visit_clips")
    }


# --- storing and finding ---------------------------------------------------


def test_clip_is_found_through_its_photo(case: Case) -> None:
    conn, paths = case
    first = _photo(conn, paths, DAY)
    second = _photo(conn, paths, DAY + timedelta(seconds=20))
    clip_id = _clip(conn, paths, [first], DAY)
    with conn:
        assert link_photos(conn, clip_id, [second, "20240101_gone.jpg"]) == 1
    found = clips_for_photos(conn, [first, second, "other.jpg"])
    assert {name: row["clip_id"] for name, row in found.items()} == {
        first: clip_id,
        second: clip_id,
    }
    path = paths.get_clip_path(found[first]["filename"])
    assert path.parent.name == "2024-01-01" and path.stat().st_size == 1000
    assert _category(path.relative_to(paths.base_dir)) == "visit_clips"


def test_clip_without_an_existing_photo_leaves_nothing(case: Case) -> None:
    conn, paths = case
    staged = paths.base_dir / "staged.mp4"
    staged.write_bytes(b"v")
    clip = NewClip(None, DAY.timestamp(), 0, 15, "h264", 1, 1, 1, "model")
    assert publish_clip(conn, paths, staged, clip, ["missing.jpg"]) is None
    assert _files(paths) == set() and _ids(conn) == set()


def test_failed_row_leaves_no_file(case: Case) -> None:
    conn, paths = case
    photo = _photo(conn, paths, DAY)
    staged = paths.base_dir / "staged.mp4"
    staged.write_bytes(b"v")
    unchecked = NewClip(None, DAY.timestamp(), 0, 15, "h264", 1, 1, 0, "model")
    with pytest.raises(sqlite3.IntegrityError):
        publish_clip(conn, paths, staged, unchecked, [photo])
    assert _files(paths) == set()


def test_repeated_hour_when_clocks_go_back_keeps_both_clips(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn, paths = case
    monkeypatch.setenv("TZ", "Europe/Berlin")
    time.tzset()
    try:
        early = datetime(2024, 10, 27, 0, 30, 0, 1, tzinfo=UTC)
        late = early + timedelta(hours=1, microseconds=1)
        photo = _photo(conn, paths, DAY)
        ids = [_clip(conn, paths, [photo], moment) for moment in (early, late)]
        assert clip_filename(early.timestamp())[:13] == "20241027_0230"
        assert clip_filename(late.timestamp())[:13] == "20241027_0230"
        order = conn.execute("SELECT clip_id FROM visit_clips ORDER BY started_at")
        assert [row[0] for row in order] == ids
    finally:
        monkeypatch.undo()
        time.tzset()


# --- which clips stay ------------------------------------------------------


def test_every_species_keeps_its_best_clip_before_any_gets_a_second(
    case: Case,
) -> None:
    conn, paths = case
    # Any species of any continent; the rule only compares photos.
    rare = ["Cyanocitta_cristata", "Trichoglossus_moluccanus", "Turdus_merula"]
    common = [
        _visit(conn, paths, DAY + timedelta(minutes=i), score=0.9) for i in range(25)
    ]
    best = [
        _visit(conn, paths, DAY + timedelta(hours=1, minutes=i), species=s, score=0.2)
        for i, s in enumerate(rare)
    ]
    weaker = [
        _visit(conn, paths, DAY + timedelta(hours=2, minutes=i), species=s, score=0.1)
        for i, s in enumerate(rare)
    ]
    removal = apply_retention(conn, paths, TODAY)
    kept = _ids(conn)
    assert len(kept) == CLIPS_PER_DAY and removal.clips == 31 - CLIPS_PER_DAY
    assert set(best) <= kept
    assert not set(weaker) & kept
    assert len(kept & set(common)) == CLIPS_PER_DAY - len(rare)
    assert _agree(conn, paths)


def test_one_species_keeps_the_best_photos_also_without_night_scores(
    case: Case,
) -> None:
    conn, paths = case
    ids = [
        _visit(conn, paths, DAY + timedelta(minutes=i), score=i / 100)
        for i in range(30)
    ]
    apply_retention(conn, paths, TODAY)
    assert _ids(conn) == set(ids[-CLIPS_PER_DAY:])
    assert apply_retention(conn, paths, TODAY).clips == 0


def test_night_scores_decide_before_the_detector_score(case: Case) -> None:
    conn, paths = case
    liked = _visit(conn, paths, DAY, score=0.1, aesthetic=0.9)
    plain = _visit(conn, paths, DAY + timedelta(minutes=1), score=0.9, aesthetic=0.1)
    trim_day(conn, paths, DAY.date(), 1)
    assert _ids(conn) == {liked} and plain not in _ids(conn)


def test_starred_clips_stay_and_do_not_use_places(case: Case) -> None:
    conn, paths = case
    starred = [
        _visit(conn, paths, DAY + timedelta(minutes=i), score=0.01, favorite=True)
        for i in range(3)
    ]
    for i in range(25):
        _visit(conn, paths, DAY + timedelta(hours=1, minutes=i))
    apply_retention(conn, paths, TODAY)
    assert len(_ids(conn)) == CLIPS_PER_DAY + 3
    apply_retention(conn, paths, TODAY + timedelta(days=400))
    assert _ids(conn) == set(starred)


def test_star_removed_later_ends_the_protection(case: Case) -> None:
    conn, paths = case
    _visit(conn, paths, DAY, favorite=True)
    conn.execute("UPDATE detections SET is_favorite=0")
    conn.commit()
    apply_retention(conn, paths, TODAY + timedelta(days=KEEP_DAYS))
    assert _ids(conn) == set()


def test_today_is_left_alone_and_thirty_days_are_kept(case: Case) -> None:
    conn, paths = case
    today = datetime(2024, 3, 1, 0, 0, 1)
    current = [_visit(conn, paths, today + timedelta(minutes=i)) for i in range(25)]
    oldest_kept = _visit(conn, paths, today - timedelta(days=KEEP_DAYS))
    _visit(conn, paths, today - timedelta(days=KEEP_DAYS, seconds=2))
    apply_retention(conn, paths, today.date())
    assert _ids(conn) == {*current, oldest_kept}


def test_a_busy_month_stays_below_the_calculated_limit(case: Case) -> None:
    conn, paths = case
    # 24 visits a day stand for 90 or 400: only the choice matters here.
    for day in range(KEEP_DAYS + 5):
        start = datetime(2024, 1, 1, 8) + timedelta(days=day)
        photos = [
            _photo(conn, paths, start + timedelta(minutes=i), score=i / 50)
            for i in range(24)
        ]
        for i, photo in enumerate(photos):
            _clip(conn, paths, [photo], start + timedelta(minutes=i), size=10)
        apply_retention(conn, paths, start.date() + timedelta(days=1))
        assert len(_ids(conn)) <= CLIPS_PER_DAY * (KEEP_DAYS + 1)
    assert len(_ids(conn)) == CLIPS_PER_DAY * KEEP_DAYS
    assert _agree(conn, paths)


# --- deletion follows the photos -------------------------------------------


def test_clip_stays_until_its_last_photo_is_deleted(case: Case) -> None:
    conn, paths = case
    names = [_photo(conn, paths, DAY + timedelta(seconds=i)) for i in range(2)]
    _clip(conn, paths, names, DAY)
    conn.execute("UPDATE detections SET status='rejected'")
    conn.commit()
    assert _files(paths), "photos in the trash can come back"
    for index, name in enumerate(names):
        (detection,) = conn.execute(
            "SELECT detection_id FROM detections WHERE image_filename=?", (name,)
        ).fetchone()
        hard_delete_detections(conn, [detection])
        assert len(_files(paths)) == 1 - index
    assert _ids(conn) == set()


def test_photo_retention_removes_the_clip_with_the_row(case: Case) -> None:
    conn, paths = case
    _visit(conn, paths, DAY)
    settings = {
        "AUTOMATIC_DELETION_ENABLED": True,
        "AUTOMATIC_DELETION_ENABLED_AT": "2023-01-01T00:00:00+00:00",
        "BEST_ORIGINALS_PER_SPECIES": 0,
        "KEEP_ANSWERED_PHOTOS_FOR_TRAINING": False,
    }
    later = datetime(2024, 3, 1, tzinfo=UTC)
    keep = {**settings, "OLD_BIRD_PHOTOS": "keep_previews"}
    retention_core.execute_plan(conn, str(paths.base_dir), keep, later)
    assert _files(paths), "the row is still there, so is the clip"
    conn.execute(
        "UPDATE detections SET status='rejected', trashed_at='2024-01-05T00:00:00+00:00'"
    )
    conn.commit()
    result = retention_core.execute_plan(conn, str(paths.base_dir), keep, later)
    assert result["deleted_rows"] > 0
    assert _files(paths) == set() and _ids(conn) == set()


def test_thinned_photos_take_their_clip_along(case: Case) -> None:
    conn, paths = case
    clips = {}
    for i in range(4):
        name, _ = thinning.add(conn, paths, f"08000{i}")
        moment = DAY + timedelta(seconds=i)
        clips[name] = _clip(conn, paths, [name], moment)
    result = thinning.run(conn, paths)
    assert result["removed_photos"] == 2
    left = {row[0] for row in conn.execute("SELECT filename FROM images")}
    assert _ids(conn) == {clip for name, clip in clips.items() if name in left}
    assert _agree(conn, paths)


# --- damage ----------------------------------------------------------------


def test_missing_file_does_not_stop_the_row(case: Case) -> None:
    conn, paths = case
    clip_id = _visit(conn, paths, DAY)
    next(paths.clips_dir.rglob("*.mp4")).unlink()
    assert delete_clips(conn, paths, [clip_id]).clips == 1
    assert _ids(conn) == set()


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores folder permissions")
def test_file_that_cannot_be_deleted_keeps_its_row(case: Case) -> None:
    conn, paths = case
    clip_id = _visit(conn, paths, DAY)
    folder = next(paths.clips_dir.iterdir())
    folder.chmod(0o500)
    try:
        removal = delete_clips(conn, paths, [clip_id])
    finally:
        folder.chmod(0o700)
    assert (removal.clips, removal.errors) == (0, 1)
    assert _ids(conn) == {clip_id} and _agree(conn, paths)


def test_path_outside_the_folder_is_never_deleted(case: Case) -> None:
    conn, paths = case
    clip_id = _visit(conn, paths, DAY)
    outside = paths.base_dir / "keep.mp4"
    outside.write_text("important")
    conn.execute("UPDATE visit_clips SET filename='../../keep.mp4'")
    conn.commit()
    assert delete_clips(conn, paths, [clip_id]).errors == 1
    assert outside.exists()


def test_start_repairs_files_without_rows_and_rows_without_files(case: Case) -> None:
    conn, paths = case
    good, gone = _visit(conn, paths, DAY), _visit(conn, paths, DAY + timedelta(hours=1))
    folder = paths.clips_dir / "2024-01-01"
    row = conn.execute("SELECT filename FROM visit_clips WHERE clip_id=?", (gone,))
    (folder / row.fetchone()[0]).unlink()
    (folder / "20240101_100000_000000.mp4").write_bytes(b"orphan")
    (folder / "20240101_110000_000000.mp4.part").write_bytes(b"half")
    (folder / "holiday.mp4").write_bytes(b"not ours")
    (paths.clips_dir / "2024-01-02").mkdir()
    reconcile_clips(conn, paths)
    assert _ids(conn) == {good}
    assert len(_files(paths)) == 2 and "holiday.mp4" in _files(paths)
    assert not (paths.clips_dir / "2024-01-02").exists()


def test_clip_whose_photo_went_under_an_older_version_is_removed(case: Case) -> None:
    """0.5.19 deletes photos without knowing about clips."""
    conn, paths = case
    # Recent: old clips go anyway.
    day = datetime.now().replace(hour=8, minute=0, second=0) - timedelta(days=1)
    kept, orphan = (
        _visit(conn, paths, day),
        _visit(conn, paths, day + timedelta(hours=1)),
    )
    conn.execute(
        """DELETE FROM images WHERE filename IN
        (SELECT image_filename FROM visit_clip_images WHERE clip_id = ?)""",
        (orphan,),
    )
    conn.commit()
    assert _ids(conn) == {kept, orphan}

    assert nightly_work_exists(), "also while clips are switched off"
    run_nightly()
    assert _ids(conn) == {kept} and _agree(conn, paths)


def test_file_left_by_a_power_failure_is_removed_without_any_row(case: Case) -> None:
    _, paths = case
    assert not nightly_work_exists()
    path = paths.get_clip_path("20240101_100000_000000.mp4.part")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"half")
    os.utime(path, (1, 1))
    assert nightly_work_exists()
    run_nightly()
    assert not path.exists() and not nightly_work_exists()


def test_clip_being_stored_right_now_is_spared_at_night(case: Case) -> None:
    conn, paths = case
    path = paths.get_clip_path("20240101_100000_000000.mp4.part")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"half")
    reconcile_clips(conn, paths, spare_newest_seconds=3600)
    assert path.exists()
    os.utime(path, (1, 1))
    reconcile_clips(conn, paths, spare_newest_seconds=3600)
    assert not path.exists()


# --- disk space ------------------------------------------------------------


def test_oldest_unstarred_clips_go_first_when_space_is_short(case: Case) -> None:
    conn, paths = case
    starred = _visit(conn, paths, DAY - timedelta(days=9), favorite=True)
    ids = [_visit(conn, paths, DAY + timedelta(hours=i)) for i in range(4)]

    def free() -> int:
        return 5000 - sum(p.stat().st_size for p in paths.clips_dir.rglob("*.mp4"))

    removal = free_space_from_clips(conn, paths, target_bytes=2000, free_bytes=free)
    assert removal.clips == 2 and removal.freed_bytes == 2000
    assert _ids(conn) == {starred, *ids[2:]}


@pytest.mark.parametrize("automatic", [True, False])
def test_storage_pressure_takes_clips_before_any_photo(
    case: Case, automatic: bool
) -> None:
    conn, paths = case
    for i in range(3):
        _visit(conn, paths, DAY + timedelta(hours=i))
    photos = {path for path in paths.originals_dir.rglob("*.jpg")}
    settings = {
        "AUTOMATIC_DELETION_ENABLED": automatic,
        "AUTOMATIC_DELETION_ENABLED_AT": "2023-01-01T00:00:00+00:00",
        "BEST_ORIGINALS_PER_SPECIES": 0,
        "KEEP_ANSWERED_PHOTOS_FOR_TRAINING": False,
    }

    def free() -> int:
        return 10_000 - sum(p.stat().st_size for p in paths.clips_dir.rglob("*.mp4"))

    guard = StoragePressure(
        str(paths.base_dir), free_bytes=free, settings_provider=lambda: settings
    )
    guard.recover(9000)
    assert len(_files(paths)) == 1
    assert {path for path in paths.originals_dir.rglob("*.jpg")} == photos
    assert not guard.status()["paused"]


# --- nightly job and backup --------------------------------------------------


def test_nightly_job_waits_for_scores_and_thinning(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn, paths = case
    job = ClipsJob()
    assert not job.requires_night_pause
    finished = {"sharpness", "aesthetic_tagger", "photo_thinning"}
    monkeypatch.setattr(
        "web.services.nightly_jobs.clips_job.finished_for_tonight",
        lambda name, *, night_pause_possible: name in finished,
    )
    assert not job.should_run_in_daily_loop(), "a station without clips has no work"
    _visit(conn, paths, DAY)
    # The switch does not matter: old clips still expire.
    assert get_config()["VISIT_CLIPS_ENABLED"] is False
    assert nightly_work_exists() and job.should_run_in_daily_loop()
    for name in list(finished):
        finished.discard(name)
        assert not job.should_run_in_daily_loop()
        finished.add(name)
    monkeypatch.setattr(
        "web.services.nightly_jobs.clips_job.update_progress", lambda *_: None
    )
    assert job.run(nightly_job_hub.threading.Event(), "test") == 0
    with closing_connection() as fresh:
        assert _ids(fresh) == set()
    assert run_nightly().clips == 0


def test_usb_backup_leaves_clips_out_of_every_copy() -> None:
    script = (Path(__file__).parents[1] / "rpi" / "backup.sh").read_text()
    copies = re.findall(r'"\$\{OUTPUT_DIR\}/"', script)
    assert len(copies) == script.count("--exclude='/clips/'") == 3
    assert photo_thinning.remove_unlinked_clips is retention_core.remove_unlinked_clips
