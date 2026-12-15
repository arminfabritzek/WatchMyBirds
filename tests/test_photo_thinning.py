"""Nightly photo thinning: fair selection, protected removal, kept statistics."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from core import photo_thinning
from core.automatic_station_report import build_report
from core.human_label_core import HumanAnswer, record_human_answer
from core.photo_thinning import (
    _Photo,
    decide_pending_days,
    execute_removals,
    select_day,
    thinning_settings,
)
from tests.retention_helpers import seed_image
from tests.test_photo_deletion_plan import PROVENANCE
from tests.test_photo_deletion_plan import case as case
from utils.db.connection import get_or_create_default_source
from utils.db.detections import fetch_hourly_counts, fetch_species_covers
from utils.db.observations import species_summaries
from utils.path_manager import PathManager

Case = tuple[sqlite3.Connection, PathManager]

DAY = "20240101"
ENABLED = datetime(2023, 12, 30, tzinfo=UTC)
NOW = datetime(2024, 1, 3, 12, tzinfo=UTC)


def settings(**overrides: Any) -> dict[str, Any]:
    return {
        "THINNING_ENABLED": True,
        "THINNING_ENABLED_AT": ENABLED.isoformat(),
        "THINNING_PER_VISIT": 2,
        "THINNING_PER_DAY": 100,
        "BEST_ORIGINALS_PER_SPECIES": 0,
        **overrides,
    }


# --- selection ------------------------------------------------------------


def photo(minute: int, score: float = 0.5, *, eligible: bool = True) -> _Photo:
    captured = datetime(2024, 1, 1, 6) + timedelta(minutes=minute)
    item = _Photo(f"{minute:05d}_{score}.jpg", captured, eligible)
    item.keys["Parus_major"] = (score,)
    return item


def by_name(*items: _Photo) -> dict[str, _Photo]:
    return {item.filename: item for item in items}


def test_day_limit_is_shared_round_by_round_over_all_visits():
    # 22 visits an hour apart, ten photos each: the day limit of 30 must give
    # every visit its best photo before any visit gets a second one.
    photos = by_name(
        *(
            photo(hour * 60 + shot, score=shot / 10)
            for hour in range(22)
            for shot in range(10)
        )
    )

    kept, visits = select_day(photos, per_visit=10, per_day=30)

    assert len(kept) == 30
    assert len(visits) == 22
    assert all(visit.images_kept >= 1 for visit in visits)
    assert max(visit.images_kept for visit in visits) == 2
    # The best photo of every visit is among the kept ones.
    assert {f"{hour * 60 + 9:05d}_0.9.jpg" for hour in range(22)} <= kept


def test_more_visits_than_places_are_spread_over_the_day():
    photos = by_name(*(photo(minute * 60) for minute in range(16)))

    kept, visits = select_day(photos, per_visit=10, per_day=4)

    kept_minutes = sorted(int(name[:5]) for name in kept)
    assert kept_minutes == [0, 240, 480, 720]
    assert sum(visit.images_kept for visit in visits) == 4


def test_visit_limit_and_protected_photos_count_first():
    favorite = photo(0, 0.1, eligible=False)
    photos = by_name(favorite, *(photo(minute, minute / 100) for minute in range(1, 6)))

    kept, visits = select_day(photos, per_visit=3, per_day=100)

    assert favorite.filename in kept
    assert len(kept) == 3
    assert [visit.images_total for visit in visits] == [6]
    assert visits[0].images_kept == 3


def test_settings_read_switch_stamp_and_limits():
    assert thinning_settings(settings()).enabled_at == ENABLED
    assert thinning_settings(settings(THINNING_ENABLED=False)).enabled_at is None
    assert thinning_settings(settings(THINNING_PER_VISIT="x")).per_visit == 10
    assert thinning_settings(settings(THINNING_PER_DAY=0)).per_day == 100


# --- database -------------------------------------------------------------


def add(
    conn: sqlite3.Connection,
    paths: PathManager,
    clock: str,
    *,
    species: str = "Parus_major",
    camera: bool = True,
    **kwargs: Any,
) -> tuple[str, int]:
    name = f"{DAY}_{clock}_x.jpg"
    seed_image(conn, name, paths.base_dir, **kwargs)
    Image.new("RGB", (200, 200), (100, 130, 90)).save(paths.get_original_path(name))
    source = get_or_create_default_source(conn) if camera else None
    conn.execute("UPDATE images SET source_id=? WHERE filename=?", (source, name))
    conn.execute(
        "UPDATE detections SET od_class_name=?, frame_width=200, frame_height=200 WHERE image_filename=?",
        (species, name),
    )
    conn.commit()
    detection = conn.execute(
        "SELECT detection_id FROM detections WHERE image_filename=?", (name,)
    ).fetchone()[0]
    return name, detection


def statistics(conn: sqlite3.Connection) -> dict[str, Any]:
    report = build_report(conn, {})
    return {
        "summary": {
            key: report["summary"][key]
            for key in ("objects", "identified_objects", "unknown_birds")
        },
        "species": [
            (
                row["species_key"],
                row["observation_count"],
                row["automatic_count"],
                row["days"],
            )
            for row in species_summaries(conn)
        ],
        "calendar": [
            (row["species_key"], [bool(cell) for cell in row["calendar"]])
            for row in report["species"]
        ],
        "hourly": [tuple(row) for row in fetch_hourly_counts(conn, "2024-01-01")],
        "models": [row["objects"] for row in report["models"]],
        "species_page": sorted(
            (row["species_key"], row["observation_count"])
            for row in fetch_species_covers(conn)
        ),
    }


def run(
    conn: sqlite3.Connection, paths: PathManager, **overrides: Any
) -> dict[str, Any]:
    current = settings(**overrides)
    decide_pending_days(conn, str(paths.base_dir), current, NOW)
    return execute_removals(conn, str(paths.base_dir), lambda: current, NOW)


def present(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT filename FROM images")}


def test_thinning_keeps_the_best_and_statistics_stay_equal(case: Case):
    conn, paths = case
    names = [add(conn, paths, f"0800{second:02d}")[0] for second in range(6)]
    in_review = [
        add(conn, paths, f"1500{second:02d}", review_status="uncertain")[0]
        for second in range(4)
    ]
    conn.execute(
        "UPDATE detections SET aesthetic_score=0.9 WHERE image_filename IN (?, ?)",
        (names[1], names[4]),
    )
    conn.commit()
    before = statistics(conn)

    result = run(conn, paths)

    assert present(conn) & set(names) == {names[1], names[4]}
    # Photos still open in Review are never thinned.
    assert set(in_review) <= present(conn)
    assert result["removed_photos"] == 4 and result["errors"] == 0
    for name in set(names) - {names[1], names[4]}:
        assert not paths.get_original_path(name).exists()
        assert not paths.get_derivative_path(name, "optimized").exists()
        assert not conn.execute(
            "SELECT 1 FROM detections WHERE image_filename=?", (name,)
        ).fetchone()
    assert statistics(conn) == before
    assert conn.execute("SELECT COUNT(*) FROM thinning_candidates").fetchone()[0] == 0
    assert (
        conn.execute("SELECT SUM(objects) FROM observation_rollups").fetchone()[0] == 4
    )


def test_photos_open_in_review_are_never_thinned(case: Case):
    conn, paths = case
    confirmed = [add(conn, paths, f"0800{second:02d}")[0] for second in range(4)]
    uncertain = [
        add(conn, paths, f"0801{second:02d}", review_status="uncertain")[0]
        for second in range(3)
    ]
    # Confirmed by the detector, but the classifier asked for a species review.
    species_review = [
        add(conn, paths, f"0802{second:02d}", decision_level="species_review")[0]
        for second in range(3)
    ]

    run(conn, paths, THINNING_PER_VISIT=1, THINNING_PER_DAY=1)

    assert set(uncertain + species_review) <= present(conn)
    assert len(present(conn) & set(confirmed)) == 1


def test_protections_imports_and_old_captures_stay(case: Case):
    conn, paths = case
    favorite = add(conn, paths, "080000", favorite=True)[0]
    answered, detection = add(conn, paths, "080001")
    imported = add(conn, paths, "080002", camera=False)[0]
    regular = [add(conn, paths, f"0800{second:02d}")[0] for second in range(3, 7)]
    record_human_answer(
        conn,
        HumanAnswer(
            answered,
            detection,
            species_identity="corrected",
            species_key="Parus_major",
        ),
        PROVENANCE,
    )
    conn.commit()

    run(conn, paths, THINNING_PER_VISIT=3)

    # Favorite and answer use two of three places; one regular photo stays.
    assert {favorite, answered, imported} <= present(conn)
    assert len(present(conn) & set(regular)) == 1


def test_activation_stamp_protects_earlier_captures(case: Case):
    conn, paths = case
    names = [add(conn, paths, f"0800{second:02d}")[0] for second in range(5)]

    run(conn, paths, THINNING_ENABLED_AT=datetime(2024, 1, 2, tzinfo=UTC).isoformat())

    assert set(names) <= present(conn)


def test_photo_protected_after_the_decision_stays(case: Case):
    conn, paths = case
    names = [add(conn, paths, f"0800{second:02d}")[0] for second in range(4)]
    current = settings(THINNING_PER_VISIT=1)
    decide_pending_days(conn, str(paths.base_dir), current, NOW)
    listed = [
        row[0] for row in conn.execute("SELECT image_filename FROM thinning_candidates")
    ]
    assert len(listed) == 3
    conn.execute(
        "UPDATE detections SET is_favorite=1 WHERE image_filename=?", (listed[0],)
    )
    conn.commit()

    result = execute_removals(conn, str(paths.base_dir), lambda: current, NOW)

    assert listed[0] in present(conn)
    assert len(present(conn) & set(names)) == 2
    assert result["kept_photos"] == 1 and result["removed_photos"] == 2


def test_a_day_is_decided_once_and_off_removes_nothing(case: Case):
    conn, paths = case
    names = [add(conn, paths, f"0800{second:02d}")[0] for second in range(5)]
    current = settings(THINNING_PER_VISIT=1)
    decide_pending_days(conn, str(paths.base_dir), current, NOW)
    assert decide_pending_days(conn, str(paths.base_dir), settings(), NOW) == []

    off = settings(THINNING_ENABLED=False)
    result = execute_removals(conn, str(paths.base_dir), lambda: off, NOW)

    assert result["disabled"] and set(names) <= present(conn)
    assert conn.execute("SELECT COUNT(*) FROM thinning_candidates").fetchone()[0] == 4


def test_today_is_never_decided(case: Case):
    conn, paths = case
    add(conn, paths, "080000")

    decisions = decide_pending_days(
        conn, str(paths.base_dir), settings(), datetime(2024, 1, 1, 12, tzinfo=UTC)
    )

    assert DAY not in {decision.day for decision in decisions}


@pytest.mark.parametrize("day_and_night", [False, True])
def test_job_waits_for_scoring_jobs_that_can_run_tonight(
    monkeypatch, tmp_path: Path, day_and_night: bool
):
    import threading

    from web.services import nightly_job_hub
    from web.services.nightly_jobs import thinning_job

    class Scoring(nightly_job_hub.JobBase):
        def __init__(self, name: str) -> None:
            self._name = name

        @property
        def name(self) -> str:
            return self._name

        @property
        def display_name(self) -> str:
            return self._name

        def run(self, stop_event: threading.Event, reason: str) -> int:
            return 0

    monkeypatch.setattr(
        nightly_job_hub.nightly_job_state,
        "get_config",
        lambda: {"OUTPUT_DIR": str(tmp_path)},
    )
    monkeypatch.setattr(nightly_job_hub, "_registry", {})
    monkeypatch.setattr(nightly_job_hub, "_last_fire_date", {})
    for name in ("sharpness", "aesthetic_tagger"):
        nightly_job_hub.register_job(Scoring(name))
    monkeypatch.setattr(
        thinning_job,
        "get_config",
        lambda: {"THINNING_ENABLED": True, "DAY_AND_NIGHT_CAPTURE": day_and_night},
    )
    job = thinning_job.ThinningJob()
    assert job.requires_night_pause is False
    # Capture around the clock never gives the scoring jobs their night pause.
    assert job.should_run_in_daily_loop() is day_and_night
    today = datetime.now(tz=UTC).date().isoformat()
    nightly_job_hub._last_fire_date["sharpness"] = today
    assert job.should_run_in_daily_loop() is day_and_night
    nightly_job_hub._last_fire_date["aesthetic_tagger"] = today
    assert job.should_run_in_daily_loop() is True
    from web.services import aesthetic_tag_scheduler

    with aesthetic_tag_scheduler._run_mutex:
        assert job.should_run_in_daily_loop() is False


def test_job_waits_for_the_taggers_own_daily_run(monkeypatch):
    from web.services import aesthetic_tag_scheduler as tagger
    from web.services.nightly_jobs import thinning_job

    monkeypatch.setattr(
        thinning_job,
        "get_config",
        lambda: {"THINNING_ENABLED": True, "DAY_AND_NIGHT_CAPTURE": True},
    )
    monkeypatch.setattr(thinning_job, "finished_for_tonight", lambda *a, **k: True)
    job = thinning_job.ThinningJob()
    now = datetime.now()
    later = (now + timedelta(minutes=5)).time()
    earlier = (now - timedelta(minutes=5)).time()
    if not (earlier < now.time() < later):
        pytest.skip("too close to midnight for this clock check")
    monkeypatch.setattr(tagger, "_last_run_date", None)
    monkeypatch.setattr(tagger, "_scheduled_time", None)
    assert job.should_run_in_daily_loop() is True  # scheduler not started
    monkeypatch.setattr(tagger, "_scheduled_time", (later.hour, later.minute))
    assert job.should_run_in_daily_loop() is False  # yesterday not scored yet
    monkeypatch.setattr(tagger, "_last_run_date", now.date())
    assert job.should_run_in_daily_loop() is True
    monkeypatch.setattr(tagger, "_last_run_date", None)
    monkeypatch.setattr(tagger, "_scheduled_time", (earlier.hour, earlier.minute))
    assert job.should_run_in_daily_loop() is True  # missed today, e.g. restart


def test_merge_keeps_the_larger_count_per_station_and_hour(tmp_path: Path):
    from utils.db.connection import _init_photo_thinning_schema
    from utils.restore import _merge_observation_rollups

    backup = tmp_path / "backup.db"
    with sqlite3.connect(backup) as other:
        _init_photo_thinning_schema(other)
        other.executemany(
            "INSERT INTO observation_rollups VALUES (?,?,?,?,?,?,?,?,?,?)",
            [
                ("a", "Parus_major", "20240101_08", "", 0, 1, 0, 7, "x1", "x9"),
                ("b", "Parus_major", "20240101_08", "", 0, 1, 0, 2, "y1", "y2"),
            ],
        )
    conn = sqlite3.connect(":memory:")
    _init_photo_thinning_schema(conn)
    conn.execute(
        "INSERT INTO observation_rollups VALUES ('a','Parus_major','20240101_08','',0,1,0,5,'x2','x9')"
    )
    conn.execute("ATTACH DATABASE ? AS backup", (str(backup),))

    _merge_observation_rollups(conn)
    _merge_observation_rollups(conn)

    assert conn.execute(
        "SELECT installation_id, objects, first_timestamp FROM observation_rollups ORDER BY installation_id"
    ).fetchall() == [("a", 7, "x1"), ("b", 2, "y1")]


def test_status_reports_pending_removals(case: Case, monkeypatch):
    conn, paths = case
    for second in range(3):
        add(conn, paths, f"0800{second:02d}")
    decide_pending_days(conn, str(paths.base_dir), settings(THINNING_PER_VISIT=1), NOW)

    status = photo_thinning.status()

    assert status["pending"] == 2
    assert status["latest"]["day"] >= DAY


# --- settings -------------------------------------------------------------


def test_existing_station_starts_off_without_a_stamp(monkeypatch, tmp_path: Path):
    from config import get_config
    from tests.labeling_helpers import _reset_test_config
    from utils.db import connection
    from utils.settings import load_settings_yaml

    output = _reset_test_config(monkeypatch, tmp_path)
    sqlite3.connect(output / "images.db").close()
    with connection.closing_connection():
        pass
    saved = load_settings_yaml(str(output))
    assert "THINNING_ENABLED" not in saved
    assert "THINNING_ENABLED_AT" not in saved
    assert get_config()["THINNING_ENABLED"] is False
    assert thinning_settings(get_config()).enabled_at is None


def test_switching_on_again_stamps_anew_and_limits_are_validated(
    monkeypatch, tmp_path: Path
):
    from config import update_runtime_settings, validate_runtime_updates
    from tests.labeling_helpers import _reset_test_config
    from utils.db import connection
    from utils.settings import load_settings_yaml

    output = _reset_test_config(monkeypatch, tmp_path)
    with connection.closing_connection():
        pass
    update_runtime_settings({"THINNING_ENABLED": True})
    first = load_settings_yaml(str(output))["THINNING_ENABLED_AT"]
    assert datetime.fromisoformat(first)
    update_runtime_settings({"THINNING_ENABLED": True, "THINNING_PER_VISIT": 5})
    assert load_settings_yaml(str(output))["THINNING_ENABLED_AT"] == first
    update_runtime_settings({"THINNING_ENABLED": False})
    update_runtime_settings({"THINNING_ENABLED": True})
    saved = load_settings_yaml(str(output))
    assert datetime.fromisoformat(
        saved["THINNING_ENABLED_AT"]
    ) > datetime.fromisoformat(first)
    assert saved["THINNING_PER_VISIT"] == 5

    valid, errors = validate_runtime_updates(
        {
            "THINNING_PER_VISIT": "0",
            "THINNING_PER_DAY": "abc",
            "THINNING_ENABLED": "off",
        }
    )
    assert set(errors) == {"THINNING_PER_VISIT", "THINNING_PER_DAY"}
    assert valid == {"THINNING_ENABLED": False}
    valid, errors = validate_runtime_updates(
        {"THINNING_PER_VISIT": "12", "THINNING_PER_DAY": "250"}
    )
    assert not errors and valid == {"THINNING_PER_VISIT": 12, "THINNING_PER_DAY": 250}


def test_daily_limit_cannot_be_below_the_visit_limit(monkeypatch, tmp_path: Path):
    from config import update_runtime_settings, validate_runtime_updates
    from tests.labeling_helpers import _reset_test_config

    _reset_test_config(monkeypatch, tmp_path)
    _valid, errors = validate_runtime_updates(
        {"THINNING_PER_VISIT": "20", "THINNING_PER_DAY": "10"}
    )
    assert set(errors) == {"THINNING_PER_DAY"}
    assert "(20)" in errors["THINNING_PER_DAY"]
    update_runtime_settings({"THINNING_PER_DAY": 30})
    _valid, errors = validate_runtime_updates({"THINNING_PER_VISIT": "40"})
    assert set(errors) == {"THINNING_PER_DAY"}
    valid, errors = validate_runtime_updates({"THINNING_PER_VISIT": "30"})
    assert not errors and valid == {"THINNING_PER_VISIT": 30}
