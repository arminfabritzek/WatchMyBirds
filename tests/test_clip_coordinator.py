"""From a bird in the live picture to a checked, stored clip, or to nothing."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from camera.clip_recorder import ClipRecorder, StreamPart
from config import get_config, go2rtc_relay_url
from detectors import clip_coordinator
from detectors.clip_coordinator import ClipCoordinator
from detectors.interfaces.detection import DetectionResult
from tests.clip_video import FPS, copied_parts, make_video, numbers_in, read_number
from tests.retention_helpers import seed_image
from tests.test_photo_deletion_plan import case as case
from tests.test_visit_clips import _clip as publish_test_clip
from utils.path_manager import PathManager

Case = tuple[sqlite3.Connection, PathManager]
# Between two key frames, so the clip begins before the wanted start.
BIRD = 25.7
PHOTO = "20240101_080000_000001.jpg"
SECONDS = 60


@pytest.fixture(scope="module")
def stream(tmp_path_factory: pytest.TempPathFactory) -> list[StreamPart]:
    source = make_video(
        tmp_path_factory.mktemp("clip") / "camera.mp4",
        seconds=SECONDS,
        keyframe_every=2,
    )
    return copied_parts(ClipRecorder(str(source))._command())


class FakeDetection:
    """A detector whose persons are given by the number in the picture."""

    def __init__(self) -> None:
        self.persons: Callable[[int], bool] = lambda number: False
        self.score: Callable[[int], float | None] = lambda number: 0.01
        self.model: Callable[[int], str] = lambda number: "model-a"
        self.knows: bool | None = True
        self.seen: list[int] = []
        self.inference_ms = 1

    def knows_persons(self) -> bool | None:
        return self.knows

    def detect(self, frame: np.ndarray, save_threshold: float) -> DetectionResult:
        number = read_number(frame)
        self.seen.append(number)
        person = self.persons(number)
        return DetectionResult(
            detected=False,
            original_frame=frame,
            detections=[],
            model_id=self.model(number),
            inference_time_ms=self.inference_ms,
            person_score=0.9 if person else self.score(number),
            person_detected=person,
        )


class Station:
    """Coordinator with a filled ring; time is the camera's own clock."""

    def __init__(self, stream: list[StreamPart], paths: PathManager) -> None:
        self.detection = FakeDetection()
        self.config = get_config()
        self.config["VISIT_CLIPS_ENABLED"] = True
        self.config["VIDEO_SOURCE"] = go2rtc_relay_url(self.config)
        self.paused = False
        self.clips = ClipCoordinator(
            self.config,
            self.detection,
            paths,
            source_id=lambda: None,
            is_paused=lambda: self.paused,
        )
        self.clips._free_bytes = lambda: 10**12
        self.clips._prepare_staging()
        # Present, but the test calls the steps itself.
        self.clips._worker = threading.Thread()
        self.recorder = ClipRecorder(self.config["VIDEO_SOURCE"])
        self.recorder.start = lambda: None
        self.recorder.check_alive = lambda: None
        self.recorder.problem = ""
        self.clips._recorder = self.recorder
        self._stream = iter(stream)
        self._next = next(self._stream)

    def play(self, until: float) -> None:
        """Let the stream arrive up to ``until`` and do the worker's part."""
        while self._next is not None and self._next.end <= until:
            self.recorder.ring.add(self._next, self._next.end)
            self._next = next(self._stream, None)
        self.clips._step(until)

    def frame(self, moment: float, *, bird: bool = False, person: bool = False) -> None:
        self.clips.observe(
            DetectionResult(
                detected=bird,
                original_frame=None,
                detections=[],
                inference_time_ms=self.detection.inference_ms,
                person_score=0.9 if person else 0.0,
                person_detected=person,
            ),
            bird=bird,
            received_monotonic=moment,
            received_at=1_704_096_000.0 + moment,
        )

    def check(self, now: float) -> None:
        """Lend idle time until the running check has a result."""
        self.clips._step(now)
        end = time.monotonic() + 10
        while self.clips._check is not None and time.monotonic() < end:
            self.clips.use_idle_time(0.5)
            self.clips._step(now)
        assert time.monotonic() < end, "check did not finish"

    def discards(self) -> dict[str, int]:
        return self.clips.status()["discarded_today"]


@pytest.fixture
def station(
    case: Case,
    stream: list[StreamPart],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Station]:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "system-temp"))
    (tmp_path / "system-temp").mkdir()
    conn, paths = case
    seed_image(conn, PHOTO, paths.base_dir)
    conn.commit()
    # The camera's clock starts at zero, far away from the real one.
    monkeypatch.setattr(clip_coordinator, "QUIET_SECONDS", 0.0)
    made = Station(stream, paths)
    yield made
    made.clips._drop_all("stopped")


def _files(paths: PathManager) -> list[Path]:
    return [path for path in paths.clips_dir.rglob("*") if path.is_file()]


def _waiting_files(station: Station) -> list[Path]:
    assert station.clips._staging is not None
    return list(station.clips._staging.iterdir())


def _visit(station: Station, *, photo: bool = True) -> None:
    station.play(BIRD)
    station.frame(BIRD, bird=True)
    if photo:
        station.clips.photo_saved(PHOTO, BIRD)
    station.play(BIRD + 13)


def test_visit_becomes_a_checked_clip_with_lead_time(
    station: Station, case: Case
) -> None:
    conn, paths = case
    _visit(station)
    assert not _files(paths), "nothing may be stored before the check"
    station.check(BIRD + 13)

    (row,) = conn.execute("SELECT * FROM visit_clips").fetchall()
    path = paths.get_clip_path(row["filename"])
    numbers = numbers_in(path)
    assert numbers[0] / FPS <= BIRD - 5
    assert numbers[-1] / FPS >= BIRD + 10 - 0.2
    assert row["checked_frames"] == len(station.detection.seen)
    assert row["checked_frames"] >= int(row["duration_s"] * 2) - 1
    # The key frame lead before the wanted start was checked as well.
    assert min(station.detection.seen) <= numbers[0] + 5
    assert row["first_bird_at"] - row["started_at"] == pytest.approx(
        BIRD - numbers[0] / FPS, abs=0.15
    )
    assert row["size_bytes"] == path.stat().st_size
    links = conn.execute("SELECT image_filename FROM visit_clip_images").fetchall()
    assert [link[0] for link in links] == [PHOTO]
    assert _waiting_files(station) == []
    assert station.discards() == {}


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"persons": lambda number: number // 5 == 60}, "person"),
        ({"persons": lambda number: number < 205}, "person"),
        ({"score": lambda number: None}, "unchecked"),
        ({"score": lambda number: None if number > 300 else 0.0}, "unchecked"),
        ({"model": lambda number: "b" if number > 250 else "a"}, "unchecked"),
        ({"model": lambda number: ""}, "unchecked"),
    ],
    ids=["one-frame", "lead-only", "no-score", "late-error", "switched", "no-model"],
)
def test_anything_but_a_clean_check_deletes_the_clip(
    station: Station, case: Case, change: dict, reason: str
) -> None:
    conn, paths = case
    for name, value in change.items():
        setattr(station.detection, name, value)
    _visit(station)
    station.check(BIRD + 13)
    assert _files(paths) == [] and _waiting_files(station) == []
    assert conn.execute("SELECT COUNT(*) FROM visit_clips").fetchone()[0] == 0
    assert station.discards() == {reason: 1}


def test_failing_detector_deletes_the_clip(station: Station, case: Case) -> None:
    def broken(**_: object) -> None:
        raise RuntimeError("inference")

    station.detection.detect = broken
    _visit(station)
    station.check(BIRD + 13)
    assert _files(case[1]) == []
    assert station.discards() == {"unchecked": 1}


def test_missing_pictures_count_as_unchecked(
    station: Station, case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Short(clip_coordinator.ClipFrames):
        def read(self) -> np.ndarray | None:
            self.count = getattr(self, "count", 0) + 1
            return super().read() if self.count <= 5 else None

    monkeypatch.setattr(clip_coordinator, "ClipFrames", Short)
    _visit(station)
    station.check(BIRD + 13)
    assert _files(case[1]) == []
    assert station.discards() == {"unchecked": 1}


@pytest.mark.parametrize("moment", [BIRD + 1, BIRD + 9.5])
def test_live_person_during_the_clip_discards_it_at_once(
    station: Station, case: Case, moment: float
) -> None:
    station.play(BIRD)
    station.frame(BIRD, bird=True)
    station.clips.photo_saved(PHOTO, BIRD)
    station.frame(moment, bird=True, person=True)
    station.play(BIRD + 13)
    assert station.detection.seen == [] and _waiting_files(station) == []
    assert _files(case[1]) == []
    assert station.discards() == {"person": 1}


def test_person_seen_in_the_key_frame_lead_discards_the_clip(
    station: Station, case: Case
) -> None:
    """The video starts at a key frame, up to one interval before the lead."""
    bird = 26.0
    station.play(20.5)
    station.frame(20.5, person=True)
    station.play(bird)
    station.frame(bird, bird=True)
    station.clips.photo_saved(PHOTO, bird)
    # A later person outside the clip must not hide the earlier one.
    station.frame(bird + 11, person=True)
    station.play(bird + 13)
    station.check(bird + 13)
    assert _files(case[1]) == [] and _waiting_files(station) == []
    assert station.discards() == {"person": 1}


def test_discarded_clip_releases_the_memory_it_held(station: Station) -> None:
    station.play(BIRD)
    station.frame(BIRD, bird=True)
    station.frame(BIRD + 1, person=True)
    station.play(SECONDS)
    assert not station.recorder.ring.covers(BIRD - 5)


def test_no_clip_starts_right_after_a_person(station: Station) -> None:
    station.play(BIRD)
    station.frame(BIRD - 3, person=True)
    station.frame(BIRD, bird=True)
    assert station.clips.status()["waiting"] == 0
    station.play(BIRD + 4)
    station.frame(BIRD + 4, bird=True)
    assert station.clips.status()["waiting"] == 1


def test_clip_without_a_saved_photo_is_dropped(station: Station, case: Case) -> None:
    _visit(station, photo=False)
    station.check(BIRD + 13)
    assert _files(case[1]) == [] and len(_waiting_files(station)) == 1
    station.clips._step(BIRD + 31)
    station.clips._step(BIRD + 62)
    assert _waiting_files(station) == []
    assert station.discards() == {"no_photo": 1}


def test_photo_deleted_before_publishing_leaves_no_file(
    station: Station, case: Case
) -> None:
    conn, paths = case
    _visit(station)
    conn.execute("DELETE FROM detections")
    conn.execute("DELETE FROM images")
    conn.commit()
    station.check(BIRD + 13)
    assert _files(paths) == []


def test_later_photo_of_the_visit_is_linked(station: Station, case: Case) -> None:
    conn, paths = case
    later, other = "20240101_080040_000001.jpg", "20240101_081000_000001.jpg"
    for name in (later, other):
        seed_image(conn, name, paths.base_dir)
    conn.commit()
    _visit(station)
    station.check(BIRD + 13)
    station.frame(BIRD + 20, bird=True)
    station.clips.photo_saved(later, BIRD + 20)
    station.clips._step(BIRD + 21)
    # The visit ends 30 s after its last bird; this photo belongs to another.
    station.clips._step(BIRD + 51)
    station.clips.photo_saved(other, BIRD + 52)
    station.clips._step(BIRD + 52)
    links = {
        row[0] for row in conn.execute("SELECT image_filename FROM visit_clip_images")
    }
    assert links == {PHOTO, later}


def _starts(station: Station, birds: list[float]) -> list[float]:
    station.recorder.ring.covers = lambda moment: True
    for moment in birds:
        station.frame(moment, bird=True)
    return [clip.first_bird for clip in station.clips._clips]


def test_visits_and_long_visits(station: Station) -> None:
    pauses = [100.0, 110.0, 139.9, 170.0, 200.0]
    assert _starts(station, pauses) == [100.0, 170.0, 200.0]


def test_long_visit_gets_another_clip_after_five_minutes(station: Station) -> None:
    birds = [100.0 + 2 * i for i in range(301)]
    assert _starts(station, birds) == [100.0, 400.0, 700.0]


def test_idle_time_is_not_exceeded(station: Station) -> None:
    station.detection.inference_ms = 400
    _visit(station)
    station.clips._step(BIRD + 13)
    station.clips._last_bird = time.monotonic()
    assert station.clips.use_idle_time(0.3) < 0.1
    assert station.detection.seen == []


def test_station_without_idle_time_checks_every_second_cycle_when_quiet(
    station: Station,
) -> None:
    station.detection.inference_ms = 3000
    _visit(station)
    station.clips._step(BIRD + 13)
    assert station.clips._check is not None
    while station.clips._check.pictures.qsize() < 3:
        time.sleep(0.01)
    for _ in range(4):
        station.clips.use_idle_time(0.01)
    assert len(station.detection.seen) == 2


def test_too_many_waiting_clips_are_skipped(
    station: Station, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(clip_coordinator, "MAX_WAITING_BYTES", 10)
    _visit(station)
    assert _waiting_files(station) == []
    assert station.discards() == {"busy": 1}


def test_pause_drops_waiting_clips(station: Station, case: Case) -> None:
    _visit(station)
    station.paused = True
    station.clips._step(BIRD + 14)
    assert _waiting_files(station) == [] and _files(case[1]) == []
    status = station.clips.status()
    assert not status["recording"] and "paused" in status["problem"]


@pytest.mark.parametrize(
    ("prepare", "text"),
    [
        (lambda s: setattr(s.detection, "knows", False), "persons"),
        (lambda s: s.config.update(VIDEO_SOURCE="rtsp://camera:8554/live"), "go2rtc"),
        (lambda s: s.config.update(VIDEO_SOURCE=0), "go2rtc"),
        (lambda s: setattr(s.clips, "_free_bytes", lambda: 10**9), "free space"),
    ],
    ids=["model", "direct-camera", "webcam", "space"],
)
def test_obstacle_stops_recording_and_is_named(
    station: Station, prepare: Callable[[Station], None], text: str
) -> None:
    station.play(BIRD)
    prepare(station)
    later = BIRD + clip_coordinator.SPACE_CHECK_SECONDS
    station.clips._step(later)
    station.frame(later, bird=True)
    status = station.clips.status()
    assert status["enabled"] and not status["recording"]
    assert text in status["problem"]
    assert status["waiting"] == 0
    assert station.clips._recorder is None


def test_short_space_takes_visit_pictures_of_the_map_before_clips(
    station: Station, case: Case
) -> None:
    conn, paths = case
    publish_test_clip(conn, paths, [PHOTO], datetime(2024, 1, 1, 8))
    clips = _files(paths)
    pictures = [
        paths.get_ptz_map_root() / "key/setup/visits" / day / "a.jpg"
        for day in ("2024-01-01", "2024-01-02")
    ]
    for age, path in enumerate(pictures):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"x")
        os.utime(path, (1_000_000 + age,) * 2)
    station.clips._free_bytes = lambda: 10**12 if not pictures[0].exists() else 0

    assert station.clips._make_space()
    assert [path.exists() for path in pictures] == [False, True]
    assert clips and _files(paths) == clips


def test_camera_change_restarts_the_recorder(
    station: Station, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[str] = []

    class Recorder(ClipRecorder):
        def start(self) -> None:
            started.append(self.source)

    monkeypatch.setattr(clip_coordinator, "ClipRecorder", Recorder)
    station.config["GO2RTC_STREAM_NAME"] = "garden"
    station.config["VIDEO_SOURCE"] = go2rtc_relay_url(station.config)
    station.clips._step(BIRD)
    assert started == [station.config["VIDEO_SOURCE"]]


def test_switched_off_does_nothing(case: Case) -> None:
    config = get_config()
    assert config["VISIT_CLIPS_ENABLED"] is False
    detection = FakeDetection()
    clips = ClipCoordinator(
        config, detection, case[1], source_id=lambda: None, is_paused=lambda: False
    )
    threads = threading.active_count()
    for moment in range(5):
        clips.sync()
        clips.observe(
            DetectionResult(True, None, []),
            bird=True,
            received_monotonic=float(moment),
            received_at=float(moment),
        )
        clips.photo_saved(PHOTO, float(moment))
        assert clips.use_idle_time(1.0) == 0.0
    clips.stop()
    assert threading.active_count() == threads
    assert detection.seen == [] and clips._recorder is None and clips._staging is None
    assert not case[1].clips_dir.exists()
    status = clips.status()
    assert not status["enabled"] and not status["recording"] and not status["problem"]


def test_real_time_run_with_the_switch(
    case: Case,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Threads, ffmpeg and clocks together, with a shorter clip."""
    monkeypatch.setattr(clip_coordinator, "LEAD_SECONDS", 1.5)
    monkeypatch.setattr(clip_coordinator, "FOLLOW_SECONDS", 2.0)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    source = make_video(tmp_path / "camera.mp4", seconds=30, keyframe_every=1)

    class Recorder(ClipRecorder):
        def __init__(self, url: str) -> None:
            super().__init__(str(source), input_options=("-re",))
            self.input, self.source = self.source, url

        def _command(self) -> list[str]:
            command = super()._command()
            return [self.input if part == self.source else part for part in command]

    monkeypatch.setattr(clip_coordinator, "ClipRecorder", Recorder)
    conn, paths = case
    seed_image(conn, PHOTO, paths.base_dir)
    conn.commit()
    config = get_config()
    config.update(VISIT_CLIPS_ENABLED=True, VIDEO_SOURCE=go2rtc_relay_url(config))
    clips = ClipCoordinator(
        config, FakeDetection(), paths, source_id=lambda: None, is_paused=lambda: False
    )
    clips._free_bytes = lambda: 10**12
    end = time.monotonic() + 25
    bird_at = 0.0
    try:
        while time.monotonic() < end:
            clips.sync()
            now = time.monotonic()
            if not bird_at and clips._recorder and clips._recorder.ring.covers(now - 2):
                bird_at = now
                clips.observe(
                    DetectionResult(True, None, [], inference_time_ms=1),
                    bird=True,
                    received_monotonic=now,
                    received_at=time.time(),
                )
                clips.photo_saved(PHOTO, now)
            clips.use_idle_time(0.05)
            time.sleep(0.02)
            if conn.execute("SELECT 1 FROM visit_clips").fetchone():
                break
        (row,) = conn.execute("SELECT * FROM visit_clips").fetchall()
        assert paths.get_clip_path(row["filename"]).is_file()
        assert row["first_bird_at"] - row["started_at"] >= 1.5
        config["VISIT_CLIPS_ENABLED"] = False
        clips.sync()
        assert clips._worker is not None
        clips._worker.join(timeout=5)
        clips.sync()
        assert clips._worker is None and clips._recorder is None
        assert not list(tmp_path.glob("wmb_clips_*"))
    finally:
        clips.stop()
