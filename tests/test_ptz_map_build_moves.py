"""An unfinished map setup and everybody else who moves the camera.

The setup goes back to its start view by retracing its own moves. That works only
if nobody moved the camera since, or if the setup knows that somebody did.
"""

from __future__ import annotations

import errno
import json
import threading
import time
from datetime import datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

pytest.importorskip("image_guided_ptz")

import tests.test_ptz_map_build as build_tests
from core import ptz_core, ptz_map_build, ptz_owner
from core.ptz_map_drive import DriveRefused
from tests.test_ptz_map_build import setup as setup
from tests.test_ptz_map_patrol import PatrolStation, save


@pytest.fixture
def build(tmp_path, monkeypatch, setup):
    """A station with a map and a place on patrol that makes a new map."""
    from image_guided_ptz.stages import places as package_places

    ptz_owner.reset_for_tests()
    monkeypatch.setattr(build_tests, "Station", PatrolStation)
    build = build_tests.Build(tmp_path, monkeypatch, setup)
    station = build.station

    class Today(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(station.wall(), tz)

    monkeypatch.setattr(package_places, "datetime", Today)
    monkeypatch.setattr(
        ptz_owner, "time", SimpleNamespace(monotonic=lambda: station.now)
    )
    monkeypatch.setattr(ptz_core, "_get_cached_client", lambda _id: station.link)
    monkeypatch.setattr("core.ptz_map_drive.close_ups_supported", lambda: False)
    station.offer(setup)
    station.map.use_setup(0, "garden")
    assert save(station, "Feeder", (30, -10), interval_min=5) == "saved"
    station.map.set_patrol(True)
    yield build
    station.map.stop()
    ptz_owner.reset_for_tests()


def moves(build) -> int:
    return build.station.link.log.count("start")


def stored(build) -> dict[str, Any]:
    return json.loads((build.folder / "job.json").read_text())


def run_setup(build) -> None:
    build.plan(build.first, {"exit": 0, "sleep": 60})
    build.builder.start()
    build.wait_for_calls(2)


def pause_setup(build, *, with_map: bool = False) -> None:
    run_setup(build)
    if with_map:
        home = build.folder / "setup" / "views" / "home.jpg"
        home.parent.mkdir(parents=True)
        home.write_bytes(b"x")
    build.builder.halt()
    assert build.end()["state"] == "paused"


def become_due(build) -> None:
    build.station.camera.clock.sleep(1000)


def patrol_round(build) -> None:
    become_due(build)
    build.station.map.run_once()
    assert build.station.driver.wait(60)


# ------------------------------------------------------------- the app ends
def manager_of(ptz_map: Any, following: Any) -> Any:
    """The real ``stop`` with worker threads that need a second to end."""
    from detectors.detection_manager import DetectionManager

    manager = DetectionManager.__new__(DetectionManager)
    manager.stop_event = threading.Event()
    manager.ptz_map = ptz_map
    manager.mqtt_detection_service = manager.clips = MagicMock()
    manager.auto_ptz_controller = following
    manager.video_capture = None
    for name in ("frame_thread", "detection_thread", "processing_thread"):
        thread = threading.Thread(
            target=lambda: (manager.stop_event.wait(), time.sleep(1.0)), daemon=True
        )
        thread.start()
        setattr(manager, name, thread)
    return manager


def test_patrol_does_not_start_while_the_app_ends(build):
    station = build.station
    run_setup(build)
    become_due(build)
    station.map.start()  # the watcher goes on while the threads end
    before = moves(build)
    manager_of(station.map, MagicMock()).stop()
    assert moves(build) == before
    assert (stored(build)["state"], stored(build)["moved"]) == ("running", False)


def test_pass_of_the_watcher_under_way_starts_no_drive_after_the_end(build):
    """Locating a view takes up to 15 s on a NAS, longer than the end waits."""
    station = build.station
    reached, go_on = threading.Event(), threading.Event()
    patroller = station.map._map.patroller
    light = patroller._brightness

    def slow() -> float | None:
        reached.set()
        assert go_on.wait(20)
        return light()

    patroller._brightness = slow
    become_due(build)
    watcher = threading.Thread(target=station.map.run_once)
    watcher.start()
    assert reached.wait(20)
    before = moves(build)
    station.map.stop()
    go_on.set()
    watcher.join(20)
    assert station.driver.wait(20)
    assert moves(build) == before
    assert ptz_owner.holder(0) is None
    with pytest.raises(DriveRefused):
        station.map.drive_home()


# --------------------------------------------------------- moves are reported
def test_every_drive_on_the_map_is_reported_to_a_paused_setup(build):
    station = build.station
    view = station.map._map.view
    map_id = station.map.status()["map"]["id"]
    place = station.places()["Feeder"]["id"]
    drives = {
        "spot": lambda: station.map.drive_to(map_id, *view.to_fraction(20, -10)),
        "place": lambda: station.map.visit_place(place),
        "home": station.map.drive_home,
    }
    pause_setup(build)
    for name, drive in drives.items():
        build.builder._save(moved=False)
        before = moves(build)
        drive()
        assert station.driver.wait(60)
        assert moves(build) > before, name
        assert stored(build)["moved"] is True, name
    # Retracing its own moves from here would lead anywhere.
    build.at_start = False
    calls = len(build.calls)
    assert build.go_on()["reason"] == "view_changed"
    assert len(build.calls) == calls


def test_move_is_reported_before_it_counts_as_begun(build):
    """Continue holds the setup's lock while it waits for a standstill; a move that
    waits for this lock must not be the one it waits for."""
    station = build.station
    pause_setup(build)
    seen = []
    driver = station.driver
    driver._on_move = lambda _id: seen.append(driver._drive.lease.moving)
    station.map.drive_home()
    assert driver.wait(60)
    assert seen == [False], "once per drive, before its first move"


def test_move_is_noted_for_a_setup_nobody_has_looked_at(build):
    """Another camera was in use when the app started."""
    pause_setup(build)
    build.builder._job = build.builder._folder = None
    build.station.map.drive_home()
    assert build.station.driver.wait(60)
    assert stored(build)["moved"] is True


# ------------------------------------------------------------ the patrol waits
def test_patrol_waits_for_a_setup_that_needs_its_start_view(build):
    from web.services import ptz_map_service

    pause_setup(build)
    before = moves(build)
    patrol_round(build)
    assert moves(build) == before
    patrol = ptz_map_service.status(build.station.map)["patrol"]
    assert patrol["reason"] == "setup"
    assert patrol["text"] == "Waits: the camera map setup is not finished"
    build.builder.discard()
    patrol_round(build)
    assert moves(build) > before


def test_patrol_goes_on_when_the_setup_finds_its_way_back(build):
    pause_setup(build, with_map=True)
    before = moves(build)
    patrol_round(build)
    assert moves(build) > before
    assert stored(build)["moved"] is True


@pytest.mark.parametrize("reason", ptz_map_build.START_OVER_REASONS)
def test_patrol_does_not_wait_for_a_setup_that_is_of_no_use(build, reason):
    pause_setup(build)
    build.builder._save(state="failed", reason=reason)
    assert build.builder.needs_start_view() is False


# --------------------------------------------------------- the disk is full
def test_move_after_a_restart_with_a_full_disk_is_not_forgotten(build, monkeypatch):
    run_setup(build)
    build.builder.shutdown()
    real = ptz_map_build._write_json

    def full(*_: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(ptz_map_build, "_write_json", full)
    assert build.builder.resume_after_restart() is False
    ptz_core.announce_motion(0)  # the way to the overview view
    assert build.job["reason"] == "interrupted"  # the page reads the file again
    assert stored(build)["moved"] is False
    monkeypatch.setattr(ptz_map_build, "_write_json", real)
    build.station.map.run_once()
    assert stored(build)["moved"] is True, "written as soon as there is space"
    build.at_start = False
    calls = len(build.calls)
    assert build.go_on()["reason"] == "view_changed"
    assert len(build.calls) == calls


# --------------------------------------------------------- after a crash
def test_only_copies_of_a_dead_take_over_are_removed(build):
    station = build.station
    station.map.stop()
    own = build.folder.parent
    inbox = station.paths.get_ptz_map_inbox_dir()
    stranger = station.paths.get_ptz_map_camera_dir("0123456789abcdef")
    dead = own / "setup_new_0123abcd"
    kept = [
        own / "setup_new_built",
        own / "setup_new_0123abcd_",
        own / "setup_replaced_20260501T100000Z",
        inbox / "setup_new_0123abcd",
        stranger / "setup_new_0123abcd",
    ]
    for folder in (dead, *kept):
        folder.mkdir(parents=True)
    link = own / "setup_new_89abcdef"
    link.symlink_to(inbox)
    with station.map._setup_lock:  # one is just being made
        station.map._remove_leftovers()
    assert dead.is_dir()
    station.map.start()
    assert not dead.exists()
    assert all(folder.is_dir() for folder in kept) and link.is_symlink()
    assert (own / "setup").is_dir()
