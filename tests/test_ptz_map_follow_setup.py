"""Following a bird with the map, and a map setup of the same camera.

Whatever the setup still needs the camera for comes first: no following starts then,
and none brings the camera to another view.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("image_guided_ptz")

import tests.test_ptz_map_build as build_tests
from core import ptz_map_build, ptz_map_build_check, ptz_owner
from core.ptz_map_drive import DriveRefused
from tests.ptz_follow_sim import CAMERA, FollowStation
from tests.test_ptz_map_follow import (
    at_home,
    at_rest,
    begin,
    make_station,  # noqa: F401 - a fixture
    needs_following,
    sits,
    tire,
)
from tests.test_ptz_map_follow import setup as setup  # a fixture


@pytest.fixture
def build(setup, tmp_path, make_station, monkeypatch):  # noqa: F811
    """A station that follows birds with its map and can make a new one."""
    needs_following()
    station: FollowStation = make_station(watch=True)
    monkeypatch.setattr(build_tests, "Station", lambda _base, _seed: station)
    build = build_tests.Build(tmp_path, monkeypatch, setup)
    yield build
    build.builder.shutdown()


def follows(station: FollowStation) -> tuple[Any, int]:
    """The last job on the map and what the usual way sent. The setup zooms out by
    itself, so the moves of the camera alone would not tell."""
    assert station.driver.wait(60)
    drive = station.driver._drive
    return drive and drive.id, len(station.worker.commands)


def start_setup(build: Any) -> None:
    build.plan(build.first, {"exit": 0, "sleep": 60})
    build.builder.start()


def test_a_setup_ends_following_and_keeps_the_camera_until_it_is_given_up(
    build, monkeypatch
):
    # The simulated camera coasts between the two pictures this compares.
    monkeypatch.setattr(ptz_map_build_check, "_check_same_view", lambda *_: None)
    station = build.station
    begin(station)
    at_rest(station, 1, lambda: start_setup(build))
    assert station.pass_time(60, until=lambda: build.builder.running)
    assert station.driver.wait(60)
    build.wait_for_calls(2)
    assert ptz_owner.holder(CAMERA).owner == ptz_owner.Owner.SETUP
    job = build.builder._job
    assert build.builder.keeps_view()
    assert build.builder._job is job, "a running setup is asked, not read again"
    before = follows(station)
    station.pass_time(60)
    assert follows(station) == before, "the bird is still there"
    assert build.builder.running

    build.builder.halt()
    assert build.end()["state"] == "paused"
    station.pass_time(60)
    station.bird = None
    station.pass_time(120)
    assert follows(station) == before, "no following, and no way back to the preset"
    assert build.job["reason"] == "stopped"

    build.builder.discard()
    begin(station)


@pytest.fixture
def paused(build, monkeypatch):
    """Ends the setup of a camera that was away from home when it began."""
    monkeypatch.setattr(ptz_map_build_check, "_check_same_view", lambda *_: None)

    def pause() -> None:
        start_setup(build)
        assert build.station.driver.wait(60)
        build.wait_for_calls(1)
        build.builder.halt()
        assert build.end()["state"] == "paused"

    return pause


def follow_until_away(station: FollowStation) -> None:
    begin(station)
    assert station.pass_time(60, until=lambda: not at_home(station))
    station.pass_time(20)


@pytest.mark.parametrize("wait", [5, 300])
@pytest.mark.parametrize("end", ["discard", "switch"])
def test_the_way_home_is_taken_once_the_setup_is_given_up(build, paused, wait, end):
    station = build.station
    follow_until_away(station)
    paused()
    station.bird = None
    station.pass_time(wait)
    assert not at_home(station) and not station.worker.commands
    if wait == 300:
        state = station.follower.snapshot_for_image_persistence()
        assert state["ptz_state"] == "idle", "the patrol is not held back"
        assert state["ptz_origin"] == "none", "it is not at the overview"
        assert station.follower.status()["last_bbox"] is None
    if end == "discard":
        build.builder.discard()
    else:
        ptz = {**station.active_camera()["ptz"], "follow_with_map": False}
        station.storage.update_ptz_config(CAMERA, ptz)
    station.pass_time(60)
    assert at_home(station)
    sent = [command.action for _, command in station.worker.commands]
    # With the switch on the map leads home, else the preset.
    assert sent.count("goto") == (0 if end == "discard" else 1)
    moves = len(station.link.log)
    station.pass_time(60)
    assert len(station.worker.commands) == len(sent), "it goes home once"
    assert len(station.link.log) == moves


@pytest.mark.parametrize("by", ["overview", "arrows", "off"])
def test_an_owed_way_home_ends_with_the_next_request(build, paused, by):
    station = build.station
    follow_until_away(station)
    paused()
    station.bird = None
    station.pass_time(120)
    follower = station.follower
    assert follower._home_owed
    if by == "overview":
        follower.return_to_overview(by_user=True)
    elif by == "off":
        follower._set_idle("off")
    else:
        follower.notify_manual_drive()
        assert follower.status()["state"] == "lost_grace", "the user's view counts"
        station.pass_time(120)
        assert follower._home_owed, "still unfinished, so it is owed again"
        return
    assert not follower._home_owed
    station.pass_time(20)
    before = len(station.worker.commands)
    build.builder.discard()
    station.pass_time(60)
    assert len(station.worker.commands) == before


@pytest.mark.parametrize("switch", [True, False])
def test_the_first_setup_of_a_station_keeps_the_usual_way_off(build, paused, switch):
    """No map is loaded yet; what an unfinished setup needs is the same."""
    station = build.station
    ptz = {**station.active_camera()["ptz"], "follow_with_map": switch}
    station.storage.update_ptz_config(CAMERA, ptz)
    paused()
    station.map._drop_map()
    station.map.refresh_map = lambda: None
    follower = station.follower

    def look(bird: bool) -> None:
        for _ in range(40):
            station.camera.clock.sleep(1.0)
            station.worker.tick()
            if bird:
                box = {"x1": 600, "y1": 300, "x2": 660, "y2": 350}
                follower.handle_detections(
                    frame_shape=(448, 800, 3),
                    detections=[{"class_name": "bird", "confidence": 0.9, **box}],
                )
            else:
                follower.handle_no_detection()

    look(bird=True)
    assert bool(station.worker.commands) != switch
    look(bird=False)
    assert bool(station.worker.commands) != switch
    build.builder.discard()
    look(bird=True)
    assert station.worker.commands, "followed again"
    look(bird=False)
    assert station.worker.commands[-1][1].action == "goto"


@contextmanager
def held_open(call: Callable[[], Any], place: Any, name: str) -> Iterator[None]:
    """``call`` runs in its own thread and hangs in ``place.name``, as on a slow disk."""
    held, release = threading.Event(), threading.Event()
    inner = getattr(place, name)

    def hangs(*args: Any, **kwargs: Any) -> Any:
        if threading.current_thread() is thread:
            held.set()
            release.wait(30)
        return inner(*args, **kwargs)

    thread = threading.Thread(target=call)
    setattr(place, name, hangs)
    thread.start()
    try:
        assert held.wait(5)
        yield
        assert thread.is_alive(), "somebody waited for it until it gave up"
    finally:
        release.set()
        thread.join(30)
        setattr(place, name, inner)


def asked_at_once(builder: Any) -> bool:
    asked = time.monotonic()
    answer = builder.keeps_view()
    assert time.monotonic() - asked < 1
    return answer


def test_a_request_under_way_counts_as_a_setup_and_is_not_waited_for(build):
    """It can take seconds, and the pictures must go on."""
    builder = build.builder
    build.plan(build.first, {"exit": 0, "sleep": 60})
    assert builder.keeps_view() is False
    with held_open(builder.start, builder, "_camera_folder"):
        assert asked_at_once(builder) is True
    assert builder.running and asked_at_once(builder) is True
    build.wait_for_calls(2)
    with held_open(builder.halt, builder, "_note"):
        assert asked_at_once(builder) is True
    build.end()
    assert asked_at_once(builder) is True, "stopped, not given up"
    with held_open(builder.discard, builder, "_clear"):
        assert asked_at_once(builder) is True
    assert builder.keeps_view() is False


@pytest.mark.parametrize("place", ["_camera_provider", "_paths_provider"])
@pytest.mark.parametrize("read", ["status", "needs_start_view"])
def test_a_read_of_the_status_is_no_setup(build, read, place):
    builder = build.builder
    with held_open(getattr(builder, read), builder, place):
        assert asked_at_once(builder) is False
        assert builder._lock.acquire(blocking=False), "files are read without it"
        builder._lock.release()


def test_a_bird_is_followed_while_the_status_is_read(build):
    station, builder = build.station, build.builder
    with held_open(builder.status, builder, "_paths_provider"):
        begin(station)


def test_who_holds_the_lock_for_a_moment_is_no_setup(build):
    """The watcher and a reported move take it as well."""
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with build.builder._lock:
            held.set()
            release.wait(30)

    thread = threading.Thread(target=hold)
    thread.start()
    assert held.wait(5)
    try:
        assert asked_at_once(build.builder) is False
    finally:
        release.set()
        thread.join()


def test_a_status_read_during_a_request_tells_what_came_of_it(build):
    """Its files were read before the setup was given up."""
    builder = build.builder
    build.folder.mkdir(parents=True, exist_ok=True)
    job = {"camera_id": CAMERA, "state": "paused", "reason": "user"}
    ptz_map_build._write_json(build.folder / "job.json", job)
    stored = builder._stored_job

    def read_then_discarded(**kwargs: Any) -> Any:
        found = stored(**kwargs)
        builder._stored_job = stored
        builder.discard()
        return found

    assert builder.status()["job"]["state"] == "paused"
    builder._stored_job = read_then_discarded
    assert builder.status()["job"] is None and builder._job is None


@pytest.mark.parametrize("switch", [True, False])
def test_with_the_switch_off_the_usual_way_does_as_ever(build, switch):
    station = build.station
    ptz = {**station.active_camera()["ptz"], "follow_with_map": switch}
    station.storage.update_ptz_config(CAMERA, ptz)
    start_setup(build)
    build.wait_for_calls(2)
    build.builder.halt()
    build.end()
    sits(station)
    station.pass_time(30)
    drive, usual = follows(station)
    assert drive is None and bool(usual) != switch


def test_a_setup_between_the_decision_and_the_start_counts(build):
    station = build.station
    follow = station.driver.follow_bird
    late: list[float] = []

    def followed_late(*args: Any) -> str:
        late.append(station.now)
        station.map.follow.setup_waits = lambda: True
        return follow(*args)

    station.driver.follow_bird = followed_late
    sits(station)
    station.pass_time(20, until=lambda: bool(late))
    station.pass_time(10)
    follows(station)
    assert late and "start" not in station.link.log
    assert not station.worker.commands


def test_a_setup_that_goes_on_after_a_restart_comes_first(build):
    station = build.station
    start_setup(build)
    build.wait_for_calls(2)
    station.map.stop()
    build.plan({"exit": 0, "sleep": 60})
    assert build.builder.resume_after_restart()
    station.map.start()
    sits(station)
    station.pass_time(30)
    assert build.builder.running and follows(station) == (None, 0)


def test_after_the_end_of_the_app_nothing_is_followed(build):
    station = build.station
    driver = station.driver
    station.map.stop()
    driver.reopen()  # only the end of the app is left to refuse it
    sits(station)
    station.pass_time(10)
    follows(station)
    assert "start" not in station.link.log and not station.worker.commands


@pytest.mark.parametrize(
    ("job", "has_map", "keeps"),
    [
        ({"state": "paused", "reason": "user"}, False, True),
        ({"state": "paused", "reason": "user"}, True, True),
        ({"state": "running"}, True, True),  # its end could not be written
        ({"state": "failed", "reason": "internal"}, False, True),
        ({"state": "failed", "reason": "internal"}, True, False),
        ({"state": "failed", "reason": "internal", "stranded": True}, True, True),
        ({"state": "done"}, True, False),
        ({"state": "refused", "reason": "dark"}, False, False),
        *(
            ({"state": "failed", "reason": reason, "stranded": True}, False, False)
            for reason in ptz_map_build.START_OVER_REASONS
        ),
    ],
)
def test_which_unfinished_setup_wants_the_camera_left_alone(build, job, has_map, keeps):
    build.folder.mkdir(parents=True, exist_ok=True)
    if has_map:
        home = build.folder / "setup" / "views" / "home.jpg"
        home.parent.mkdir(parents=True)
        home.write_bytes(b"x")
    ptz_map_build._write_json(
        build.folder / "job.json", {"camera_id": CAMERA, "kind": "map", **job}
    )
    assert build.builder.keeps_view() is keeps
    build.builder.discard()
    assert build.builder.keeps_view() is False


# ------------------------------------------------------------ another map
def test_a_new_map_knows_no_ignored_spots(make_station, monkeypatch):  # noqa: F811
    needs_following()
    station = make_station(watch=True)
    tire(station, monkeypatch)
    station.pass_time(20)
    old = station.driver
    assert not old.active and station.map.follow._spots
    station.map.use_setup(CAMERA, "garden")
    assert station.driver is not old
    assert station.pass_time(20, until=lambda: station.driver.following_bird)
    assert not station.map.follow._spots


def test_nothing_is_followed_while_a_new_map_is_loaded(make_station, monkeypatch):  # noqa: F811
    needs_following()
    station = make_station()
    begin(station)
    old = station.driver
    load = station.map._load
    seen: list[Any] = []

    def slow(*args: Any) -> Any:
        assert not old.active and ptz_owner.holder(CAMERA) is None
        for _ in range(4):
            station.camera.clock.sleep(1.0)
            station.follower.handle_no_detection()
            station._detect(station.now)
        seen.append(station.map.follow.running)
        with pytest.raises(DriveRefused):
            old.go_home()
        return load(*args)

    monkeypatch.setattr(station.map, "_load", slow)
    monkeypatch.setattr(station.map, "_check_view", lambda _folder: None)
    station.map.use_setup(CAMERA, "garden")
    assert seen == [False]
    assert station.map.follow._starting is False


# ------------------------------------------------------------- statistics
@pytest.mark.parametrize("state", ["tracking", "returning", "overview"])
@pytest.mark.parametrize("running", [True, False])
def test_the_whole_time_with_the_map_counts_as_following(state, running):
    from detectors.detection_manager import DetectionManager

    origin = "preset" if state == "tracking" else "overview"
    manager = SimpleNamespace(
        ptz_map=SimpleNamespace(follow=SimpleNamespace(running=running)),
        auto_ptz_controller=SimpleNamespace(
            snapshot_for_image_persistence=lambda: {"ptz_origin": origin}
        ),
    )
    counted = DetectionManager._is_following_bird(manager)
    assert counted == (running or state == "tracking")


def test_following_time_is_not_stored_as_watched(make_station):  # noqa: F811
    """The watcher goes on during a drive, as in the app."""
    needs_following()
    station = make_station(watch=False)
    current = station.map._map
    spans: list[list[float]] = []
    tick = station.link._on_tick
    at = [0.0]

    def ticking() -> None:
        tick()
        running = station.map.follow.running
        if running and (not spans or len(spans[-1]) == 2):
            spans.append([station.now])
        elif not running and spans and len(spans[-1]) == 1:
            spans[-1].append(station.now)
        if station.now >= at[0]:
            at[0] = station.now + 1.0
            current.tracker.tick(
                station.sample(), detector_active=True, following=station.is_following()
            )

    station.link._on_tick = ticking
    station.pass_time(20)
    sits(station, 40)
    station.pass_time(120)
    station.driver.wait(60)
    station.pass_time(20)
    station.map._save_open_view()
    (start, end), *_ = spans
    with station.connect() as conn:
        rows = conn.execute("SELECT * FROM ptz_view_intervals").fetchall()
    assert end - start > 40 and rows

    def seconds(text: str) -> float:
        from datetime import datetime

        return datetime.fromisoformat(text).timestamp() - 1.7e9

    watched = [
        max(
            0.0,
            min(end, seconds(row["ended_at"])) - max(start, seconds(row["started_at"])),
        )
        for row in rows
        if not row["following"] and row["state"] != "unknown"
    ]
    assert any(row["following"] for row in rows)
    assert sum(watched) < 3, "a tick at the start and at the end"


def test_after_a_setup_that_was_refused_the_camera_goes_home(build):
    station = build.station
    build.login["password"] = ""
    begin(station)
    at_rest(station, 2, lambda: start_setup(build))
    assert station.driver.wait(60)
    assert build.end()["reason"] == "no_login"
    station.bird = None
    station.pass_time(120)
    assert at_home(station)
