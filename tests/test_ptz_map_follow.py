"""Following a bird with the camera map: a simulated camera, bird and detector.

Every change of owner is here: patrol, arrows, map click, Stop, guided test, switch,
end of the app. The usual following must not notice that the other one exists.
"""

from __future__ import annotations

import json
import math
import os
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("image_guided_ptz")

from core import ptz_core, ptz_owner
from core.ptz_core import normalize_ptz_config
from core.ptz_map_drive import Bird as FollowedBird
from core.ptz_map_drive import MapDriver
from core.ptz_map_follow import (
    GONE_SEC,
    LOOK_GAP_SEC,
    MAX_FOLLOW_SEC,
    MIN_LOST_TIMEOUT_SEC,
    QUIET_SEC,
    SAME_SPOT_DEG,
    FollowTuning,
    MapFollow,
    Sighting,
)
from core.ptz_map_geometry import angle_between
from core.ptz_map_position import Position
from core.ptz_tracking_core import AutoPtzController
from detectors.interfaces.detection import DetectionResult
from tests.ptz_follow_sim import CAMERA, HEIGHT, WIDTH, Bird, Detector, FollowStation
from tests.ptz_map_sim import build_setup
from tests.test_detection_frame_samples import _set_frame
from tests.test_detection_frame_samples import manager as manager  # a fixture
from tests.test_ptz_map_drive import stops_follow_starts
from utils.camera_storage import DEFAULT_PTZ_CONFIG
from web.services import ptz_map_service

HOME = (0.0, -8.0)
SPOT = (12.0, -12.0)
SURE = Detector(misses=0.0)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("follow")
    os.environ.setdefault("IMAGE_GUIDED_PTZ_HOME", str(root / "home"))
    return build_setup(root / "setup", 5, zoom_timing=True)


@pytest.fixture
def make_station(setup, tmp_path, monkeypatch):
    ptz_owner.reset_for_tests()
    stations: list[FollowStation] = []

    def make(built: Path = setup, **options: Any) -> FollowStation:
        station = FollowStation(
            tmp_path, built, **{"detector": SURE, "watch": False, **options}
        )
        monkeypatch.setattr(
            ptz_owner, "time", SimpleNamespace(monotonic=lambda: station.now)
        )
        monkeypatch.setattr(ptz_core, "_get_cached_client", lambda _id: station.link)
        ptz_core.add_motion_listener(station.map.note_command)
        stations.append(station)
        for _ in range(6):
            station.camera.clock.sleep(1.0)
            station.map.run_once()
        assert station.map.status()["position"]["state"] == "known"
        return station

    yield make
    for station in stations:
        station.map.stop()
        ptz_core.remove_motion_listener(station.map.note_command)
    ptz_owner.reset_for_tests()


def needs_following() -> None:
    from image_guided_ptz.api import PlaceController

    if not hasattr(PlaceController, "expect_pose"):
        pytest.skip("needs a package that can be told where the camera looks")


@pytest.fixture
def station(make_station) -> FollowStation:
    needs_following()
    return make_station()


def sits(station: FollowStation, seconds: float = math.inf, where=SPOT) -> None:
    gone = station.now + seconds
    station.bird = Bird(lambda t: where if t < gone else None, 2.5)


def begin(station: FollowStation) -> None:
    sits(station)
    assert station.pass_time(10, until=lambda: station.driver.following_bird)


def at_rest(station: FollowStation, moves: int, action) -> list[float]:
    """Run ``action`` once, between two pulses, after that many of them."""
    done: list[float] = []

    def act(moving: bool = False) -> None:
        if not done and not station.link.moving and len(station.link.log) >= 2 * moves:
            done.append(station.now)
            action()

    tick = station.link._on_tick

    def ticking() -> None:
        tick()
        act()

    station.link._on_tick = ticking
    return done


def at_home(station: FollowStation) -> bool:
    pan, tilt, zoom = station.camera.true_pose()
    return angle_between((pan, tilt), HOME) < 2.5 and zoom < 1.1


def ended(station: FollowStation) -> None:
    assert station.driver.wait(60.0)
    assert not station.link.moving
    assert stops_follow_starts(station.link.log)
    assert ptz_owner.holder(CAMERA) is None


# ------------------------------------------------------------------ the switch
def test_the_switch_is_off_by_default_and_kept():
    assert DEFAULT_PTZ_CONFIG["follow_with_map"] is False
    assert normalize_ptz_config({})["follow_with_map"] is False
    assert normalize_ptz_config({"follow_with_map": True})["follow_with_map"] is True


def test_the_settings_form_loads_and_sends_the_switch():
    page = (Path(__file__).parents[1] / "templates" / "settings.html").read_text()
    assert 'id="ptzFollowWithMap"' in page
    assert (
        "getElementById('ptzFollowWithMap').checked = !!config.follow_with_map" in page
    )
    assert (
        "follow_with_map: document.getElementById('ptzFollowWithMap').checked" in page
    )


def test_the_app_connects_the_map_and_the_time_of_the_picture(
    manager,
    monkeypatch: pytest.MonkeyPatch,  # noqa: F811
):
    controller = manager.auto_ptz_controller
    assert controller._map_follow is manager.ptz_map.follow
    _set_frame(manager, 7, age=1.0)
    monkeypatch.setattr(manager, "_initialize_components", lambda: True)
    monkeypatch.setattr(manager, "_should_run_od_now", lambda: True)
    monkeypatch.setitem(manager.config, "MOTION_DETECTION_ENABLED", False)
    monkeypatch.setattr("detectors.detection_manager.time.sleep", lambda _: None)
    seen: list[float] = []
    controller.handle_detections = lambda **sent: seen.append(
        sent["received_monotonic"]
    )

    def detect(**kwargs: Any) -> DetectionResult:
        manager.stop_event.set()
        return DetectionResult(
            detected=True, original_frame=kwargs["frame"], detections=[]
        )

    manager.detection_service.detect = detect
    manager._detection_loop()
    assert seen == [manager.latest_raw_monotonic]


def commands_for(controller: AutoPtzController, sent: list, clock: list) -> list:
    bird = {"class_name": "bird", "confidence": 0.9}
    for step in range(60):
        clock[0] += 0.5
        if step < 20:
            x = 60 + step
            box = {"x1": x, "y1": 20, "x2": x + 9, "y2": 29}
            controller.handle_detections(
                frame_shape=(100, 100, 3), detections=[{**bird, **box}]
            )
        else:
            controller.handle_no_detection()
    return sent


@pytest.mark.parametrize("switch", [False, True], ids=["off", "on without a map"])
def test_the_usual_following_sends_the_same_commands_as_ever(switch):
    def controller(config: dict, with_map: bool) -> list:
        sent: list = []
        clock = [100.0]
        ptz = {"enabled": True, "overview_preset": "1", **config}
        made = AutoPtzController(
            camera_provider=lambda: {"id": 0, "ptz": ptz},
            command_runner=sent.append,
            clock=lambda: clock[0],
            worker_enabled=False,
        )
        if with_map:
            made.use_map(MapFollow(lambda: None, lambda: clock[0]))
        return commands_for(made, sent, clock)

    usual = controller({}, with_map=False)
    assert any(c.action == "move" for c in usual) and usual[-1].action == "goto"
    assert controller({"follow_with_map": switch}, with_map=True) == usual


def test_with_the_switch_off_a_map_is_not_used(make_station):
    station = make_station(with_map=False)
    sits(station, 20)
    station.pass_time(60)
    assert station.link.log == []
    assert any(c.action == "move" for _, c in station.worker.commands)


def test_a_package_that_cannot_follow_leaves_it_to_the_usual_way(
    make_station, monkeypatch
):
    from image_guided_ptz.api import PlaceController

    monkeypatch.delattr(PlaceController, "expect_pose", raising=False)
    station = make_station()
    sits(station, 10)
    station.pass_time(20)
    assert station.link.log == [] and station.driver._drive is None
    assert any(c.action == "move" for _, c in station.worker.commands)


def test_settings_keep_their_meaning_for_the_package():
    tuning = FollowTuning.from_config(normalize_ptz_config({}))
    assert tuning.target_size == 0.18 and tuning.dead_zone == 0.04
    assert tuning.zoom_dead_zone_ln == pytest.approx(0.28, abs=0.01)
    assert tuning.lost_timeout_sec == 10.0
    narrow = {"follow_zoom_target_pct": 0.02, "follow_zoom_deadband_pct": 0.5}
    assert FollowTuning.from_config(normalize_ptz_config(narrow)).zoom_dead_zone_ln > 0
    short = FollowTuning.from_config(normalize_ptz_config({"lost_timeout_sec": 2}))
    assert short.lost_timeout_sec == MIN_LOST_TIMEOUT_SEC


# ------------------------------------------------------------------- following
def test_a_bird_is_centred_enlarged_and_the_camera_comes_home(station):
    states = set()
    turning = {"following": [], "returning": []}

    def note() -> None:
        state = station.follower.status()["state"]
        states.add(state)
        if station.link.moving:
            on_the_way = station.driver.returning_from_bird
            kind = "returning" if on_the_way else "following"
            turning[kind].append(station.map.turning_camera())

    tick = station.link._on_tick
    station.link._on_tick = lambda: (tick(), note())
    sits(station, 60)
    station.bird = Bird(station.bird.where, 4.0)
    # How exactly it can centre; by default a bird near the middle is left alone.
    station.driver._controller.follow_config.calm_zone = 0.04
    began = station.now
    station.pass_time(70)
    ended(station)
    late = [k for k in station.looks if began + 45 < k.t < began + 60]
    assert all(k.offset and max(map(abs, k.offset)) < 0.12 for k in late)
    assert 0.12 < late[-1].area < 0.25
    pan, tilt, zoom = station.camera.true_pose()
    assert angle_between((pan, tilt), HOME) < 2.0 and zoom < 1.1
    assert {"tracking", "returning"} <= states
    assert station.follower.status()["state"] == "overview"
    assert station.worker.commands == [], "the usual following stays out of it"
    # Birds are photographed while it follows, but not on the way home.
    assert turning["following"] and not any(turning["following"])
    assert turning["returning"] and all(turning["returning"])
    assert station.map.status()["position"]["state"] == "known"
    drive = station.map.status()["drive"]
    assert drive["kind"] == "follow" and drive["outcome"] == "home"


def two_birds(station: FollowStation, other: tuple[float, float], best: Any) -> list:
    """A second bird beside the first; ``best(t)`` says whether it has the best score.
    Returns the left edges of the boxes of the first one."""
    first, edges = station.bird, []
    assert first is not None

    def detect(received: float) -> None:
        found = []
        for bird, wins in (
            (first, not best(received)),
            (Bird(lambda _t: other, first.radius_deg), best(received)),
        ):
            station.bird = bird
            box = station.box_at(received - station.detector.stream_delay)
            if box is not None:
                corners = dict(zip(("x1", "y1", "x2", "y2"), box, strict=True))
                confidence = 0.95 if wins else 0.6
                found.append(
                    {"class_name": "bird", "confidence": confidence, **corners}
                )
                if bird is first:
                    edges.append(max(0.0, box[0]))
        station.bird = first
        if not found:
            station.follower.handle_no_detection()
            return
        station.follower.handle_detections(
            frame_shape=(HEIGHT, WIDTH, 3),
            detections=found,
            min_confidence=0.5,
            received_monotonic=received,
        )

    station._detect = detect
    return edges


def test_of_two_birds_the_one_followed_so_far_is_followed_on(station):
    """The other one has the better score most of the time, and the camera turns."""
    from image_guided_ptz.api import PlaceController

    if not hasattr(PlaceController, "nearest_box"):
        pytest.skip("needs a package that knows which box is nearest")
    spot, other = (17.0, -12.0), (7.0, -12.0)
    sits(station, where=spot)
    given = []
    see = station.driver.see_bird
    station.driver.see_bird = lambda sighting: (given.append(sighting), see(sighting))
    edges = two_birds(station, other, lambda _t: station.driver.following_bird)
    assert station.pass_time(10, until=lambda: station.driver.following_bird)
    station.pass_time(40)
    assert station.driver.following_bird and len(given) > 10
    assert station.camera.true_pose()[0] > 5.0, "the camera turned"
    assert all(
        sighting.box[0]
        == pytest.approx(min(edges, key=lambda x: abs(x - sighting.box[0])))
        for sighting in given
    )


def test_a_bird_seen_again_while_the_package_still_looks_is_followed_on(make_station):
    """It waits longer than the lost timeout after it zoomed out for a last look."""
    from image_guided_ptz.follow import FollowConfig

    if not hasattr(FollowConfig(), "widen_after"):
        pytest.skip("needs a package that zooms out before it gives up")
    station = make_station()
    # In the station's own time: the drive's thread moves the clock on, so the test
    # cannot hide the bird at a certain moment itself.
    hidden = station.now + 34.0
    seen_again = hidden + 10.25  # without the package's word 9 s are already too long
    station.bird = Bird(lambda t: None if hidden <= t < seen_again else SPOT, 2.5)
    # The job counts as following a moment before it has noted its bird.
    assert station.pass_time(10, until=lambda: station.driver._bird is not None)
    followed = station.driver._bird
    station.pass_time(seen_again + 20 - station.now)
    assert station.driver._bird is followed and not followed.given_up
    assert followed.last_box > seen_again


def test_the_time_for_one_bird_that_ends_during_a_pulse_counts_once(
    make_station, monkeypatch
):
    """The package finishes the pulse before it says that it drives home, and the boxes
    seen until then must not use the time up again."""
    station = make_station(detector=Detector(interval=0.4, misses=0.0))
    follow, driver = station.map.follow, station.driver
    counted: list[float] = []
    monkeypatch.setattr(follow, "_count", lambda *args: counted.append(args[2]))
    limits: list[float] = []
    tick = station.link._on_tick

    def end_the_time_during_a_pulse() -> None:
        lease = driver._grip.lease
        moving = lease is not None and lease.moving
        if not limits and moving and driver.following_bird and driver.followed_sec > 1:
            limits.append(driver.followed_sec)
            monkeypatch.setattr("core.ptz_map_follow.MAX_FOLLOW_SEC", limits[0])
        tick()

    monkeypatch.setattr(station.link, "_on_tick", end_the_time_during_a_pulse)
    sits(station)
    assert station.pass_time(20, until=lambda: bool(counted))
    assert station.pass_time(60, until=lambda: not driver.following_bird)
    assert counted.count(limits[0]) == 1


def test_when_the_way_home_begins():
    now = [100.0]
    bird = FollowedBird(8.2, 0.18, last_seen=95.0, since=0.0, directions=[], tells=True)
    driver = SimpleNamespace(_bird=bird, _clock=lambda: now[0])
    going_home = MapDriver._going_home.fget
    now[0] = 110.0
    assert not going_home(driver), "the package says when"
    bird.given_up = True
    assert going_home(driver)
    bird.given_up, bird.sent_home = False, True
    assert going_home(driver), "it was told to, and finishes a pulse first"
    old = FollowedBird(8.2, 0.18, last_seen=95.0, since=0.0, directions=[])
    driver._bird, now[0] = old, 100.0
    assert not going_home(driver)
    now[0] = 103.3
    assert going_home(driver), "an older package does not, so the time counts"
    driver._bird = None
    assert not going_home(driver)


def test_which_box_is_left_while_a_bird_is_followed():
    asked = []

    def nearest(sightings: list[Sighting]) -> int | None:
        asked.append([s.box for s in sightings])
        return answer[0]

    controller = AutoPtzController(camera_provider=lambda: None, worker_enabled=False)
    controller._map_follow = SimpleNamespace(
        worth_following=lambda sightings: [True] * len(sightings), nearest=nearest
    )

    def box(x: float, confidence: float, name: str = "bird") -> dict[str, Any]:
        corners = {"x1": x, "y1": 10, "x2": x + 20, "y2": 40}
        return {"class_name": name, "confidence": confidence, **corners}

    best, near = box(100, 0.9), box(10, 0.5)
    answer: list[int | None] = [1]
    assert controller._without_ignored((100, 200, 3), [best, near], 0.0) == [near]
    answer[0] = None  # nothing is followed yet, or an older package
    assert controller._without_ignored((100, 200, 3), [best, near], 0.0) == [best, near]
    asked.clear()
    others = [best, box(60, 0.9, "person")]
    assert controller._without_ignored((100, 200, 3), others, 0.0) == others
    assert not asked, "one bird is no choice"


def test_an_older_package_cannot_say_which_box_is_nearest():
    sighting = Sighting((0.0, 0.0, 10.0, 10.0), (100, 200, 3), 0.0)
    driver = SimpleNamespace(
        _bird_lock=threading.Lock(),
        _bird=SimpleNamespace(taken=True),
        _controller=SimpleNamespace(),
    )
    assert MapDriver.nearest_to_bird(driver, [sighting]) is None
    driver._controller = SimpleNamespace(
        nearest_box=lambda boxes, _shape: len(boxes) - 1
    )
    assert MapDriver.nearest_to_bird(driver, [sighting, sighting]) == 1
    driver._bird.taken = False
    assert MapDriver.nearest_to_bird(driver, [sighting]) is None


def test_one_frame_alone_does_not_start_it(make_station):
    needs_following()
    station = make_station(detector=Detector(false_alarms=(8.0, 20.0)))
    station.pass_time(40)
    assert station.false_alarms == [], "the detector did report a bird"
    assert station.link.log == [] and station.worker.commands == []
    assert station.map.follow._sightings, "and the map was asked"


def test_the_map_of_another_camera_is_not_used(station):
    station.map._map = replace(station.map._map, camera_id=CAMERA + 1)
    sits(station)
    station.pass_time(5)
    assert not station.driver.active
    assert station.worker.commands, "the usual way"


def test_a_picture_from_before_the_camera_rested_is_not_used(station):
    station.pending_received = 0.0
    begin(station)
    boxes: list[tuple[float, float]] = []
    controller = station.driver._controller
    follow = controller.follow

    def noted(*args: Any) -> Any:
        boxes.append((station.pending_received, station.driver._grip.last_stop))
        return follow(*args)

    controller.follow = noted
    detect = station._detect

    def detecting(received: float) -> None:
        station.pending_received = received
        detect(received)

    station._detect = detecting
    station.pass_time(90, until=lambda: len(boxes) > 8)
    # The first box only starts the package, which then waits for a newer one.
    assert len(boxes) > 8
    assert all(received - stop >= 1.5 for received, stop in boxes[1:])


def test_the_statistics_see_no_favourite_spot_where_a_bird_was_followed(make_station):
    needs_following()
    station = make_station(watch=True)
    watch = [station.now]

    def watcher() -> None:
        if station.now >= watch[0] + 1 and not station.link.moving:
            watch[0] = station.now
            station.map.run_once()

    tick = station.link._on_tick
    station.link._on_tick = lambda: (tick(), watcher())
    sits(station, 90)  # large, so that the camera hardly has to zoom
    station.bird = Bird(station.bird.where, 6.0)
    station.pass_time(100)
    ended(station)
    station.pass_time(5)
    station.map._save_open_view()
    with station.connect() as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM ptz_view_intervals")]
    away = [
        r for r in rows if r["pan"] and angle_between((r["pan"], r["tilt"]), HOME) > 3
    ]
    assert away, "the watcher located the view while the bird was followed"
    assert all(r["following"] for r in away)
    assert any(not r["following"] for r in rows), "home counts as watched"


def test_the_package_gets_the_settings_and_every_empty_frame(station):
    ptz = {
        **station.active_camera()["ptz"],
        "deadband": 0.07,
        "follow_zoom_deadband_pct": 0.09,
        "lost_timeout_sec": 12.0,
    }
    station.storage.update_ptz_config(CAMERA, ptz)
    sits(station, 12)
    nothing: list[float] = []
    controller = station.driver._controller or station.driver._ready_controller()
    no_target = controller.no_target
    controller.no_target = lambda: (nothing.append(station.now), no_target())
    began = station.now
    station.pass_time(40)
    station.driver.wait(60)
    used = controller.follow_config
    wanted = FollowTuning.from_config(normalize_ptz_config(ptz))
    assert (used.dead_zone, used.lost_timeout_s) == (0.07, 12.0)
    assert used.zoom_dead_zone_ln == wanted.zoom_dead_zone_ln > 0.4
    assert len([t for t in nothing if began + 12 < t < began + 24]) >= 5


def test_the_package_is_told_only_a_position_that_is_certain(station):
    told: list[tuple] = []
    runner = SimpleNamespace(last_pose={"zoom": 4.0})
    controller = SimpleNamespace(
        runner=runner, expect_pose=lambda *pose: told.append(pose)
    )
    wide, close = (5.0, -9.0, 1.0), (5.0, -9.0, 4.0)
    driver = station.driver

    def tell(state: str, reason: str, pose: Any) -> list[tuple]:
        told.clear()
        runner.last_pose = {"zoom": 4.0}
        driver._expect_start(controller, Position(state, reason, pose))
        assert runner.last_pose is None, "its own may be from before the arrows"
        return list(told)

    assert tell("known", "", close) == [close]
    assert tell("estimated", "moving", wide) == [wide]
    assert tell("estimated", "moving", close) == [], "how far it zoomed is a guess"
    assert tell("unknown", "not_found", wide) == []
    assert tell("known", "", None) == []
    station.map._map.tracker.note_command(zooms_in=True)
    assert tell("estimated", "moving", wide) == [], "zoomed in since"


def test_far_off_the_map_picture_only_the_choice_of_the_drive_is_cautious(station):
    """Following sizes its moves by the zoom: 1.2 for a wide view would be wrong."""
    station.run(5)
    driver, controller = station.driver, station.map._map.driver._ready_controller()
    pan, tilt, _ = station.camera.true_pose()
    told: list[tuple] = []
    controller.expect_pose = lambda *pose: told.append(pose)
    unsure = Position("known", "", (pan, tilt, 1.01), drive_zoom=1.2)
    assert driver._start_pose(controller, unsure) is None, "the careful drive"
    assert driver._start_pose(controller, replace(unsure, drive_zoom=1.01)) is not None
    told.clear()
    driver._expect_start(controller, unsure)
    assert told == [(pan, tilt, 1.01)]


def test_a_bird_on_the_way_home_waits_until_the_camera_is_there(station):
    sits(station, 15)
    turning: list[bool] = []
    states: list[str] = []
    tick = station.link._on_tick

    def ticking() -> None:
        tick()
        if station.driver.returning_from_bird and station.bird is not None:
            if station.bird.where(station.now) is None:
                sits(station)  # it is back, just too late
        if turning or station.driver.returning_from_bird:
            if station.driver.following_bird and station.link.moving:
                turning.append(station.map.turning_camera())
                states.append(station.follower.status()["state"])

    station.link._on_tick = ticking
    station.pass_time(12)
    station.driver.wait(120)
    assert len(turning) > 20 and all(turning), "no photos of a turning camera"
    assert set(states[5:]) == {"returning"}
    assert station.follower.status()["state"] == "overview"


def test_a_box_after_the_end_does_not_start_the_package_again(station):
    begin(station)
    driver, late = station.driver, []
    controller = driver._controller
    follow, after_end = controller.follow, []

    def see_one_more(_event: dict[str, Any]) -> None:
        after_end.append(station.now)
        driver._bird.last_seen = station.now
        driver._grip.last_stop = -math.inf
        driver.see_bird(Sighting((90, 90, 120, 120), (HEIGHT, WIDTH, 3), station.now))

    def noted(*args: Any) -> Any:
        if after_end:
            late.append(station.now)
            return None
        return follow(*args)

    controller.follow = noted
    station.pass_time(12)
    controller.add_listener(see_one_more, events=("target_lost",))
    station.bird = None
    station.pass_time(40)
    driver.wait(120)
    assert after_end and not late


@pytest.mark.parametrize("interval", [0.4, 2.0])
def test_a_short_lost_timeout_does_not_end_it_during_its_own_moves(
    make_station, interval
):
    needs_following()
    station = make_station(
        config={"lost_timeout_sec": 2.0},
        detector=Detector(interval=interval, misses=0.0),
    )
    sits(station)
    began = station.now
    station.pass_time(90)
    late = [k for k in station.looks if k.t > began + 40]
    assert station.driver.following_bird
    assert sum(max(map(abs, k.offset or (1,))) < 0.1 for k in late) > 0.8 * len(late)


def test_an_empty_box_is_no_bird(station):
    def look(*box: float) -> None:
        station.follower.handle_detections(
            frame_shape=(HEIGHT, WIDTH, 3),
            detections=[
                {"class_name": "bird", "confidence": 0.9}
                | dict(zip(("x1", "y1", "x2", "y2"), box, strict=True))
            ],
            received_monotonic=station.now,
        )

    empty = [(50, 50, 50, 90), (900, 50, 950, 90), (60, 50, 40, 90)]
    empty.append((math.nan, 50, 90, 90))
    for box in empty * 2:
        look(*box)
        station.pass_time(0.5)
    assert not station.driver.active
    begin(station)
    assert station.pass_time(20, until=lambda: "start" in station.link.log)
    for box in empty:
        look(*box)
    assert station.driver.following_bird


# ------------------------------------------------------------------ never a bird
def runs_of(station: FollowStation) -> list[list[float]]:
    """When the camera begins to follow, and when it is on its way home again."""
    runs: list[list[float]] = []
    tick = station.link._on_tick
    before = [False]

    def ticking() -> None:
        tick()
        driver = station.driver
        now = driver.following_bird and not driver.returning_from_bird
        if now and not before[0]:
            runs.append([station.now, math.inf])
        if before[0] and not now:
            runs[-1][1] = station.now
        before[0] = now

    station.link._on_tick = ticking
    return runs


def share_away(station: FollowStation, began: float) -> float:
    looks = [k for k in station.looks if k.t >= began]
    away = [angle_between(k.pose[:2], HOME) > 2 or k.pose[2] > 1.1 for k in looks]
    return sum(away) / len(away)


def test_what_never_leaves_gets_less_and_less_time_and_the_patrol_goes_on(
    make_station,
):
    needs_following()
    station = make_station(watch=True)
    add_place(station)
    station.map.set_patrol(True)
    began = station.now
    runs = runs_of(station)
    sits(station)
    station.pass_time(5400)
    station.driver.wait(120)
    starts = [start for start, _ in runs]
    assert len(runs) == 4 and all(295 < end - start < 310 for start, end in runs)
    pauses = [b - a[1] for a, b in zip(runs, starts[1:], strict=False)]
    assert [round(pause / 600) for pause in pauses] == [1, 2, 4]
    assert share_away(station, began) < 0.35
    assert station.map.status()["places"][0]["reached"] >= 1
    assert station.worker.commands == [], "not the usual way instead"


def test_the_pause_does_not_grow_for_ever(make_station, monkeypatch):
    needs_following()
    monkeypatch.setattr("core.ptz_map_follow.MAX_FOLLOW_SEC", 30.0)
    monkeypatch.setattr("core.ptz_map_follow.IGNORE_SEC", 60.0)
    monkeypatch.setattr("core.ptz_map_follow.MAX_IGNORE_SEC", 120.0)
    monkeypatch.setattr("core.ptz_map_follow.QUIET_SEC", 120.0)
    station = make_station(watch=True)
    runs = runs_of(station)
    sits(station)
    station.pass_time(700)
    pauses = [b[0] - a[1] for a, b in zip(runs, runs[1:], strict=False)]
    assert pauses[0] < 90 and len(pauses) >= 4
    assert all(115 < pause < 150 for pause in pauses[1:])


def test_a_busy_feeder_is_watched_again_after_one_long_guest(make_station):
    """The birds of 90 minutes: never a minute without one."""
    needs_following()
    station = make_station(watch=True, detector=Detector())
    rng, visits, at = np.random.default_rng(3), [(0.0, 360.0)], 390.0
    while at < 5400:
        visits.append((at, at + rng.uniform(40, 150)))
        at = visits[-1][1] + rng.uniform(10, 45)
    began = station.now
    runs = runs_of(station)
    station.bird = Bird(
        lambda t: SPOT if any(a <= t - began < b for a, b in visits) else None, 1.8
    )
    station.pass_time(5400)
    followed = [
        any(start < began + b and end > began + a for start, end in runs)
        for a, b in visits
    ]
    assert len(visits) > 35
    assert sum(followed) > 0.8 * len(visits)
    later = [hit for hit, (a, _) in zip(followed, visits, strict=True) if a > 1000]
    # Now and then a bird comes and leaves while the camera is on its way home.
    assert sum(later) >= len(later) - 2, "one pause of ten minutes, and no other"


@pytest.mark.parametrize("until_zoom", [1.2, 2.5])
def test_what_looks_like_a_bird_only_from_afar_keeps_the_camera_no_longer(
    make_station, until_zoom
):
    needs_following()
    station = make_station(watch=True, detector=Detector())
    began = station.now
    runs = runs_of(station)

    def where(t: float) -> tuple[float, float] | None:
        return SPOT if station.camera.pose_at(t)[2] < until_zoom else None

    station.bird = Bird(where, 1.0)
    station.pass_time(3600)
    assert all(end - start < 60 for start, end in runs)
    assert share_away(station, began) < 0.3
    longest = max(b[0] - a[1] for a, b in zip(runs, runs[1:], strict=False))
    assert longest > 1100, "the second pause is twice as long"


def make_due(station: FollowStation) -> None:
    """The schedule keeps to real time, not to that of the simulation."""
    for path in station.map._map.setup_dir.glob("**/patrol_state.json"):
        state = json.loads(path.read_text())
        path.write_text(json.dumps({**state, "last_attempt": {}, "last_ok": {}}))


def pass_rounds(station: FollowStation, until: Callable[[], bool]) -> bool:
    """Up to 12 rounds, one every ten minutes."""
    for _ in range(12):
        if station.pass_time(600, until=until):
            return True
        make_due(station)
    return until()


def test_a_spot_only_the_patrol_sees_is_not_ignored_for_good(make_station):
    needs_following()
    station = make_station(watch=True)
    add_place(station, spot=(-36.0, -12.0), interval_min=10)
    station.map.set_patrol(True)
    runs = runs_of(station)
    sits(station, where=(-36.0, -12.0))
    assert pass_rounds(station, lambda: bool(runs) and runs[-1][1] < math.inf)
    spots = station.map.follow._spots
    assert len(spots) == 1 and spots[0].exhausted == 1
    first_run = len(runs)
    station.bird = None
    station.pass_time(900)
    sits(station, where=(-36.0, -12.0))
    began = station.now
    assert pass_rounds(station, lambda: len(runs) > first_run)
    assert station.now - began < 1300, "a new bird at the place, the next round"


def test_a_place_seen_empty_on_patrol_counts(make_station, monkeypatch):
    needs_following()
    monkeypatch.setattr("core.ptz_map_follow.MAX_FOLLOW_SEC", 30.0)
    monkeypatch.setattr("core.ptz_map_follow.IGNORE_SEC", 3600.0)
    station = make_station(watch=True)
    add_place(station, spot=(-36.0, -12.0), interval_min=1, dwell_s=30)
    station.map.set_patrol(True)
    runs = runs_of(station)
    sits(station, where=(-36.0, -12.0))
    assert pass_rounds(station, lambda: bool(runs) and runs[-1][1] < math.inf)
    (spot,) = station.map.follow._spots
    station.bird = None
    assert pass_rounds(station, lambda: not station.map.follow._spots)
    assert station.now < spot.ignored_until - 600


def tire(station: FollowStation, monkeypatch: pytest.MonkeyPatch) -> None:
    """Something at ``SPOT`` has used up its time; from now on the real limit."""
    monkeypatch.setattr("core.ptz_map_follow.MAX_FOLLOW_SEC", 30.0)
    begin(station)
    station.pass_time(60)
    station.driver.wait(120)
    station.pass_time(20)
    assert at_home(station) and not station.driver.active
    assert len(station.map.follow._spots) == 1
    monkeypatch.setattr("core.ptz_map_follow.MAX_FOLLOW_SEC", 300.0)


def test_another_bird_is_followed_while_a_branch_stays(make_station, monkeypatch):
    needs_following()
    station = make_station(watch=True)
    tire(station, monkeypatch)
    station.pass_time(60)
    assert not station.driver.active
    began = station.now
    sits(station, where=(-14.0, -12.0))
    assert station.pass_time(10, until=lambda: station.driver.following_bird)
    assert station.now - began < 10


def test_a_spot_seen_empty_for_a_minute_starts_afresh(make_station, monkeypatch):
    needs_following()
    station = make_station(watch=True)
    tire(station, monkeypatch)
    station.bird = None
    station.pass_time(40)
    sits(station)
    station.pass_time(20)
    assert not station.driver.active, "a few empty frames are no departure"
    station.bird = None
    station.pass_time(65)
    begin(station)


@pytest.mark.parametrize("why", ["no picture", "no motion"])
def test_time_without_a_look_is_not_time_seen_empty(make_station, monkeypatch, why):
    needs_following()
    station = make_station(watch=True)
    tire(station, monkeypatch)
    (spot,) = station.map.follow._spots
    detect = station._detect
    station._detect = lambda _received: (
        station.follower.handle_no_detection(searched=False)
        if why == "no motion"
        else None
    )
    station.pass_time(120)
    station._detect = detect
    station.bird = None
    station.pass_time(3)
    assert station.map.follow._spots == [spot], "one empty frame after the pause"
    sits(station)
    station.pass_time(20)
    assert not station.driver.active


@pytest.mark.parametrize("moves", [True, False])
def test_only_a_searched_frame_can_show_an_empty_spot(manager, monkeypatch, moves):  # noqa: F811
    _set_frame(manager, 7, age=1.0)
    monkeypatch.setattr(manager, "_initialize_components", lambda: True)
    monkeypatch.setattr(manager, "_should_run_od_now", lambda: True)
    monkeypatch.setitem(manager.config, "MOTION_DETECTION_ENABLED", True)
    monkeypatch.setattr("detectors.detection_manager.time.sleep", lambda _: None)
    monkeypatch.setattr(manager, "_idle", lambda _seconds: None)

    def motion(_frame: Any) -> bool:
        manager.stop_event.set()
        return moves

    manager.motion_detector = SimpleNamespace(detect=motion)
    manager.detection_service.detect = lambda **kwargs: DetectionResult(
        detected=False, original_frame=kwargs["frame"], detections=[]
    )
    looks: list[bool] = []
    manager.ptz_map.follow.saw_nothing = lambda: looks.append(True)
    manager._detection_loop()
    assert looks == [True] * moves


def test_an_ignored_spot_does_not_cost_the_usual_way_its_bird(
    make_station, monkeypatch
):
    """The usual way loses a bird now and then by itself, depending on the noise of
    the detector. So this looks at every single picture, not at how well it goes."""
    needs_following()
    station = make_station(watch=True)
    tire(station, monkeypatch)
    follow = station.map.follow
    follow._not_before = math.inf  # as after a failed attempt
    station.pass_time(20)
    assert not station.worker.commands, "the branch is no bird for the usual way either"
    kept: list[tuple[bool, bool]] = []
    worth_following = follow.worth_following

    def noted(sightings: list[Sighting]) -> list[bool]:
        worth = worth_following(sightings)
        known = station.driver._known_pose() is not None
        kept.extend((known, worthy) for worthy in worth)
        return worth

    follow.worth_following = noted
    sits(station, where=(-14.0, -12.0))
    station.pass_time(90)
    assert follow._spots
    assert all(worthy for _, worthy in kept), "not one picture of the bird is lost"
    unknown = [worthy for known, worthy in kept if not known]
    assert len(unknown) > 10, "that is so while the usual way turns the camera"
    assert "move" in {c.action for _, c in station.worker.commands}


def test_without_a_position_nothing_is_ignored(make_station, monkeypatch):
    needs_following()
    station = make_station(watch=True)
    tire(station, monkeypatch)
    monkeypatch.setattr(station.driver, "_known_pose", lambda: None)
    assert station.pass_time(10, until=lambda: station.driver.active)


def test_while_the_camera_looks_elsewhere_nothing_is_seen_empty(
    make_station, monkeypatch
):
    needs_following()
    station = make_station(watch=True)
    tire(station, monkeypatch)
    status = station.map.status()["map"]
    x, y = station.map._map.view.to_fraction(-32.0, -15.0)
    station.map.drive_to(status["id"], x, y)
    station.driver.wait(60)
    station.follower.pause_for_external("Test")  # no way home meanwhile
    station.follower._external_pause_reason = ""
    station.follower._manual_view_until = math.inf
    station.pass_time(120)
    assert station.map.follow._spots


def ignoring(*, in_view: bool) -> tuple[MapFollow, list[float]]:
    """An ignored spot, a camera that never moves, and a clock to set."""
    now = [0.0]
    driver = SimpleNamespace(
        shows=lambda _directions: in_view, direction_of=lambda _sighting: SPOT
    )
    current = SimpleNamespace(driver=driver)
    follow = MapFollow(lambda: current, lambda: now[0])
    follow._count(driver, [SPOT], MAX_FOLLOW_SEC)
    assert len(follow._spots) == 1
    return follow, now


def test_a_long_gap_between_two_empty_looks_is_not_time_seen_empty():
    follow, now = ignoring(in_view=True)
    for at in (0.0, GONE_SEC * 2, GONE_SEC * 4):
        now[0] = at
        follow.saw_nothing()
    assert follow._spots
    while now[0] < GONE_SEC * 5 + LOOK_GAP_SEC:
        now[0] += LOOK_GAP_SEC - 1
        follow.saw_nothing()
    assert not follow._spots


def test_a_sighting_begins_the_empty_minute_anew():
    follow, now = ignoring(in_view=True)
    bird = Sighting((0, 0, 1, 1), (HEIGHT, WIDTH, 3), 0.0)
    for _ in range(3):
        for _ in range(int(GONE_SEC) - 10):
            now[0] += 1
            follow.saw_nothing()
        now[0] += 1
        assert follow.worth_following([bird]) == [False]
    assert follow._spots


def test_the_spots_of_another_map_are_forgotten():
    follow, _ = ignoring(in_view=True)
    other = SimpleNamespace(direction_of=lambda _sighting: SPOT)
    follow._current = lambda: SimpleNamespace(driver=other)
    bird = Sighting((0, 0, 1, 1), (HEIGHT, WIDTH, 3), 0.0)
    assert follow.worth_following([bird]) == [True]
    assert not follow._spots


@pytest.mark.parametrize("in_time", [True, False])
def test_a_run_that_ends_by_itself_does_not_use_up_the_time(in_time):
    driver = SimpleNamespace(
        stop_following=lambda: None, sent_home=in_time, bird_directions=lambda: [SPOT]
    )
    follow = MapFollow(lambda: None, lambda: 0.0)
    follow._give_up(driver)
    assert len(follow._spots) == in_time


@pytest.mark.parametrize(
    ("last_seen", "towards"),
    [
        (98.0, True),
        (96.7, False),  # the package looks for a lost bird further out
        (92.0, False),  # the way home
    ],
)
def test_only_a_move_right_after_a_box_goes_towards_the_bird(last_seen, towards):
    bird = FollowedBird(
        lost_timeout_sec=8.2,
        target_size=0.18,
        last_seen=last_seen,
        since=0.0,
        directions=[SPOT],
    )
    driver = SimpleNamespace(
        following_bird=True,
        _going_home=False,
        _bird=bird,
        _clock=lambda: 100.0,
        _tracker=SimpleNamespace(note_command=lambda **_kind: None),
    )
    MapDriver._note_start(driver)
    assert bird.turned_at == (100.0 if towards else None)


def test_a_spot_without_trouble_is_forgotten_also_when_nobody_looks():
    follow, now = ignoring(in_view=False)
    until = follow._spots[0].ignored_until
    now[0] = until + QUIET_SEC - 1
    follow.saw_nothing()
    assert follow._spots, "the hour begins when the pause ends"
    now[0] = until + QUIET_SEC
    follow.saw_nothing()
    assert not follow._spots


@pytest.mark.parametrize(
    ("seen_until", "turned_at", "stayed"),
    [
        (20.0, None, False),  # the camera never turned to it
        (61.0, None, True),  # it had no need to: a big bird in the middle
        (19.0, 20.0, False),  # gone as soon as the camera turned
        (21.0, 20.0, True),
        (59.0, 60.0, False),
        (61.0, 62.0, True),  # it left during a move, but had been there long
    ],
)
def test_a_bird_shows_itself_after_a_move_or_by_staying(seen_until, turned_at, stayed):
    bird = FollowedBird(
        lost_timeout_sec=8.2,
        target_size=0.18,
        last_seen=seen_until,
        since=0.0,
        directions=[SPOT],
        last_box=seen_until,
        turned_at=turned_at,
    )
    assert MapDriver.bird_stayed.fget(SimpleNamespace(_bird=bird)) == stayed


def test_on_patrol_a_direction_is_known_before_the_place_is_confirmed(
    make_station, monkeypatch
):
    """With a motor exactly like its model: what is left is what the calculation itself
    gets wrong. How far a motor with scatter gets away from it is a matter of luck."""
    needs_following()
    station = make_station(watch=True, speed_noise=0.0, duration_jitter_s=0.0)
    add_place(station)
    station.map.set_patrol(True)
    seen: list[tuple[float, float] | None] = []
    truth: list[tuple[float, float]] = []
    tick = station.link._on_tick
    monkeypatch.setattr(station.driver, "_known_pose", lambda: None)
    middle = (WIDTH * 0.49, HEIGHT * 0.49, WIDTH * 0.51, HEIGHT * 0.51)

    def ticking() -> None:
        tick()
        if station.driver.patrolling and not station.link.moving:
            sighting = Sighting(middle, (HEIGHT, WIDTH, 3), station.now)
            seen.append(station.driver.direction_of(sighting))
            truth.append(station.camera.true_pose()[:2])

    station.link._on_tick = ticking
    assert station.pass_time(400, until=lambda: station.driver.patrolling)
    station.driver.wait(60)
    known = [(a, b) for a, b in zip(seen, truth, strict=True) if a is not None]
    assert len(known) > len(seen) / 2
    # It is worst while the camera comes to rest: 1.2 degrees. It was 4.6 as long as
    # the package left the gear slack out of a step back.
    assert max(angle_between(a, b) for a, b in known) < SAME_SPOT_DEG / 2
    assert not station.driver.patrolling
    sighting = Sighting(middle, (HEIGHT, WIDTH, 3), station.now)
    assert station.driver.direction_of(sighting) is None


# -------------------------------------------------------------- who has the camera
def test_the_arrows_win_and_following_waits_for_the_user(station):
    begin(station)
    pressed = at_rest(
        station, 1, lambda: ptz_core.continuous_move(CAMERA, pan=-1.0, duration_ms=500)
    )
    station.driver.wait(60)
    assert pressed
    ended(station)
    assert station.link.log[-2:] == ["user start", "stop"]
    moves = len(station.link.log)
    station.follower.notify_manual_drive()
    station.pass_time(10)
    assert len(station.link.log) == moves, "nothing moves while the user looks"
    assert station.pass_time(15, until=lambda: station.driver.following_bird)


def test_an_arrow_in_the_middle_of_a_pulse_waits_only_for_its_stop(station):
    begin(station)
    threads: list[threading.Thread] = []

    def press() -> None:
        ptz_core.continuous_move(CAMERA, tilt=1.0, duration_ms=200)

    tick = station.link._on_tick

    def ticking() -> None:
        tick()
        if station.link.moving and not threads:
            lease = ptz_owner.holder(CAMERA)
            threads.append(threading.Thread(target=press))
            threads[0].start()
            assert lease is not None and lease._revoked.wait(10.0)

    station.link._on_tick = ticking
    station.driver.wait(60)
    threads[0].join(10)
    ended(station)
    assert station.link.log[-4:] == ["start", "stop", "user start", "stop"]


def test_a_click_on_the_map_wins_also_on_the_way_home(station):
    sits(station, 15)
    status = station.map.status()["map"]
    x, y = station.map._map.view.to_fraction(-30.0, -15.0)
    clicked: list[str] = []
    tick = station.link._on_tick

    def ticking() -> None:
        tick()
        home = station.driver.returning_from_bird and not station.link.moving
        if home and station.link.log and not clicked:
            clicked.append("now")
            threading.Thread(
                target=lambda: clicked.append(station.map.drive_to(status["id"], x, y))
            ).start()
            lease = station.driver._drive.lease
            assert lease._revoked.wait(10.0)

    station.link._on_tick = ticking
    station.pass_time(200, until=lambda: len(clicked) == 2)
    station.driver.wait(60)
    ended(station)
    drive = station.map.status()["drive"]
    assert drive["kind"] == "spot" and drive["outcome"] == "arrived"
    assert angle_between(station.camera.true_pose()[:2], (-30.0, -15.0)) < 3.5
    assert station.follower.is_paused() == (False, "")


def test_a_click_wins_while_a_bird_is_followed(station):
    begin(station)
    ids: list[str] = []

    def click() -> None:
        def go() -> None:
            status = station.map.status()["map"]
            x, y = station.map._map.view.to_fraction(-30.0, -15.0)
            ids.append(station.map.drive_to(status["id"], x, y))

        lease = ptz_owner.holder(CAMERA)
        threading.Thread(target=go).start()
        assert lease is not None and lease._revoked.wait(10.0)

    clicked = at_rest(station, 1, click)
    station.pass_time(120, until=lambda: bool(ids))
    station.driver.wait(60)
    ended(station)
    assert clicked and station.map.status()["drive"]["outcome"] == "arrived"


def test_after_a_stop_the_camera_stays_a_while_and_then_goes_home(station):
    station.watch = True  # it starts the way home
    begin(station)
    stopped = at_rest(station, 2, lambda: ptz_core.stop(CAMERA))
    station.driver.wait(60)
    ended(station)
    assert stopped
    station.bird = None
    station.pass_time(1)  # it coasts
    pose = station.camera.true_pose()
    assert angle_between(pose[:2], HOME) > 2
    assert station.follower._zoom_in_locked_until_overview
    station.pass_time(12)
    assert station.camera.true_pose() == pose, "the user still looks at it"
    station.pass_time(300)
    assert at_home(station)
    assert station.worker.commands == [], "the map leads home, not the preset"
    assert not station.follower._zoom_in_locked_until_overview


def test_after_a_stop_a_bird_that_stays_is_followed_again(station):
    begin(station)
    stopped = at_rest(station, 2, lambda: ptz_core.stop(CAMERA))
    station.driver.wait(60)
    assert station.pass_time(40, until=lambda: station.driver.following_bird)
    assert station.now - stopped[0] >= 15


@pytest.mark.parametrize("step", ["following", "returning"])
def test_the_map_card_shows_following_and_its_stop_ends_it(station, step):
    sits(station, math.inf if step == "following" else 15)
    seen: list[dict[str, Any]] = []
    tick = station.link._on_tick

    def ticking() -> None:
        tick()
        turned = "start" in station.link.log and not station.link.moving
        if seen or not turned or not station.driver.following_bird:
            return
        if station.driver.returning_from_bird != (step == "returning"):
            return
        seen.append(ptz_map_service.status(station.map))
        # What POST /api/v1/ptz-map/stop calls and then answers with.
        assert ptz_map_service.stop_drive(station.map) is None
        seen.append(ptz_map_service.status(station.map))

    station.link._on_tick = ticking
    station.pass_time(90, until=lambda: bool(seen))
    station.link._on_tick = tick
    ended(station)
    before, after = (status["drive"] for status in seen)
    texts = {"following": "Following a bird", "returning": "Driving home"}
    assert before["active"] and before["text"] == texts[step]
    assert seen[0]["follows_birds"]
    assert after["active"] and after["text"] == "Stopping…"
    done = ptz_map_service.status(station.map)["drive"]
    assert not done["active"] and done["text"] == "Stopped"

    sits(station)  # also a new bird waits until the user has looked
    moves, stopped = len(station.link.log), station.now
    station.pass_time(14)
    assert len(station.link.log) == moves and not station.driver.active
    assert station.pass_time(40, until=lambda: station.driver.following_bird)
    assert station.now - stopped >= 14


def test_after_a_guided_test_the_camera_goes_home_if_the_bird_left(station):
    station.watch = True
    begin(station)
    at_rest(station, 2, lambda: station.follower.pause_for_external("Guided test"))
    station.driver.wait(60)
    station.bird = None
    station.pass_time(60)
    assert not at_home(station), "not during the test"
    station.follower.resume_from_external()
    station.pass_time(60)
    assert at_home(station)


def test_the_overview_button_leaves_no_zoom_lock_behind(station):
    begin(station)

    at_rest(station, 2, lambda: station.follower.return_to_overview(by_user=True))
    station.driver.wait(60)
    ended(station)
    assert station.follower.status()["state"] == "overview" and at_home(station)
    assert not station.follower._zoom_in_locked_until_overview


@pytest.mark.parametrize("what", ["a stop", "a guided test", "the end", "the switch"])
def test_what_happens_between_the_decision_and_the_start_counts(station, what):
    start = station.driver.follow_bird
    late: list[float] = []

    def followed_late(*args: Any) -> str:
        if not late:
            late.append(station.now)
            ptz = station.active_camera()["ptz"]
            {
                "a stop": lambda: ptz_core.stop(CAMERA),
                "a guided test": lambda: station.follower.pause_for_external("Test"),
                "the end": station.map.stop,
                "the switch": lambda: station.storage.update_ptz_config(
                    CAMERA, {**ptz, "enabled": False}
                ),
            }[what]()
        return start(*args)

    station.driver.follow_bird = followed_late
    sits(station)
    station.pass_time(20, until=lambda: bool(late) and station.now > late[0] + 10)
    station.driver.wait(60)
    assert late and "start" not in station.link.log
    assert ptz_owner.holder(CAMERA) is None


def test_the_map_can_be_started_again_after_its_end(station):
    station.map.stop()
    station.map.start()
    begin(station)


def test_a_guided_test_or_setup_is_not_disturbed(station):
    lease = ptz_owner.acquire(CAMERA, ptz_owner.Owner.SETUP, "The guided test")
    sits(station)
    station.pass_time(30)
    assert station.link.log == []
    lease.release()
    assert station.pass_time(10, until=lambda: station.driver.following_bird)
    # and the other way round: it takes the camera from a bird
    taken: list[ptz_owner.Lease] = []
    at_rest(
        station,
        1,
        lambda: taken.append(
            ptz_owner.acquire(CAMERA, ptz_owner.Owner.SETUP, "The guided test")
        ),
    )
    station.driver.wait(60)
    assert taken and not taken[0].revoked and not station.link.moving
    taken[0].release()


def test_an_external_pause_lets_the_bird_go(station):
    begin(station)
    begun: list[int] = []

    def pause() -> None:
        begun.append(station.link.log.count("start"))
        station.follower.pause_for_external("Aim")

    at_rest(station, 1, pause)
    station.driver.wait(60)
    ended(station)
    assert [station.link.log.count("start")] == begun, "not even the way home"
    moves = len(station.link.log)
    station.pass_time(30)
    assert len(station.link.log) == moves
    station.follower.resume_from_external()


@pytest.mark.parametrize("switch", ["follow_with_map", "enabled"])
def test_switching_it_off_sends_the_camera_home_at_once(station, switch):
    begin(station)
    ptz = {**station.active_camera()["ptz"], switch: False}
    returning: list[float] = []
    tick = station.link._on_tick

    def ticking() -> None:
        tick()
        if off and not returning and station.driver.returning_from_bird:
            returning.append(station.now)

    off = at_rest(station, 2, lambda: station.storage.update_ptz_config(CAMERA, ptz))
    tick = station.link._on_tick
    station.link._on_tick = ticking
    station.driver.wait(60)
    ended(station)
    assert returning[0] - off[0] < 3, "it does not wait until the bird is lost"
    assert at_home(station)
    station.pass_time(10)
    assert bool(station.worker.commands) == (switch == "follow_with_map"), (
        "the bird is still there: now the usual way, if following is on at all"
    )


def test_the_end_of_the_app_leaves_the_camera_standing(station):
    begin(station)
    closing: list[threading.Thread] = []

    def close() -> None:
        lease = ptz_owner.holder(CAMERA)
        thread = threading.Thread(target=station.map.stop)
        thread.start()
        closing.append(thread)
        assert lease is not None and lease._revoked.wait(10.0)

    at_rest(station, 1, close)
    station.pass_time(60, until=lambda: bool(closing))
    closing[0].join(20)
    ended(station)


# --------------------------------------------------------------------- patrol
def add_place(
    station: FollowStation, spot=(-25.0, -12.0), interval_min=60, dwell_s=60
) -> None:
    status = station.map.status()["map"]
    x, y = station.map._map.view.to_fraction(*spot)
    station.map.save_place(
        status["id"],
        "Feeder",
        {"interval_min": interval_min, "window": None, "dwell_s": dwell_s},
        area=(x - 0.1, y - 0.1, x + 0.1, y + 0.1),
    )
    assert station.driver.wait(60)
    assert station.map.status()["drive"]["outcome"] == "saved"
    station.map.drive_home()
    assert station.driver.wait(60)


def test_a_patrol_yields_to_a_bird_and_goes_on_afterwards(station):
    add_place(station)
    station.map.set_patrol(True)
    station.watch = True
    place = (-25.0, -12.0)
    assert station.pass_time(400, until=lambda: station.driver.patrolling)
    # A bird comes while the camera looks around on the way to the place.
    took_over: list[float] = []
    noticed = threading.Event()
    tick = station.link._on_tick

    def ticking() -> None:
        tick()
        # The drive moves the clock in its own thread. Without a break the time the
        # test has to look can be over before the test runs.
        if took_over and threading.current_thread() is not threading.main_thread():
            noticed.wait(5)
            noticed.set()  # once is enough: a test that fails must not wait at every step
        near = angle_between(station.camera.true_pose()[:2], place) < 15
        if station.bird is None and near and station.driver.patrolling:
            sits(station, 40, where=(-20.0, -14.0))
        while station.map.follow._starting and station.driver.patrolling:
            threading.Event().wait(0.001)
        if station.driver.following_bird and not took_over:
            took_over.append(station.now)

    station.link._on_tick = ticking
    station.pass_time(300, until=lambda: bool(took_over))
    assert took_over

    def waiting_for() -> str | None:
        station.map._map.patroller.tick()  # the interrupted round may end just now
        patrol = station.map.status()["patrol"]
        return patrol["reason"] if patrol["state"] == "waiting" else None

    assert station.pass_time(5, until=lambda: waiting_for() == "following")
    noticed.set()
    if station.map.status()["places"][0]["reached"]:
        # Without close-ups the way may be one move, and then the bird came
        # during the stay. That visit counts, so only the next one can go on.
        make_due(station)
    assert station.pass_time(400, until=lambda: station.driver.patrolling)
    assert station.now - took_over[0] > 20, "following has its time first"
    station.driver.wait(60)
    ended(station)


def test_smeared_pictures_from_the_way_to_a_place_do_not_stop_a_patrol(station):
    add_place(station)
    station.map.set_patrol(True)
    station.watch = True
    station.detector = Detector(interval=0.2, false_alarms=())
    tick = station.link._on_tick

    def ticking() -> None:
        tick()
        if station.driver.turning and station.driver.patrolling:
            station.false_alarms = [0.0]

    station.link._on_tick = ticking
    assert station.pass_time(400, until=lambda: station.driver.patrolling)
    station.driver.wait(60)
    ended(station)
    assert station.map.status()["places"][0]["reached"] == 1


# ------------------------------------------------------------------- failures
def test_in_the_dark_birds_are_followed_the_usual_way(station, monkeypatch):
    from image_guided_ptz.drivers.simulated import SimWorld

    render = SimWorld.render
    monkeypatch.setattr(SimWorld, "render", lambda *a, **k: render(*a, **k) // 12)
    sits(station, 40)
    station.pass_time(40)
    assert "start" not in station.link.log
    moves = [c for _, c in station.worker.commands if c.action == "move"]
    assert moves
    assert station.map.follow._not_before > station.now + 300


def test_a_failed_way_home_uses_the_preset(station, monkeypatch):
    begin(station)
    assert station.pass_time(20, until=lambda: "start" in station.link.log)
    monkeypatch.setattr(
        station.driver._controller.runner, "go_home", lambda *_a, **_k: {"ok": False}
    )
    station.bird = None
    station.driver.wait(60)
    ended(station)
    station.pass_time(10)
    assert [c.action for _, c in station.worker.commands] == ["goto"]
    assert angle_between(station.camera.true_pose()[:2], HOME) < 2.5


def test_without_any_more_pictures_from_the_detector_the_camera_goes_home(station):
    begin(station)
    assert station.pass_time(20, until=lambda: "start" in station.link.log)
    station._detect = lambda _received: None
    station.driver.wait(60)
    ended(station)
    assert angle_between(station.camera.true_pose()[:2], HOME) < 2.0
    assert station.follower.status()["state"] == "overview"


def test_a_lost_connection_is_no_reason_to_stop_watching(station):
    begin(station)
    gone = at_rest(station, 1, lambda: setattr(station.link, "offline", True))
    station.driver.wait(60)
    assert gone
    assert ptz_owner.holder(CAMERA) is None
    assert station.map.follow._not_before > station.now
    station.link.offline = False
