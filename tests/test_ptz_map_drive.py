"""Click on the map: the simulated camera goes there, stops at once, or says why not."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from contextlib import contextmanager

import pytest

pytest.importorskip("image_guided_ptz")

from core import ptz_core, ptz_owner
from core.ptz_map_drive import CLICK_WITHIN_DEG, DriveRefused, Grip, LeasedClient
from core.ptz_map_geometry import angle_between
from tests.ptz_map_sim import build_setup, sim_params
from tests.test_ptz_map_contract import Station
from tests.test_ptz_stop_keeper import wait_until

CAMERA = 0
FAR = (38.0, -25.0)


@pytest.fixture(scope="module", params=(5, 3), ids=lambda seed: f"scene{seed}")
def scene(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("drive")
    os.environ.setdefault("IMAGE_GUIDED_PTZ_HOME", str(root / "home"))
    return request.param, build_setup(root / "setup", request.param)


class Follower:
    """Notes how following is paused and told about the drive."""

    def __init__(self) -> None:
        self.reason = ""
        self.calls: list[str] = []

    def pause_for_external(self, reason: str) -> bool:
        if self.reason and self.reason != reason:
            raise RuntimeError(f"paused by {self.reason}")
        self.reason = reason
        self.calls.append("pause")
        return True

    def resume_from_external(self) -> bool:
        self.reason = ""
        self.calls.append("resume")
        return True

    def notify_manual_drive(self) -> None:
        self.calls.append("manual view")


@pytest.fixture
def make_station(tmp_path, monkeypatch):
    ptz_owner.reset_for_tests()
    stations = []

    def make(seed: int, setup, **options) -> Station:
        station = Station(tmp_path, seed, **options)
        station.offer(setup)
        station.map.use_setup(CAMERA, "garden")
        station.live = True
        station.follower = Follower()
        monkeypatch.setattr(ptz_core, "_get_cached_client", lambda _id: station.link)
        ptz_core.add_motion_listener(station.map.note_command)
        stations.append(station)
        return station

    yield make
    for station in stations:
        station.map.stop()
    ptz_owner.reset_for_tests()


@pytest.fixture
def station(scene, make_station) -> Station:
    return make_station(*scene)


def click(station: Station, pan: float, tilt: float) -> str:
    status = station.map.status()["map"]
    x, y = station.map._map.view.overview.pixel(pan, tilt)
    return station.map.drive_to(status["id"], x / status["width"], y / status["height"])


def finish(station: Station) -> dict:
    assert station.map._map.driver.wait(60.0)
    drive = station.map.status()["drive"]
    assert not drive["active"]
    assert not station.link.moving, "the motor must stand still after a drive"
    assert ptz_owner.holder(CAMERA) is None
    return drive


def true_error(station: Station, target: tuple[float, float]) -> float:
    return angle_between(station.camera.true_pose()[:2], target)


def stops_follow_starts(log: list[str]) -> bool:
    return all(
        following == "stop"
        for entry, following in zip(log, [*log[1:], "nothing"], strict=True)
        if entry.endswith("start")
    )


def test_clicks_across_the_map_end_at_the_spot(station):
    targets = [(0, -8), (30, -5), (-38, -20), FAR, (55, -3), (-60, -10), (10, -38)]
    for target in targets:
        click(station, *target)
        drive = finish(station)
        assert drive["outcome"] == "arrived", target
        # By the picture; the map itself is up to 0.5 degrees off.
        assert true_error(station, target) <= CLICK_WITHIN_DEG + 0.5, target
        position = station.map.status()["position"]
        assert position["state"] == "known", "no second measurement is needed"
        shown = (position["pan"], position["tilt"])
        assert angle_between(shown, target) <= CLICK_WITHIN_DEG
    assert stops_follow_starts(station.link.log)
    station.run(5)
    assert station.map.status()["position"]["state"] == "known"
    assert station.follower.reason == ""
    assert station.follower.calls[-3:] == ["pause", "resume", "manual view"]


def test_turning_is_known_during_a_drive_and_just_after(station):
    seen = []
    assert not station.map.turning_camera()
    station.link.on_sleep = lambda moving: (
        moving and seen.append(station.map.turning_camera())
    )
    click(station, *FAR)
    finish(station)
    assert seen and all(seen)
    station.run(3)
    assert not station.map.turning_camera()


def test_arrows_and_following_do_not_count_as_turning(station):
    station.run(5)
    ptz_core.continuous_move(CAMERA, pan=1.0, duration_ms=200)
    assert not station.map.turning_camera()


def test_both_controllers_share_one_map_in_memory(station):
    click(station, *FAR)
    finish(station)
    loaded = station.map._map
    assert loaded.driver._controller.runner.m is loaded.controller.runner.m


def test_home_returns_to_the_home_view(station):
    click(station, *FAR)
    finish(station)
    station.map.drive_home()
    assert finish(station)["outcome"] == "home"
    assert station.map.status()["position"]["state"] == "known"
    home = station.map._map.controller.runner.home_view().wide_pose
    assert true_error(station, home) <= 2.0


@pytest.mark.parametrize("axis", ["pan", "tilt"])
def test_camera_that_turns_the_other_way_arrives(scene, make_station, axis, tmp_path):
    """Mounted upside down, for example: the setup noted it in ``rig.json``."""
    seed, setup = scene
    noted = tmp_path / "noted"
    shutil.copytree(setup, noted)
    (noted / "rig.json").write_text(json.dumps({f"invert_{axis}": True}))
    station = make_station(seed, noted)
    start = station.link.start_continuous

    def reversed_start(**velocity: float) -> None:
        start(**{**velocity, axis: -velocity[axis]})

    station.link.start_continuous = reversed_start
    click(station, 25, -20)
    assert finish(station)["outcome"] == "arrived"
    assert true_error(station, (25, -20)) <= CLICK_WITHIN_DEG + 0.5


def test_spot_beyond_the_turning_range_is_not_called_arrived(station):
    click(station, 0, 6)
    outcome = finish(station)["outcome"]
    assert outcome in {"short", "low_detail"}


def test_click_outside_the_picture_changes_nothing(station):
    map_id = station.map.status()["map"]["id"]
    lease = ptz_owner.acquire(CAMERA, ptz_owner.Owner.PATROL, "Patrol")
    for x, y in ((0.001, 0.999), (-0.1, 0.5), (0.5, 1.2), (float("nan"), 0.5)):
        with pytest.raises(DriveRefused, match="outside"):
            station.map.drive_to(map_id, x, y)
    with pytest.raises(DriveRefused, match="map_changed"):
        station.map.drive_to("0" * 16, 0.5, 0.5)
    assert not lease.revoked and station.link.log == []


def test_plain_wall_ends_with_a_clear_failure(make_station, tmp_path):
    from image_guided_ptz.drivers.simulated import SimWorld

    world = SimWorld(sim_params(5, blind_pan_sector=(12.0, 130.0)))
    setup = build_setup(tmp_path / "wall", 5, world=world)
    station = make_station(5, setup, world=world)
    try:
        click(station, 60, -10)
    except DriveRefused as exc:
        assert exc.code == "outside"
        return
    drive = finish(station)
    if drive["outcome"] == "arrived":
        assert true_error(station, (60, -10)) <= 2.0
    else:
        reasons = {"low_detail", "short", "unsteady", "unconfirmed"}
        assert drive["outcome"] in reasons
    assert stops_follow_starts(station.link.log)


@pytest.mark.parametrize("moment", ["during a pulse", "between pulses"])
@pytest.mark.parametrize("count", [1, 2])
def test_stop_button(station, moment, count):
    seen = []
    station.run(5)

    def on_sleep(moving: bool) -> None:
        if moving is (moment == "during a pulse") and station.link.log:
            seen.append(1)
            if len(seen) == count:
                ptz_core.stop(CAMERA)
                station.link.log.append("STOPPED")

    station.link.on_sleep = on_sleep
    click(station, *FAR)
    assert finish(station)["outcome"] == "stopped"
    log = station.link.log
    assert "start" not in log[log.index("STOPPED") :]
    assert log[log.index("STOPPED") - 1] == "stop"
    assert station.map.status()["position"]["state"] == "estimated"
    station.link.on_sleep = None
    station.run(40)
    assert station.map.status()["position"]["state"] == "known"


def test_stop_while_zooming_out_leaves_the_zoom_where_it_is(station):
    station.camera.state.ln_zoom = 1.0  # about 2.7x

    def on_sleep(moving: bool) -> None:
        if not moving or "STOPPED" in station.link.log:
            return
        # Pressed in the middle of the pulse: package 0.4.0 zooms out in long pulses
        # without a look between them, and the next chance would be a pulse later.
        for _ in range(40):
            if station.camera.true_pose()[2] < 2.4:
                ptz_core.stop(CAMERA)
                station.link.log.append("STOPPED")
                return
            station.camera.clock.sleep(0.02)

    station.link.on_sleep = on_sleep
    click(station, *FAR)
    assert finish(station)["outcome"] == "stopped"
    log = station.link.log
    assert "start" not in log[log.index("STOPPED") :]
    assert station.camera.true_pose()[2] > 1.5


def test_arrow_during_a_drive_takes_over(station):
    done = threading.Event()

    def press() -> None:
        ptz_core.continuous_move(CAMERA, pan=-1.0, duration_ms=200)
        done.set()

    def on_sleep(moving: bool) -> None:
        if moving and station.link.log.count("start") == 3 and not arrow.is_alive():
            if not done.is_set():
                arrow.start()
                holder = ptz_owner.holder(CAMERA)
                assert holder is None or holder.wait(2.0)

    arrow = threading.Thread(target=press)
    station.link.on_sleep = on_sleep
    click(station, *FAR)
    assert finish(station)["outcome"] == "stopped"
    arrow.join(5.0)
    log = station.link.log
    assert log.count("start") == 3, "the drive did not go on after the arrow"
    assert log.index("user start") == max(
        i for i, entry in enumerate(log) if entry.endswith("start")
    )
    assert stops_follow_starts(log)


def test_second_click_replaces_the_first(station):
    second = []
    again = threading.Thread(target=lambda: second.append(click(station, -20, -10)))

    def on_sleep(moving: bool) -> None:
        if moving and station.link.log.count("start") == 2 and not again.ident:
            lease = ptz_owner.holder(CAMERA)
            again.start()
            assert lease.wait(2.0)

    station.link.on_sleep = on_sleep
    first = click(station, *FAR)
    while not again.ident:
        time.sleep(0.01)
    again.join(20.0)
    drive = finish(station)
    assert drive["id"] == second[0] != first
    assert drive["outcome"] == "arrived"
    assert true_error(station, (-20, -10)) <= 2.0
    assert station.follower.reason == ""


def test_offline_camera_is_reported_and_the_next_click_works(station):
    station.link.offline = True
    click(station, *FAR)
    assert finish(station)["outcome"] == "camera_error"
    station.link.offline = False
    click(station, 20, -10)
    assert finish(station)["outcome"] == "arrived"


def test_lost_stop_is_repeated_until_the_camera_confirms(station, monkeypatch):
    monkeypatch.setattr("core.ptz_stop_keeper.RETRY_SEC", 0.01)

    def on_sleep(moving: bool) -> None:
        if moving and station.link.log.count("start") == 2:
            station.link.on_sleep = None
            station.link.lost_stops = 4  # one more than the package tries

    station.link.on_sleep = on_sleep
    click(station, *FAR)
    assert finish(station)["outcome"] == "camera_error"
    assert station.link.log[-1] == "stop"


def test_connection_gone_for_long_still_ends_with_a_stop(station, monkeypatch):
    """The camera keeps turning until it hears a Stop, minutes later perhaps."""
    monkeypatch.setattr("core.ptz_stop_keeper.RETRY_SEC", 0.01)
    monkeypatch.setattr("core.ptz_map_drive.STOP_WAIT_SEC", 0.1)
    monkeypatch.setattr("core.ptz_owner.HANDOVER_TIMEOUT_SEC", 0.1)
    marker = station.map._drive_marker(station.map._map.camera_key)

    def on_sleep(moving: bool) -> None:
        if moving:
            station.link.on_sleep = None
            station.link.offline = True

    station.link.on_sleep = on_sleep
    click(station, *FAR)
    assert station.map._map.driver.wait(60.0)
    assert station.map.status()["drive"]["outcome"] == "camera_error"
    assert station.link.moving, "a lost connection does not stop this camera"
    before = station.camera.true_pose()[0]
    station.camera.clock.sleep(3.0)
    assert station.camera.true_pose()[0] != before, "still turning"
    station.run(3)
    assert marker.exists() and station.link.log == ["stop", "start"]
    with pytest.raises(DriveRefused):
        click(station, 20, -10)  # nobody moves a camera that is not known to stand

    station.link.offline = False
    assert wait_until(lambda: not station.link.moving)
    station.camera.clock.sleep(1.0)
    stands = station.camera.true_pose()
    station.camera.clock.sleep(5.0)
    assert station.camera.true_pose() == stands
    station.run(2)
    assert station.link.log == ["stop", "start", "stop"] and not marker.exists()
    click(station, 20, -10)
    assert finish(station)["outcome"] == "arrived"


@pytest.mark.parametrize("who", ["arrows", "following"])
def test_arrow_and_following_moves_get_their_lost_stop_too(station, monkeypatch, who):
    monkeypatch.setattr("core.ptz_stop_keeper.RETRY_SEC", 0.01)
    real_sleep = station.camera.clock.sleep

    def cut(seconds: float) -> None:
        real_sleep(seconds)
        if seconds == 0.5:
            station.link.offline = True

    monkeypatch.setattr(station.camera.clock, "sleep", cut)
    owner = ptz_owner.Owner.USER if who == "arrows" else ptz_owner.Owner.FOLLOW
    with ptz_owner.acting_as(owner), pytest.raises(ConnectionError):
        ptz_core.continuous_move(0, pan=1.0, duration_ms=500)
    assert station.link.log == ["user start"]
    time.sleep(0.1)
    assert station.link.moving
    station.link.offline = False
    assert wait_until(lambda: not station.link.moving)
    time.sleep(0.1)
    assert station.link.log == ["user start", "stop"], "one Stop, then silence"


def test_restart_during_a_drive_sends_one_stop(station, monkeypatch):
    monkeypatch.setattr("core.ptz_stop_keeper.RETRY_SEC", 0.01)
    current = station.map._map
    marker = station.map._drive_marker(current.camera_key)
    click(station, 20, -10)
    finish(station)
    assert not marker.exists()
    marker.touch()
    station.link.log.clear()
    station.link.offline = True
    station.run(1)
    assert marker.exists(), "tried again while the camera does not answer"
    station.link.offline = False
    station.run(3)
    assert station.link.log == ["stop"] and not marker.exists()


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_package_exits_never_end_the_worker_silently(station, error):
    driver = station.map._map.driver

    def leave(_controller, _before):
        raise error

    driver._start("home", leave)
    assert finish(station)["outcome"] in {"stopped", "failed"}
    station.map.drive_home()
    assert finish(station)["outcome"] == "home"


def test_guided_test_keeps_the_camera(station):
    station.follower.reason = "empirical probe"
    with pytest.raises(DriveRefused, match="empirical probe"):
        station.map.drive_home()
    assert ptz_owner.holder(CAMERA) is None
    station.follower.reason = ""
    setup = ptz_owner.acquire(CAMERA, ptz_owner.Owner.SETUP, "Setup")
    with pytest.raises(DriveRefused, match="Setup is using"):
        click(station, *FAR)
    assert not setup.revoked and station.link.log == []


def test_phases_follow_the_calls_to_the_camera(station):
    phases = []

    def on_sleep(moving: bool) -> None:
        phases.append((moving, station.map.status()["drive"]["phase"]))
        station.now += 0 if moving else 4

    station.link.on_sleep = on_sleep
    click(station, *FAR)
    finish(station)
    assert phases[0] == (False, "finding")
    assert all(phase == "moving" for moving, phase in phases if moving)
    assert (False, "checking") in phases


def test_click_place_is_marked_as_not_patrolled(station):
    click(station, 20, -4)  # above the map's own views: a careful drive
    finish(station)
    places = station.map._map.controller.list_places()
    assert [(p["slug"], p["interval_s"]) for p in places] == [("wmb-map-target", None)]


@pytest.mark.parametrize("stopped", [True, False])
def test_stop_wins_while_a_start_waits_for_the_camera(stopped):
    """Another request holds the camera when the user presses Stop."""
    sent: list[str] = []
    waiting = threading.Event()
    lock = threading.Lock()

    class Camera:
        def start_continuous(self, **_velocity) -> None:
            sent.append("start")

    @contextmanager
    def request_lock():
        waiting.set()
        with lock:
            yield

    ptz_owner.reset_for_tests()
    lease = ptz_owner.acquire(CAMERA, ptz_owner.Owner.USER, "Map")
    grip = Grip(time.monotonic)
    grip.take(lease)
    errors: list[BaseException] = []

    def start() -> None:
        try:
            LeasedClient(Camera(), grip, request_lock).start_continuous(pan=1.0)
        except BaseException as exc:  # noqa: BLE001 - checked below
            errors.append(exc)

    with lock:
        job = threading.Thread(target=start)
        job.start()
        assert waiting.wait(5)
        if stopped:
            ptz_owner.prepare_stop(CAMERA)
    job.join(5)
    assert sent == ([] if stopped else ["start"])
    assert bool(errors) is stopped
    ptz_owner.reset_for_tests()
