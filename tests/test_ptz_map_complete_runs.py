"""Complete runs of the camera map with real picture matching, on easy scenes.

The other camera-map tests use exact pictures and cannot show that real matching
fits the app. These ask only what must always hold: every start of the motor gets
its Stop, the camera stays where the map has pictures, nothing crashes, "arrived"
is true for the simulator, and whatever does not work says why. How often it works
is a rate, and the package counts that (its ``tools/campaign.py``).
"""

from __future__ import annotations

import math
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import cv2
import pytest

pytest.importorskip("image_guided_ptz")

from core import ptz_core, ptz_owner
from core.ptz_map_drive import CLICK_WITHIN_DEG, WIDE_ZOOM, DriveRefused
from core.ptz_map_geometry import LENS_ZOOM_WITHIN_DEG, angle_between
from core.ptz_map_rig import load_package, open_measuring_controller
from tests.ptz_follow_sim import HEIGHT, WIDTH, Bird, FollowStation
from tests.ptz_map_sim import build_setup, sim_camera, sim_rig
from tests.test_ptz_map_contract import Station
from tests.test_ptz_map_drive import Follower, click, finish, true_error
from tests.test_ptz_map_patrol import PatrolStation, save

pytestmark = pytest.mark.real_pictures

CAMERA = 0
SEED = 3
# A steady motor with a tight gear: with the loose one of the other tests some
# pulses come close to looking like an end stop.
EASY = {
    "pan_limits": (-90.0, 90.0),
    "backlash_pan_deg": 0.25,
    "backlash_tilt_deg": 0.15,
    "speed_noise": 0.01,
    "coast_s": 0.04,
}
# How far off "arrived" may be for the simulator. The app promises 3 degrees.
NEVER_FURTHER_DEG = 3 * CLICK_WITHIN_DEG
PAST_THE_LIMIT = 2


class Watch:
    """Every start and Stop as the motor gets them, and where the camera looked."""

    def __init__(self, camera: Any) -> None:
        self.camera = camera
        self.starts = 0
        self.wrong: list[str] = []
        self.running = False
        self.bounds: tuple[float, float, float, float] | None = None
        start, stop = camera.start_motion, camera.stop_motion

        def start_motion(*args: Any, **kwargs: Any) -> Any:
            if self.running:
                self.wrong.append("a start before the Stop of the last one")
            self.running = True
            self.starts += 1
            return start(*args, **kwargs)

        def stop_motion(*args: Any, **kwargs: Any) -> None:
            stop(*args, **kwargs)
            self.running = False
            self._look()

        camera.start_motion, camera.stop_motion = start_motion, stop_motion

    def stay_on(self, keyframe_map: Any) -> None:
        pans = [k.pan for k in keyframe_map.keyframes]
        tilts = [k.tilt for k in keyframe_map.keyframes]
        wide, high = keyframe_map.hfov() / 2, keyframe_map.vfov() / 2
        self.bounds = (
            min(pans) - wide,
            max(pans) + wide,
            min(tilts) - high,
            max(tilts) + high,
        )

    def _look(self) -> None:
        if self.bounds is None:
            return
        pan, tilt, _ = self.camera.true_pose()
        left, right, low, high = self.bounds
        if not (left <= pan <= right and low <= tilt <= high):
            self.wrong.append(f"left the map: {pan:.1f}, {tilt:.1f}")

    def check(self) -> None:
        assert self.wrong == []
        assert not self.running, "the last start never got its Stop"
        assert self.starts > 0, "nothing moved: this run shows nothing"


@pytest.fixture
def camera_free():
    ptz_owner.reset_for_tests()
    yield
    ptz_owner.reset_for_tests()


def use(station: Station, setup: Any, monkeypatch) -> Watch:
    monkeypatch.setattr(ptz_core, "_get_cached_client", lambda _id: station.link)
    station.offer(setup)
    station.map.use_setup(CAMERA, "garden")
    ptz_core.add_motion_listener(station.map.note_command)
    watch = Watch(station.camera)
    watch.stay_on(station.map._map.controller.runner.m)
    return watch


def is_true(station: Station, drive: dict, target: tuple[float, float]) -> None:
    if drive["outcome"] == "arrived":
        assert true_error(station, target) <= NEVER_FURTHER_DEG, target
    else:
        assert drive["outcome"], "it did not arrive and does not say why"


def test_setup_and_first_drives(tmp_path, monkeypatch, camera_free):
    from image_guided_ptz.stages.setup import SetupConfig, run_setup

    settings = {**EASY, "start_tilt": 0.0}
    camera = sim_camera(SEED, **settings)
    watch = Watch(camera)
    folder = tmp_path / "made"
    result = run_setup(
        sim_rig(camera),
        SetupConfig(data_dir=folder, report_dir=tmp_path / "report", sim=True),
    )
    watch.check()
    verdict = result.get("verdict") or {}
    if verdict.get("result") != "PASS":
        assert verdict.get("reasons"), "the setup did not pass and does not say why"
        return

    station = Station(tmp_path / "app", SEED, **settings)
    station.live = True
    station.follower = Follower()
    watch = use(station, folder, monkeypatch)
    try:
        for target in ((25.0, -8.0), (-25.0, -15.0)):
            click(station, *target)
            is_true(station, finish(station), target)
    finally:
        station.map.stop()
    watch.check()


def test_a_patrol(tmp_path, monkeypatch, camera_free):
    from image_guided_ptz.stages import places as package_places

    setup = build_setup(tmp_path / "setup", SEED, **EASY)
    station = PatrolStation(tmp_path / "app", SEED, **EASY)

    class Today(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(station.wall(), tz)

    monkeypatch.setattr(package_places, "datetime", Today)
    monkeypatch.setattr(
        ptz_owner, "time", SimpleNamespace(monotonic=lambda: station.now)
    )
    monkeypatch.setattr("core.ptz_map_drive.close_ups_supported", lambda: False)
    watch = use(station, setup, monkeypatch)
    spots = {"left": (-18.0, -14.0), "right": (18.0, -14.0)}
    try:
        for name, spot in spots.items():
            try:
                outcome = save(station, name, spot, interval_min=30)
            except DriveRefused as refused:
                assert str(refused)
                continue
            assert outcome, "not saved and no reason"
            if outcome == "saved":
                assert true_error(station, spot) <= NEVER_FURTHER_DEG, name
        station.map.set_patrol(True)
        before = watch.starts
        station.pass_time(2 * 3600)
        places = station.places()
        assert not places or watch.starts > before, "the patrol visited nothing"
        for name, place in places.items():
            station.map.visit_place(place["id"])
            is_true(station, finish(station), spots[name])
    finally:
        station.map.stop()
    watch.check()


def test_following_a_bird(tmp_path, monkeypatch, camera_free):
    """A bird sits, walks a little, and flies away; then the camera goes home."""
    from image_guided_ptz.api import PlaceController

    assert hasattr(PlaceController, "expect_pose"), "needs a package that can follow"
    setup = build_setup(tmp_path / "setup", SEED, zoom_timing=True, **EASY)
    station = FollowStation(tmp_path / "app", setup, seed=SEED, **EASY)
    monkeypatch.setattr(
        ptz_owner, "time", SimpleNamespace(monotonic=lambda: station.now)
    )
    monkeypatch.setattr(ptz_core, "_get_cached_client", lambda _id: station.link)
    ptz_core.add_motion_listener(station.map.note_command)
    watch = Watch(station.camera)
    watch.stay_on(station.map._map.controller.runner.m)
    try:
        station.pass_time(10)
        came = station.now

        def where(t: float) -> tuple[float, float] | None:
            sits = t - came
            if sits > 60:
                return None
            return 12.0 + 0.1 * max(0.0, sits - 30), -12.0

        station.bird = Bird(where, 2.5)
        followed = station.pass_time(30, until=lambda: station.driver.following_bird)
        assert followed, "nobody followed the bird: this run shows nothing"
        station.pass_time(60 - (station.now - came))
        station.pass_time(120)
        assert station.driver.wait(60)
        drive = station.map.status()["drive"]
        assert not drive["active"] and not station.link.moving
        assert ptz_owner.holder(CAMERA) is None
        if drive["outcome"] in ("arrived", "home"):
            home = station.map._map.controller.runner.home_view().wide_pose
            assert true_error(station, home) <= NEVER_FURTHER_DEG
        else:
            assert drive["outcome"], "it did not come home and does not say why"
    finally:
        station.map.stop()
        ptz_core.remove_motion_listener(station.map.note_command)
    watch.check()


@pytest.mark.parametrize("seed", [5, 3])
def test_a_wide_view_is_wide_and_a_zoomed_one_zoomed(tmp_path, seed):
    """Wherever the camera was expected: the picture of the map that is matched may
    then be far away, and shows the same things smaller. Past the limit a wide view may
    take the careful drive for that, but this has to stay rare."""
    setup = build_setup(tmp_path / "setup", seed)
    api = load_package(tmp_path / "work")
    controller, measure = open_measuring_controller(api, setup)
    keyframes = {k.id: (k.pan, k.tilt) for k in controller.runner.m.keyframes}
    camera = sim_camera(seed)
    past_the_limit = []
    for zoom in (1.0, 1.2, 1.35, 1.5):
        seen = 0
        for pan in range(0, 41, 4):
            frame = camera.world.render(pan, -8.0, zoom)
            for near in (pan - 14.0, pan, pan + 14.0):
                found = measure(frame, (near, -8.0), True)
                if not found.get("success"):
                    continue
                seen += 1
                assert found["zoom"] == pytest.approx(zoom, rel=0.05), (pan, near)
                assert (found["zoom"] > WIDE_ZOOM) == (zoom > WIDE_ZOOM), (pan, near)
                direction = (found["pan"], found["tilt"])
                far = angle_between(direction, keyframes[found["keyframe"]])
                if far > LENS_ZOOM_WITHIN_DEG:
                    assert found["drive_zoom"] > max(zoom, WIDE_ZOOM), (pan, near, far)
                    past_the_limit.append((zoom, pan, near, round(far, 1)))
                else:
                    assert found["drive_zoom"] == found["zoom"], (pan, near, far)
        assert seen >= 20
    assert len(past_the_limit) <= PAST_THE_LIMIT, past_the_limit


def test_the_box_of_the_simulated_bird_is_where_the_picture_shows_it(
    tmp_path, camera_free
):
    """Else both ways steer by a bird that is not there."""
    setup = build_setup(tmp_path / "setup", 5)
    station = FollowStation(tmp_path / "app", setup)
    render = station.camera.world.render
    pose = station.camera.true_pose()
    for spot, zoom in [((8.0, -14.0), 1.0), ((-9.0, -5.0), 1.0), ((4.0, -10.0), 2.0)]:
        station.camera.pose_at = lambda _t, zoom=zoom: (*pose[:2], zoom)
        station.bird = Bird(lambda _t, spot=spot: spot, 2.0)
        x0, y0, x1, y1 = station.box_at(0.0)
        seen, close = render(*pose[:2], zoom), render(*spot, zoom)
        height, width = seen.shape[:2]
        patch = close[height // 2 - 20 : height // 2 + 20, width // 2 - 20 :][:, :40]
        match = cv2.matchTemplate(seen, patch, cv2.TM_CCOEFF_NORMED)
        (x, y) = cv2.minMaxLoc(match)[3]
        assert (x0 + x1) / 2 / WIDTH == pytest.approx((x + 20) / width, abs=0.015)
        assert (y0 + y1) / 2 / HEIGHT == pytest.approx((y + 20) / height, abs=0.025)
        focal = station.camera.params.focal_wide * zoom / width
        size = 2 * focal * math.tan(math.radians(2.0))
        assert (x1 - x0) / WIDTH == pytest.approx(size)
