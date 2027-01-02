"""The app starts again while the camera follows a bird, zoomed in: nothing it knew
is left, and the camera still looks at the bird."""

from __future__ import annotations

import pytest
import yaml

pytest.importorskip("image_guided_ptz")

from core import ptz_core, ptz_owner
from core.ptz_map_core import PtzMap
from core.ptz_tracking_core import AutoPtzController
from tests.ptz_follow_sim import Bird, FollowStation
from tests.ptz_map_sim import build_setup
from tests.test_ptz_map_follow import make_station as make_station  # fixtures
from tests.test_ptz_map_follow import setup as setup
from tests.test_ptz_map_waiting import Waiting, needs_following
from tests.test_ptz_map_waiting import close_ups as close_ups
from tests.test_ptz_map_way_home import change, presets

# One search of the whole map on a NAS.
SEARCH_SEC = 15.0


@pytest.fixture(scope="module")
def measured_zoom(tmp_path_factory):
    """A map whose zoom was measured up to 3.72, as the package writes it."""
    folder = build_setup(tmp_path_factory.mktemp("zoom") / "setup", 5, zoom_timing=True)
    path = folder / "calibration.yaml"
    calibration = yaml.safe_load(path.read_text())
    calibration["zoom"]["zoom_max"] = 1.81
    calibration["notes"]["zoom_table"] = {"complete": True, "valid_up_to": 3.72}
    path.write_text(yaml.safe_dump(calibration))
    return folder


def start_anew(station: FollowStation, monkeypatch, *, pictures_after: float) -> None:
    """A new process: new objects, and only the files are the same."""
    station.map.stop()
    station.pending.clear()
    ptz_owner.reset_for_tests()
    started = station.now
    station.map = PtzMap(
        frame_provider=lambda: (
            station.sample() if station.now >= started + pictures_after else None
        ),
        detector_active=lambda: True,
        following=station.is_following,
        camera_provider=station.active_camera,
        storage_provider=lambda: station.storage,
        paths_provider=lambda: station.paths,
        connect=station.connect,
        clock=lambda: station.now,
        follower=lambda: station.follower,
        camera_link=station.link.camera_link,
    )
    station.follower = AutoPtzController(
        camera_provider=station.active_camera,
        command_runner=station.worker.put,
        clock=lambda: station.now,
        worker_enabled=False,
    )
    station.follower.use_map(station.map.follow)
    ptz_core.add_motion_listener(station.map.note_command)
    # In the order of ``DetectionManager.start``; the test is the map's thread.
    station.map._map_awaited = True
    station.map._stop_from_last_run()
    station.follower.return_to_overview(allow_disabled=True)
    station.next_watch = station.now + 1.0
    station.map.run_once()

    tracker = station.map._map.tracker
    measure = tracker._measure

    def slowly(frame, near, confirms):
        station.link.sleep(1.0 if confirms else SEARCH_SEC)
        return measure(frame, near, confirms)

    monkeypatch.setattr(tracker, "_measure", slowly)


@pytest.mark.parametrize("pictures_after", [8.0, 60.0], ids=["soon", "late"])
@pytest.mark.parametrize("auto", [True, False], ids=["auto", "off"])
@pytest.mark.parametrize("bird", ["gone", "stays"])
def test_it_returns_to_the_waiting_place_by_itself(
    make_station, measured_zoom, monkeypatch, bird, auto, pictures_after
):
    needs_following()
    station = make_station(measured_zoom, watch=True)
    station.pass_time(20)
    station.worker.home = (30.0, -20.0)  # the preset is somewhere else
    waiting = Waiting(station, 1.9)
    station.map.drive_home()
    assert station.driver.wait(60)
    station.pass_time(20)
    pan, tilt, _ = station.camera.true_pose()
    station.bird = Bird(lambda _t: (pan + 3, tilt + 1), 0.9)
    assert station.pass_time(
        180,
        until=lambda: (
            station.driver.following_bird and station.camera.true_pose()[2] >= 3
        ),
    )
    change(station, enabled=auto)
    if bird == "gone":
        station.bird = None

    start_anew(station, monkeypatch, pictures_after=pictures_after)
    assert station.camera.true_pose()[2] >= 3, "it still looks at the bird"
    assert waiting.comes(240)
    assert presets(station) == 0
    station.pass_time(600)
    if bird == "stays" and auto:  # followed again from there, and left after a while
        assert waiting.comes(120)
    assert waiting.there() and presets(station) == 0
