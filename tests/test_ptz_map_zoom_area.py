"""A rectangle drawn on the map zooms in without saving a place, as far as the zoom of
the setup was measured."""

from __future__ import annotations

import math

import pytest
import yaml

pytest.importorskip("image_guided_ptz")

from core import ptz_core
from core.ptz_map_drive import WIDE_ZOOM, DriveRefused
from core.ptz_map_geometry import points_in_view
from tests.ptz_map_sim import build_setup
from tests.test_ptz_map_drive import (  # noqa: F401 - fixtures
    CAMERA,
    finish,
    make_station,
    stops_follow_starts,
    true_error,
)

MEASURED = 3.72
SPOT = (20.0, -14.0)


@pytest.fixture(scope="module", autouse=True)
def close_ups():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("core.ptz_map_drive.close_ups_supported", lambda: True)
        patch.setattr("core.ptz_map_places.close_ups_supported", lambda: True)
        yield


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """As older setups are: the one drive to the end stop gave up at 1.8x, but the zoom
    was then measured level by level up to 3.7x."""
    folder = build_setup(tmp_path_factory.mktemp("zoom") / "setup", 5)
    path = folder / "calibration.yaml"
    calibration = yaml.safe_load(path.read_text())
    calibration["zoom"]["zoom_max"] = 1.81
    calibration["notes"]["zoom_table"] = {"complete": True, "valid_up_to": MEASURED}
    path.write_text(yaml.safe_dump(calibration))
    return folder


@pytest.fixture
def station(setup, make_station):  # noqa: F811
    made = make_station(5, setup)
    made.run(5)
    return made


def area_at(station, spot, zoom: float) -> tuple[float, float, float, float]:
    """A rectangle around ``spot`` that fits into the frame at this zoom."""
    view = station.map._map.view
    x, y = view.to_fraction(*spot)
    half = math.degrees(math.atan(view.width / 2 / view.focal_wide_px / zoom))
    dx = half * view.overview.px_per_deg / view.overview.width
    dx /= math.cos(math.radians(spot[1]))
    dy = dx * view.overview.width / view.overview.height * 0.4
    return x - dx, y - dy, x + dx, y + dy


def off_centre(station, zoom: float) -> float:
    """An eighth of the picture. The map itself is a degree off at some spots."""
    return station.camera.params.hfov_wide_deg / zoom / 8


def draw(station, area) -> dict:
    station.map.zoom_to(station.map.status()["map"]["id"], area)
    return finish(station)


def test_the_zoom_goes_as_far_as_it_was_measured(station):
    assert station.map._map.controller.runner.zoom_max == pytest.approx(MEASURED)


@pytest.mark.parametrize("zoom", [1.6, 2.5, 3.5, 9.0])
def test_a_small_rectangle_fills_the_picture(station, zoom):
    wanted = min(zoom, MEASURED)
    drive = draw(station, area_at(station, SPOT, zoom))
    assert (drive["kind"], drive["outcome"]) == ("spot", "arrived")
    truth = station.camera.true_pose()
    # A close-up may show up to 12 % more than was drawn, never less.
    assert wanted / 1.13 <= truth[2] <= wanted * 1.03
    assert true_error(station, SPOT) <= off_centre(station, truth[2])
    position = station.map.status()["position"]
    assert position["state"] == "known"
    assert position["zoom"] == pytest.approx(truth[2], rel=0.03)
    assert station.map.status()["places"] == []
    assert stops_follow_starts(station.link.log)
    moves = len(station.link.log)
    station.run(60)
    assert len(station.link.log) == moves, "it stays there"


def test_the_next_drive_starts_from_the_close_up(station):
    assert draw(station, area_at(station, SPOT, 3.0))["outcome"] == "arrived"
    assert draw(station, area_at(station, (-20.0, -10.0), 2.0))["outcome"] == "arrived"
    zoom = station.camera.true_pose()[2]
    assert true_error(station, (-20.0, -10.0)) <= off_centre(station, zoom)
    station.map.drive_home()
    assert finish(station)["outcome"] == "home"
    assert station.camera.true_pose()[2] < WIDE_ZOOM


@pytest.mark.parametrize("why", ["large", "unproven"])
def test_without_a_close_up_it_is_a_click_on_the_middle(station, monkeypatch, why):
    zoom = 1.0 if why == "large" else 3.0
    if why == "unproven":
        monkeypatch.setattr("core.ptz_map_drive.close_ups_supported", lambda: False)
    assert draw(station, area_at(station, SPOT, zoom))["outcome"] == "arrived"
    assert station.camera.true_pose()[2] < WIDE_ZOOM
    assert true_error(station, SPOT) <= 3.5


def test_the_drawn_way_round_does_not_matter_and_outside_is_refused(station):
    x0, y0, x1, y1 = area_at(station, SPOT, 2.5)
    assert draw(station, (x1, y1, x0, y0))["outcome"] == "arrived"
    pan, tilt = SPOT
    view = station.map._map.view
    assert points_in_view(view, station.camera.true_pose(), [pan], [tilt]).all()
    with pytest.raises(DriveRefused, match="map_changed"):
        station.map.zoom_to("another", (x0, y0, x1, y1))
    with pytest.raises(DriveRefused, match="outside"):
        station.map.zoom_to(station.map.status()["map"]["id"], (0, 0, 0.001, 0.001))


@pytest.mark.parametrize("zoomed", [False, True])
def test_stop_ends_it_at_once(station, zoomed):
    stopped: list[int] = []

    def on_sleep(moving: bool) -> None:
        if stopped or not moving:
            return
        if not zoomed or station.camera.true_pose()[2] > 1.3:
            ptz_core.stop(CAMERA)
            stopped.append(len(station.link.log))

    station.link.on_sleep = on_sleep
    assert draw(station, area_at(station, SPOT, 3.0))["outcome"] == "stopped"
    starts = [entry for entry in station.link.log[stopped[0] :] if "start" in entry]
    assert starts == []


def test_a_close_up_that_cannot_be_measured_says_so(station, monkeypatch):
    from image_guided_ptz.stages.places import PlaceError

    def fails(*_args, **_kwargs):
        raise PlaceError("the zoom could not be measured in the image; place not saved")

    controller = station.map._map.driver._ready_controller()
    monkeypatch.setattr(controller, "add_place_from_overview", fails)
    assert draw(station, area_at(station, SPOT, 3.0))["outcome"] == "not_zoomed"


def test_a_direction_that_was_not_confirmed_is_not_called_known(station, monkeypatch):
    controller = station.map._map.driver._ready_controller()
    create = controller.add_place_from_overview

    def unconfirmed(*args, **kwargs):
        return {**create(*args, **kwargs), "wide_localization": {"success": False}}

    monkeypatch.setattr(controller, "add_place_from_overview", unconfirmed)
    ended = []
    end_drive = station.map._map.tracker.end_drive
    monkeypatch.setattr(
        station.map._map.tracker,
        "end_drive",
        lambda pose, **kwargs: ended.append(pose) or end_drive(pose, **kwargs),
    )
    assert draw(station, area_at(station, SPOT, 3.0))["outcome"] == "arrived"
    assert ended == [None]
