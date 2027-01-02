"""A bird takes the camera while a drive zooms in: what the package is told about the
zoom it starts from. It sizes its moves by it."""

from __future__ import annotations

import threading
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("image_guided_ptz")

from core.ptz_map_drive import WIDE_ZOOM, Grip, LeasedClient
from tests.ptz_follow_sim import Detector, FollowStation
from tests.test_ptz_map_follow import make_station as make_station  # a fixture
from tests.test_ptz_map_follow import needs_following, sits
from tests.test_ptz_map_follow import setup as setup  # a fixture

SPOT = (-20.0, -14.0)
# A fast computer sees the bird twice in the short rest between two zoom steps.
FAST = Detector(interval=0.3, analysis=0.1, stream_delay=0.1, misses=0.0)


def add_close_up(station: FollowStation) -> float:
    x, y = station.map._map.view.to_fraction(*SPOT)
    station.map.save_place(
        station.map.status()["map"]["id"],
        "Close",
        {"interval_min": 60, "window": None, "dwell_s": 60},
        area=(x - 0.05, y - 0.05, x + 0.05, y + 0.05),
    )
    assert station.driver.wait(60)
    assert station.map.status()["drive"]["outcome"] == "saved"
    station.map.drive_home()
    assert station.driver.wait(60)
    return station.map.status()["places"][0]["zoom"]


def test_a_bird_that_ends_a_patrol_while_it_zooms_in(make_station, monkeypatch):
    needs_following()
    station = make_station(watch=True, detector=FAST)
    assert add_close_up(station) > 1.8
    controller = station.driver._ready_controller()
    told: list[tuple[float | None, float]] = []
    follow = controller.follow

    def began(*args: Any, **kwargs: Any) -> Any:
        if not told:
            known = controller.runner.last_pose or {}
            told.append((known.get("zoom"), station.camera.true_pose()[2]))
        return follow(*args, **kwargs)

    monkeypatch.setattr(controller, "follow", began)
    tick = station.link._on_tick

    def ticking() -> None:
        tick()
        zoomed = station.camera.true_pose()[2] > 1.4
        if station.bird is None and zoomed and station.driver.patrolling:
            sits(station, where=SPOT)
        while station.map.follow._starting and station.driver.patrolling:
            threading.Event().wait(0.001)

    station.link._on_tick = ticking
    station.map.set_patrol(True)
    assert station.pass_time(600, until=lambda: bool(told))
    zoom, truth = told[0]
    assert truth > WIDE_ZOOM, "it began at the widest view: this run shows nothing"
    assert zoom is None or zoom == pytest.approx(truth, rel=0.1)


@pytest.mark.parametrize("inverted", [False, True])
def test_a_motor_that_zooms_the_other_way_is_understood(inverted):
    seen: list[bool] = []
    grip = Grip(lambda: 0.0, on_start=seen.append)
    grip.take(
        SimpleNamespace(
            revoked=False, begin_motion=lambda: None, check=lambda: None, moving=False
        )
    )
    camera = SimpleNamespace(start_continuous=lambda **_velocity: None)
    client = LeasedClient(camera, grip, nullcontext, inverted)
    for zoom in (1.0, -1.0, 0.0):
        client.start_continuous(pan=0.0, tilt=0.0, zoom=zoom)
    assert seen == [not inverted, inverted, False]
