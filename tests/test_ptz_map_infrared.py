"""The bright picture without colour that a camera shows by infrared light.

It is about pictures, so these tests compare them for real.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

pytest.importorskip("image_guided_ptz")

from core.ptz_map_waiting import lost_its_colour
from tests.ptz_map_sim import sim_camera
from tests.test_ptz_map_follow import make_station as make_station  # fixtures
from tests.test_ptz_map_follow import setup as setup
from tests.test_ptz_map_follow import sits
from tests.test_ptz_map_night import fails_at_night, morning
from tests.test_ptz_map_night import paint as paint
from tests.test_ptz_map_waiting import close as close
from tests.test_ptz_map_waiting import close_ups as close_ups
from tests.test_ptz_map_waiting import moves_of, restart
from tests.test_ptz_map_waiting import station as station
from tests.test_ptz_map_way_home import presets, turn

pytestmark = pytest.mark.real_pictures


def infrared(picture: np.ndarray) -> np.ndarray:
    """Bright, without colour, and nothing in it is found on the map."""
    grey = 235 - 0.6 * (picture.astype(float) @ [0.114, 0.587, 0.299])
    return np.repeat(np.clip(grey, 0, 255)[..., None], 3, axis=2)


def test_the_last_bird_before_an_infrared_night(close, paint):
    station = close.station
    station.map.drive_home()
    assert station.driver.wait(60)
    station.pass_time(20)
    pan, tilt, _ = station.camera.true_pose()
    sits(station, where=(pan + 1, tilt))
    assert station.pass_time(15, until=lambda: station.driver.following_bird)
    station.pass_time(12)
    paint(infrared)
    station.bird = None
    station.pass_time(1500)
    assert presets(station) == 0
    moves = moves_of(station)
    station.pass_time(1500)
    assert moves_of(station) == moves, "it rests all night"
    assert morning(close, paint) and presets(station) == 0


@pytest.mark.parametrize("where", ["there", "at home"])
def test_a_restart_with_an_infrared_picture_waits_for_the_day(close, paint, where):
    station = close.station
    if where == "there":
        station.map.drive_home()
        assert station.driver.wait(60)
        station.pass_time(5)
    paint(infrared)
    moves = moves_of(station)
    restart(station)
    station.pass_time(2000)
    assert moves_of(station) == moves and presets(station) == 0
    assert morning(close, paint) and presets(station) == 0
    if where == "there":
        assert moves_of(station) == moves


def like_by_day(picture: np.ndarray) -> np.ndarray:
    """Without colour as well, but it is found on the map."""
    grey = picture.astype(float) @ [0.114, 0.587, 0.299] * 0.8 + 30
    return np.repeat(np.clip(grey, 0, 255)[..., None], 3, axis=2)


@pytest.mark.parametrize("failure", ["missed", "unsteady"])
def test_a_way_home_that_fails_by_infrared_light_is_tried_twice(
    close, paint, monkeypatch, failure
):
    paint(like_by_day)
    fails_at_night(close, monkeypatch, failure, hours=3)
    assert morning(close, paint) and presets(close.station) == 0


def test_a_grey_picture_that_is_found_on_the_map_changes_nothing(close, paint):
    station = close.station
    paint(lambda p: np.repeat(p.mean(axis=2, keepdims=True), 3, axis=2))
    turn(station)
    assert close.comes(300) and presets(station) == 0


def test_a_black_and_white_camera_has_no_infrared_night(close, paint, monkeypatch):
    station = close.station
    read = cv2.imread
    monkeypatch.setattr(
        "core.ptz_map_core.cv2.imread",
        lambda *a: cv2.cvtColor(
            cv2.cvtColor(read(*a), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR
        ),
    )
    paint(infrared)
    assert not station.map._is_infrared()
    monkeypatch.undo()
    assert station.map._is_infrared()


@pytest.mark.parametrize("seed", range(6))
def test_fog_and_snow_are_no_night(seed):
    saved = sim_camera(seed).world.render(14.0, -14.0, 3.0)
    rng = np.random.default_rng(seed)
    assert not lost_its_colour(saved, saved)
    for contrast in (0.5, 0.2, 0.1, 0.05):
        fog = (saved * contrast + 200 * (1 - contrast)).astype(np.uint8)
        assert not lost_its_colour(saved, fog), contrast
    snow = np.where(rng.random(saved.shape[:2])[..., None] < 0.8, 235, saved)
    assert not lost_its_colour(saved, snow.astype(np.uint8))
    for noise in (0, 5, 15):
        grey = saved.mean(axis=2) + rng.normal(0, noise, saved.shape[:2])
        night = np.repeat(np.clip(grey, 0, 255)[..., None], 3, axis=2)
        assert lost_its_colour(saved, night.astype(np.uint8))
        assert not lost_its_colour(night.astype(np.uint8), night.astype(np.uint8))
