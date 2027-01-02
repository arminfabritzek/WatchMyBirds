"""With a waiting place chosen, a return that is due at night waits for light."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

pytest.importorskip("image_guided_ptz")

from core import ptz_core
from core.ptz_map_follow import INFRARED_MAX_SEC, RETRY_DARK_SEC, MapFollow
from tests.ptz_follow_sim import FollowStation
from tests.test_ptz_map_follow import make_station as make_station  # fixtures
from tests.test_ptz_map_follow import setup as setup
from tests.test_ptz_map_follow import sits
from tests.test_ptz_map_waiting import (
    CAMERA,
    Waiting,
    choose,
    going,
    moves_of,
    on_the_way,
)
from tests.test_ptz_map_waiting import close as close
from tests.test_ptz_map_waiting import close_ups as close_ups
from tests.test_ptz_map_waiting import station as station
from tests.test_ptz_map_way_home import change, comes_home, presets, turn

Paint = Callable[[Callable[[np.ndarray], np.ndarray] | None], None]


@pytest.fixture
def paint(station: FollowStation) -> Iterator[Paint]:
    """Changes what the camera sees; None: as by day."""
    world = station.camera.world
    render = world.render
    with pytest.MonkeyPatch.context() as patch:

        def change_it(how: Callable[[np.ndarray], np.ndarray] | None) -> None:
            patch.setattr(
                world,
                "render",
                render
                if how is None
                else lambda *a, **k: how(render(*a, **k)).astype(np.uint8),
            )

        yield change_it


def dark(picture: np.ndarray) -> np.ndarray:
    return picture * 0.03


def morning(close: Waiting, paint: Paint) -> bool:
    paint(None)
    arrived = close.comes(900)
    close.station.pass_time(100)
    return arrived and close.there()


# -------------------------------------------------------------- the last bird
@pytest.mark.parametrize("how", ["dusk", "sudden", "way home", "way on"])
def test_the_last_bird_before_the_night(close, paint, how):
    station = close.station
    station.map.drive_home()
    assert station.driver.wait(60)
    station.pass_time(20)
    pan, tilt, _ = station.camera.true_pose()
    sits(station, where=(pan + 1, tilt))
    assert station.pass_time(15, until=lambda: station.driver.following_bird)
    station.pass_time(12)
    if how == "dusk":
        for light in (0.7, 0.5, 0.35, 0.2, 0.1, 0.03):
            paint(lambda picture, light=light: picture * light)
            station.pass_time(12)
    elif how == "sudden":
        paint(dark)
    else:

        def now() -> bool:
            if how == "way on":
                return going(station)
            return station.driver._going_home and not going(station)

        on_the_way(station, lambda: paint(dark), now)
    station.bird = None
    station.pass_time(1500)
    assert presets(station) == 0
    moves = moves_of(station)
    station.pass_time(1500)
    assert moves_of(station) == moves, "it rests all night"
    assert morning(close, paint) and presets(station) == 0


def test_the_last_bird_without_a_choice_ends_at_the_preset(station, paint):
    station.map.drive_home()
    assert station.driver.wait(60)
    station.pass_time(20)
    pan, tilt, _ = station.camera.true_pose()
    sits(station, where=(pan + 8, tilt))
    assert station.pass_time(15, until=lambda: station.driver.following_bird)
    station.pass_time(12)
    paint(dark)
    station.bird = None
    station.pass_time(1000)
    assert presets(station) == 1 and not station.map.follow.return_postponed


# --------------------------------------------------------- the return is let go
def owed(station: FollowStation, paint: Paint) -> int:
    turn(station)
    station.pass_time(1)
    paint(dark)
    station.pass_time(300)
    assert station.map.follow.return_postponed
    return moves_of(station)


@pytest.mark.parametrize("found", [True, False], ids=["camera", "no camera"])
def test_auto_ptz_switched_off_at_night_ends_it(close, paint, found):
    station = close.station
    moves = owed(station, paint)
    change(station, enabled=False)
    if not found:
        station.follower._camera_provider = lambda: None
    station.pass_time(60)
    assert not station.map.follow.return_postponed
    paint(None)
    station.pass_time(1200)
    assert moves_of(station) == moves and presets(station) == 0


def test_another_home_chosen_at_night_is_where_it_goes_in_the_morning(close, paint):
    station = close.station
    moves = owed(station, paint)
    choose(station, None)
    station.pass_time(900)
    assert station.map.follow.return_postponed
    assert moves_of(station) == moves and presets(station) == 0
    paint(None)
    assert comes_home(station, 900) and presets(station) == 0


def test_the_choice_taken_back_at_night_moves_nothing(close, paint):
    station = close.station
    moves = owed(station, paint)
    station.map.remove_place(close.id)
    station.pass_time(5)
    assert not station.map.follow.return_postponed, "at once, before it gets light"
    station.pass_time(900)
    assert moves_of(station) == moves and presets(station) == 0
    paint(None)
    station.pass_time(900)
    assert moves_of(station) == moves and presets(station) == 0


def test_a_stop_ends_the_return_the_user_asked_for(close, paint):
    station = close.station
    turn(station)
    station.pass_time(1)
    paint(dark)
    station.pass_time(5)
    assert station.follower.return_to_overview(by_user=True)
    station.pass_time(5)
    assert station.follower.waits_for_light
    ptz_core.stop(CAMERA)
    station.pass_time(3)
    assert not station.follower.waits_for_light


def test_in_the_dark_nothing_is_even_tried(close, paint):
    station = close.station
    drive = station.driver._drive
    turn(station)
    station.pass_time(1)
    paint(dark)
    stops = len(station.link.log)
    station.pass_time(3000)
    assert station.driver._drive is drive and len(station.link.log) == stops


# ------------------------------------------------------------- not for ever
def fails_at_night(
    close: Waiting, monkeypatch: pytest.MonkeyPatch, failure: str, hours: int
) -> None:
    """The picture is found on the map, but every way home fails."""
    from image_guided_ptz.session import SafetyAbort

    station = close.station
    controller = station.driver._ready_controller()
    tries: list[float] = []

    def fails(**_start: object) -> dict[str, bool]:
        tries.append(station.now)
        if failure == "unsteady":
            raise SafetyAbort("camera moved without our command")
        way = 1 if len(tries) % 2 else -1
        controller.rig.driver.pulse(pan=way, duration_ms=1000)
        return {"ok": False}

    turn(station)
    with monkeypatch.context() as patch:
        patch.setattr(controller, "go_home", fails)
        station.pass_time(3600)
        assert len(tries) == 2, "in the first hour"
        assert tries[1] - tries[0] >= RETRY_DARK_SEC
        moves = moves_of(station)
        for _ in range((hours - 1) * 360):  # a look every 10 s is enough now
            station.link.sleep(9.0)
            station.pass_time(1)
        assert len(tries) == 2 and moves_of(station) == moves, "it rests all night"
        assert presets(station) == 0 and station.map.follow.return_postponed


@pytest.mark.parametrize("failure", ["missed", "unsteady"])
def test_a_way_home_that_fails_all_night_is_tried_twice(close, monkeypatch, failure):
    infrared = [True]
    monkeypatch.setattr(close.station.map.follow, "_is_infrared", lambda: infrared[0])
    fails_at_night(close, monkeypatch, failure, hours=12)
    infrared[0] = False
    assert close.comes(900) and presets(close.station) == 0


class Clock:
    now = 0.0


def way_home(
    located: Callable[[float], bool] = lambda _now: False, **kind: Callable[[], bool]
) -> tuple[Clock, list[float], list[str]]:
    """A way home that always ends "dark", run for two days: tries, and its end."""
    clock, tries, ends = Clock(), [], []

    def return_home(_wanted: Any, on_end: Any, *, by_user: bool) -> None:
        tries.append(clock.now)
        on_end("dark", True)

    class Driver(SimpleNamespace):
        @property
        def located(self) -> bool:
            return located(clock.now)

    driver = Driver(
        patrolling=False,
        being_located=False,
        waits=lambda **_: False,
        look_again=lambda: None,
        return_home=return_home,
    )
    current = SimpleNamespace(
        camera_id=CAMERA, driver=driver, controller=SimpleNamespace(expect_pose=None)
    )
    follow = MapFollow(
        lambda: current, lambda: clock.now, has_home=lambda _id: True, **kind
    )
    follow._launch = lambda begin, refused=None: (  # type: ignore[method-assign]
        begin(),
        setattr(follow, "_starting", False),
    )
    follow.go_home(CAMERA, lambda: True, lambda outcome, _moved: ends.append(outcome))
    while clock.now < 2 * INFRARED_MAX_SEC and not ends:
        clock.now += 10
        follow.tick()
    return clock, tries, ends


def test_a_package_that_wants_more_light_is_asked_twice(monkeypatch):
    monkeypatch.setattr("core.ptz_owner.idle_seconds", lambda *_a: 1e9)
    _, tries, ends = way_home()
    assert len(tries) == 2 and tries[1] - tries[0] >= 600
    assert ends == ["dark"]


def test_a_picture_without_colour_is_night_for_a_day_at_most(monkeypatch):
    monkeypatch.setattr("core.ptz_owner.idle_seconds", lambda *_a: 1e9)
    clock, tries, ends = way_home(is_infrared=lambda: True)
    assert tries[0] >= INFRARED_MAX_SEC and len(tries) <= 2
    assert ends == ["dark"] and clock.now < INFRARED_MAX_SEC + 3600


def test_a_position_that_comes_and_goes_brings_no_more_tries(monkeypatch):
    monkeypatch.setattr("core.ptz_owner.idle_seconds", lambda *_a: 1e9)
    clock, tries, ends = way_home(lambda now: now % 200 > 60, is_infrared=lambda: True)
    by_night = [t for t in tries if t < INFRARED_MAX_SEC]
    assert len(by_night) == 2 and by_night[1] - by_night[0] >= 600
    assert len(tries) == 4 and ends == ["dark"], "after a day it ends as by day"
    assert clock.now < INFRARED_MAX_SEC + 3600


# ----------------------------------------------------------------- the answer
@pytest.mark.parametrize("waits", [True, False])
def test_the_overview_button_says_that_it_waits(waits):
    from flask import Flask

    from web.blueprints import api_v1 as api

    controller = MagicMock(waits_for_light=waits)
    controller.return_to_overview.return_value = True
    api.api_v1.detection_manager = MagicMock(auto_ptz_controller=controller)
    view = api.ptz_auto_return_overview.__wrapped__
    with Flask(__name__).test_request_context():
        answer = view().get_json()
    assert answer["status"] == "success"
    assert ("light" in answer.get("message", "")) is waits
