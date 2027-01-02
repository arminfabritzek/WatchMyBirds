"""Where the camera is, whoever brought it there: "At Home" must be true."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("image_guided_ptz")

from tests.ptz_follow_sim import FollowStation
from tests.test_ptz_map_follow import at_home, make_due, needs_following
from tests.test_ptz_map_follow import make_station as make_station  # a fixture
from tests.test_ptz_map_follow import setup as setup  # a fixture
from tests.test_ptz_map_waiting import Waiting, choose
from tests.test_ptz_map_waiting import close_ups as close_ups  # a fixture
from tests.test_ptz_map_way_home import looks_away, turn
from web.services import ptz_map_service


@pytest.fixture
def station(make_station) -> FollowStation:
    needs_following()
    station = make_station(watch=True)
    station.pass_time(20)
    assert at_home(station)
    return station


def seen(station: FollowStation) -> dict[str, Any]:
    return ptz_map_service.status(station.map)


def drive(station: FollowStation, start: Any) -> None:
    start()
    assert station.driver.wait(60)


def another_program_turns(station: FollowStation, pan: float) -> None:
    """The camera's own app or another computer: nothing here is told about it."""
    station.pass_time(60)  # until the app has nothing left to do after its last drive
    now = station.now
    station.camera.start_motion(now, pan, 0.0, 0.0, abs(pan))
    station.camera.stop_motion(None, now + 2.0)
    moves = len(station.link.log)
    station.pass_time(45)
    assert len(station.link.log) == moves, "the app did not move it"


def test_at_home_ends_when_another_program_turns_the_camera(station):
    turn(station)
    drive(station, station.map.drive_home)
    station.pass_time(10)
    assert seen(station)["drive"]["text"] == "At Home"

    another_program_turns(station, 1.0)
    looks_away(station)
    status = seen(station)
    assert status["position"]["state"] == "known", "it is known where it looks"
    assert status["drive"]["text"] != "At Home"


def test_at_home_is_true_again_when_another_program_turns_it_back(station):
    drive(station, station.map.drive_home)
    another_program_turns(station, 1.0)
    assert not seen(station)["at_home"]
    another_program_turns(station, -1.0)
    assert at_home(station) and seen(station)["at_home"]


def test_probably_there_ends_when_another_program_turns_the_camera(
    station, monkeypatch
):
    controller = station.driver._ready_controller()
    real = controller.go_to_pose
    unseen = {"pose": None, "reason": "not located", "beyond_stop": False}
    monkeypatch.setattr(
        controller, "go_to_pose", lambda *a, **k: {**real(*a, **k), **unseen}
    )
    monkeypatch.setattr(type(station.driver), "_found", staticmethod(lambda _c: False))
    map_id = station.map.status()["map"]["id"]
    drive(station, lambda: station.map.drive_to(map_id, 0.55, 0.5))
    station.pass_time(5)
    assert seen(station)["drive"]["text"].startswith("Probably there")
    another_program_turns(station, 1.0)
    status = seen(station)
    assert status["position"]["state"] == "known"
    assert status["drive"]["text"] == ""


def test_the_arrows_end_at_home_at_once(station):
    drive(station, station.map.drive_home)
    station.pass_time(5)
    turn(station)
    assert not seen(station)["at_home"]
    assert seen(station)["drive"]["text"] == ""


def test_a_camera_is_at_home_without_any_drive(station):
    status = seen(station)
    assert status["at_home"] and status["drive"] is None


@pytest.mark.parametrize("zoom", [3.0, 1.0], ids=["close-up", "wide"])
def test_the_place_where_the_camera_stands_is_told(station, zoom):
    place = Waiting(station, zoom)
    status = seen(station)
    assert not status["at_home"], "Home is the place now, and nothing moved"
    assert status["at_place"] is None

    drive(station, station.map.drive_home)
    station.pass_time(5)
    assert place.there()
    status = seen(station)
    assert status["at_home"] and status["at_place"] == place.id

    choose(station, None)
    status = seen(station)
    assert not status["at_home"] and status["at_place"] == place.id
    assert status["drive"]["text"] == "", "the drive ended at the Home before"

    another_program_turns(station, 1.0)
    status = seen(station)
    assert not status["at_home"] and status["at_place"] is None


def told_on_the_way(station: FollowStation, start: Any) -> list[dict[str, Any]]:
    """What the page could have read while the drive went on."""
    told: list[dict[str, Any]] = []
    tick = station.link._on_tick

    def ticking() -> None:
        tick()
        told.append(seen(station))

    station.link._on_tick = ticking
    drive(station, start)
    station.link._on_tick = tick
    going = [status for status in told if status["drive"]["active"]]
    assert going
    return going


def test_a_running_drive_tells_where_it_goes(station):
    place = Waiting(station, 1.0)
    choose(station, None)
    going = told_on_the_way(station, lambda: station.map.visit_place(place.id))
    assert all(status["drive"]["to_place"] == place.id for status in going)
    assert not any(status["drive"]["to_home"] for status in going)
    assert not any(status["at_home"] or status["at_place"] for status in going)
    assert seen(station)["at_place"] == place.id

    going = told_on_the_way(station, station.map.drive_home)
    assert all(status["drive"]["to_home"] for status in going)
    assert not any(status["at_home"] or status["at_place"] for status in going)
    status = seen(station)
    assert status["at_home"] and status["at_place"] is None
    assert not status["drive"]["to_home"]


def test_on_its_round_the_camera_is_at_the_place_where_it_stays(station):
    place = Waiting(station, 1.0)
    choose(station, None)
    schedule = {"interval_min": 10, "window": None, "dwell_s": 60}
    station.map.update_place(place.id, schedule)
    station.map.set_patrol(True)
    make_due(station)
    going = told_on_the_way(
        station,
        lambda: station.pass_time(900, until=lambda: station.driver.patrolling),
    )
    stays = [s for s in going if s["drive"].get("step") == "dwelling"]
    assert stays and stays[-1]["at_place"] == place.id
    others = [s for s in going if s["drive"].get("step") != "dwelling"]
    assert others and not any(s["at_place"] or s["at_home"] for s in others)
    assert {s["drive"]["to_place"] for s in others} >= {place.id}
    assert any(s["drive"]["to_home"] for s in others)


def test_a_place_that_was_missed_is_not_the_place(station, monkeypatch):
    place = Waiting(station, 1.0)
    controller = station.driver._ready_controller()
    real = controller.go_to
    monkeypatch.setattr(
        controller, "go_to", lambda *a, **k: {**real(*a, **k), "in_frame": False}
    )
    drive(station, lambda: station.map.visit_place(place.id))
    status = seen(station)
    assert status["drive"]["text"].startswith("Stopped short")
    assert status["at_place"] is None


def test_a_place_beside_home_is_told_apart_from_it(station, monkeypatch):
    """Both look nearly the same way: the last drive says which one was meant."""
    monkeypatch.setattr("tests.test_ptz_map_waiting.WAIT", (0.5, -8.0))
    place = Waiting(station, 1.0)
    choose(station, None)
    drive(station, station.map.drive_home)
    assert (seen(station)["at_home"], seen(station)["at_place"]) == (True, None)
    drive(station, lambda: station.map.visit_place(place.id))
    assert (seen(station)["at_home"], seen(station)["at_place"]) == (False, place.id)
