"""Where the camera returns to by itself: with "Follow with the camera map" to the
home view of the map, else, and if that fails, to the overview preset."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("image_guided_ptz")

from core import ptz_core, ptz_owner
from core.ptz_map_geometry import angle_between
from core.ptz_tracking_core import AutoPtzController
from tests.ptz_follow_sim import CAMERA, FollowStation
from tests.ptz_map_sim import build_setup
from tests.test_ptz_map_follow import (
    add_place,
    at_home,
    at_rest,
    begin,
    ended,
    make_due,
    make_station,  # noqa: F401 - a fixture
    needs_following,
    sits,
)
from tests.test_ptz_map_follow import setup as setup  # a fixture
from web.services import ptz_map_service

PRESET = (30.0, -20.0)  # looks somewhere else than the home view of the map


@pytest.fixture
def station(make_station) -> FollowStation:  # noqa: F811
    needs_following()
    station = make_station(watch=True)
    station.worker.home = PRESET
    station.pass_time(20)
    assert at_home(station)
    return station


def presets(station: FollowStation) -> int:
    return sum(command.action == "goto" for _, command in station.worker.commands)


def turn(station: FollowStation, pan: float = 1.0, seconds: float = 2.0) -> None:
    """The arrows, as the page sends them."""
    ptz_core.continuous_move(CAMERA, pan=pan, duration_ms=int(seconds * 1000))
    station.follower.notify_manual_drive()


def change(station: FollowStation, **ptz: Any) -> None:
    config = {**station.active_camera()["ptz"], **ptz}
    station.storage.update_ptz_config(CAMERA, config)


def looks_away(station: FollowStation) -> None:
    assert angle_between(station.camera.true_pose()[:2], (0.0, -8.0)) > 5


def comes_home(station: FollowStation, seconds: float = 90) -> bool:
    return station.pass_time(
        seconds, until=lambda: at_home(station) and not station.driver.active
    )


# ------------------------------------------------------------- seen on a camera
def test_after_a_stop_the_camera_returns_to_the_home_of_the_map(station):
    begin(station)
    stopped = at_rest(station, 2, lambda: ptz_core.stop(CAMERA))
    station.driver.wait(60)
    ended(station)
    station.bird = None
    looks_away(station)
    moves = len(station.link.log)
    station.pass_time(12)
    assert len(station.link.log) == moves, "the user still looks at it"
    assert comes_home(station)
    assert station.now - stopped[0] >= 15
    assert presets(station) == 0
    station.pass_time(5)
    assert station.follower.status()["state"] == "overview"
    assert not station.follower._zoom_in_locked_until_overview


def test_a_camera_that_is_at_home_stays_there(station):
    turn(station)
    station.map.drive_home()
    assert station.driver.wait(60)
    assert at_home(station)
    moves = len(station.link.log)
    sits(station, 1.0)  # one picture with a bird
    station.pass_time(120)
    assert len(station.link.log) == moves and presets(station) == 0
    assert station.follower.status()["state"] == "overview"
    begin(station)


@pytest.mark.parametrize("enabled", [True, False])
def test_at_the_start_of_the_app_it_waits_for_the_map(station, monkeypatch, enabled):
    turn(station)
    looks_away(station)
    change(station, enabled=enabled)
    monkeypatch.setattr(ptz_core, "find_any_ptz_camera", station.active_camera)
    current = station.map
    current._drop_map()
    current._map_awaited = True  # as after ``start``
    station.follower.return_to_overview(allow_disabled=True)
    assert presets(station) == 0 and not current._map
    current._next_map_check = 0.0
    current.run_once()
    station.driver.wait(60)
    assert comes_home(station) and presets(station) == 0


def test_at_the_start_of_the_app_a_camera_at_home_does_not_move(station):
    current = station.map
    current._drop_map()
    current._map_awaited = True
    station.follower.return_to_overview(allow_disabled=True)
    current._next_map_check = 0.0
    moves = len(station.link.log)
    current.run_once()
    station.pass_time(40)
    assert len(station.link.log) == moves and presets(station) == 0
    assert station.follower.status()["state"] == "overview"


# ---------------------------------------------------------------- other ways
def test_the_arrows_and_a_chosen_preset_end_at_home(station, monkeypatch):
    turn(station)
    looks_away(station)
    assert comes_home(station)
    monkeypatch.setattr(
        ptz_core,
        "_client_for_camera",
        lambda _id: SimpleNamespace(wait_until_idle=lambda **_: True),
    )
    station.worker.busy_until = station.worker._drive_home(station.now)
    station.map.note_command(CAMERA)
    station.follower.notify_external_goto("1")  # the overview preset itself
    station.pass_time(10)
    looks_away(station)
    assert comes_home(station) and presets(station) == 0


def test_the_overview_button_leads_to_the_home_of_the_map(station):
    turn(station)
    station.pass_time(2)
    assert station.follower.return_to_overview(by_user=True)
    station.pass_time(2)
    assert comes_home(station) and presets(station) == 0
    assert station.follower.status()["state"] == "overview"
    assert station.follower.is_paused() == (False, "")


def test_a_station_without_an_overview_preset_comes_home_too(station):
    change(station, overview_preset="")
    begin(station)
    at_rest(station, 2, lambda: ptz_core.stop(CAMERA))
    station.driver.wait(60)
    station.bird = None
    assert comes_home(station)
    turn(station)
    looks_away(station)
    assert comes_home(station) and not station.worker.commands


def test_an_unconfirmed_position_is_looked_for_first(station):
    turn(station)
    station.map.note_command(CAMERA)
    assert station.map.status()["position"]["state"] != "known"
    station.follower.return_to_overview()
    assert not station.driver.active, "it waits until the camera is found"
    assert station.pass_time(40, until=lambda: station.driver.active)
    assert station.driver._drive.kind == "return"
    assert comes_home(station) and presets(station) == 0


def test_a_position_that_is_never_found_does_not_hold_it_for_ever(station):
    turn(station)
    tracker = station.map._map.tracker
    tracker.tick = lambda *_args, **_kwargs: None
    station.follower.return_to_overview()
    assert station.pass_time(40, until=lambda: station.driver.active)
    assert comes_home(station) and presets(station) == 0


# ---------------------------------------------------------------- the preset
@pytest.mark.parametrize("why", ["missed", "raises", "no map", "old package"])
def test_without_a_way_home_the_preset_is_used_once(station, monkeypatch, why):
    turn(station)
    runner = station.driver._ready_controller().runner
    if why == "missed":
        monkeypatch.setattr(runner, "go_home", lambda *_a, **_k: {"ok": False})
    elif why == "raises":

        def dark(*_args: Any, **_kwargs: Any) -> None:
            from image_guided_ptz.session import SafetyAbort

            raise SafetyAbort("too dark")

        monkeypatch.setattr(runner, "go_home", dark)
    elif why == "no map":
        station.map._drop_map()
        monkeypatch.setattr(station.map, "refresh_map", lambda: None)
        monkeypatch.setattr(
            FollowStation, "driver", SimpleNamespace(active=False), raising=True
        )
    else:
        monkeypatch.setattr(station.map.follow, "_usable", lambda *_: False)
    station.pass_time(600)
    assert presets(station) == 1
    assert angle_between(station.camera.true_pose()[:2], PRESET) < 3
    assert station.follower.status()["state"] == "returning"


def test_a_failed_way_home_after_following_is_not_tried_again(station, monkeypatch):
    begin(station)
    assert station.pass_time(20, until=lambda: "start" in station.link.log)
    tried: list[float] = []

    def missed(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        tried.append(station.now)
        return {"ok": False}

    monkeypatch.setattr(station.driver._controller.runner, "go_home", missed)
    station.bird = None
    station.driver.wait(60)
    station.pass_time(300)
    assert len(tried) == 1 and presets(station) == 1


@pytest.mark.parametrize("with_map", [True, False])
def test_with_the_switch_off_the_preset_is_used_as_ever(station, monkeypatch, with_map):
    """Command by command the same as a controller that knows no map."""
    change(station, follow_with_map=False)

    def commands(map_follow: Any) -> list[Any]:
        sent: list[Any] = []
        clock = [100.0]
        made = AutoPtzController(
            camera_provider=station.active_camera,
            command_runner=sent.append,
            clock=lambda: clock[0],
            worker_enabled=False,
        )
        if map_follow is not None:
            made.use_map(map_follow)
        made.return_to_overview(allow_disabled=True)
        made.notify_manual_drive()
        for _ in range(60):
            clock[0] += 0.5
            made.handle_no_detection()
        made.notify_external_goto("1")
        made.return_to_overview(by_user=True)
        return sent

    if not with_map:
        station.map._drop_map()
    moves = len(station.link.log)
    usual = commands(None)
    assert [command.action for command in usual] == ["goto"] * 3
    assert commands(station.map.follow) == usual
    assert len(station.link.log) == moves


# ------------------------------------------------------------- who has the camera
def on_the_way(
    station: FollowStation, action: Any, *, moving: bool = False
) -> list[int]:
    """Run ``action`` between two moves of the way home, or in the middle of the
    first: between them the camera may be at home already, as chance has it."""
    begun: list[int] = []
    done: list[int] = []  # filled last: the test reads it in another thread
    tick = station.link._on_tick

    def ticking() -> None:
        tick()
        drive = station.driver._drive
        if begun or drive is None or drive.kind != "return":
            return
        if station.link.moving != moving:
            return
        if station.driver._grip.moves:
            begun.append(1)
            action()
            done.append(1)

    station.link._on_tick = ticking
    return done


@pytest.mark.parametrize("moving", [True, False])
def test_the_card_shows_the_way_home_and_its_stop_ends_it(station, moving):
    """In the middle of a move, or while the camera rests for its check picture."""
    turn(station)
    seen: list[dict[str, Any]] = []

    def stop() -> None:
        if moving:
            looks_away(station)  # else no way is left that it could go on with
        seen.append(ptz_map_service.status(station.map)["drive"])
        assert ptz_map_service.stop_drive(station.map) is None
        seen.append(ptz_map_service.status(station.map)["drive"])

    done = on_the_way(station, stop, moving=moving)
    assert station.pass_time(60, until=lambda: bool(done))
    ended(station)
    assert seen[0]["active"] and seen[0]["text"] == "Driving home"
    assert seen[1]["text"] == "Stopping…"
    assert ptz_map_service.status(station.map)["drive"]["text"] == "Stopped"
    moves, stopped = len(station.link.log), station.now
    station.pass_time(12)
    assert len(station.link.log) == moves
    if at_home(station):
        assert not moving
        return  # nothing is left of the way
    assert station.pass_time(20, until=lambda: station.driver.active)
    assert station.now - stopped >= 14
    assert comes_home(station) and station.driver._drive.outcome == "home"
    assert presets(station) == 0


def test_home_is_where_the_map_says_and_not_where_the_camera_started(
    make_station,  # noqa: F811
    tmp_path,
):
    home = (-15.0, -14.0)
    elsewhere = build_setup(tmp_path / "elsewhere", 5, zoom_timing=True, home=home)
    station = make_station(elsewhere, watch=True)
    done: list[tuple[str, bool]] = []

    def go_home() -> None:
        follow = station.map.follow
        follow.go_home(CAMERA, lambda: True, lambda *end: done.append(end))
        assert station.pass_time(90, until=lambda: bool(done))

    go_home()  # from the start view, which is not home here
    assert done.pop() == ("home", True)
    ended(station)
    pan, tilt, zoom = station.camera.true_pose()
    assert angle_between((pan, tilt), home) <= 2.0 and zoom < 1.1
    station.pass_time(10)
    go_home()  # and now it stands there
    assert done == [("home", False)]


def test_after_a_stop_the_camera_did_not_confirm_no_preset_follows(
    station, monkeypatch
):
    turn(station)
    done = on_the_way(station, lambda: ptz_core.stop(CAMERA))
    monkeypatch.setattr(station.driver, "_confirm_stop", lambda _lease: False)
    assert station.pass_time(60, until=lambda: bool(done))
    station.driver.wait(60)
    assert station.driver._drive.outcome == "camera_error"
    station.pass_time(10)
    assert presets(station) == 0 and not station.driver.active


def test_a_map_that_comes_while_it_is_asked_for_is_not_missed(station):
    follow, current = station.map.follow, station.map._map
    station.map._map = None

    def arrives() -> bool:
        station.map._map = current
        return False

    follow._map_is_coming = arrives
    assert follow.can_go_home(CAMERA)


def test_a_bird_on_the_way_home_waits_until_the_camera_is_there(station):
    turn(station)
    done = on_the_way(station, lambda: sits(station))
    assert station.pass_time(60, until=lambda: bool(done))
    way = station.driver._drive
    station.driver.wait(60)
    assert way.outcome == "home" and not station.worker.commands
    assert station.pass_time(20, until=lambda: station.driver.following_bird)


@pytest.mark.parametrize("who", ["a click", "a setup", "a guided test"])
def test_whoever_needs_the_camera_gets_it(station, who):
    turn(station)
    taken: list[Any] = []

    def take() -> None:
        if who == "a click":
            station.map.drive_home()
        elif who == "a setup":
            owner = ptz_owner.Owner.SETUP
            taken.append(ptz_owner.acquire(CAMERA, owner, "The setup"))
        else:
            station.follower.pause_for_external("Guided test")

    done = on_the_way(station, take)
    assert station.pass_time(60, until=lambda: bool(done))
    way = station.driver._drive
    station.driver.wait(60)
    if who == "a click":
        assert way.kind == "home" and way.outcome == "home"
    else:
        assert way.outcome == "stopped"
        moves = len(station.link.log)
        station.pass_time(40)
        assert len(station.link.log) == moves
        if taken:
            taken[0].release()
        else:
            station.follower.resume_from_external()
    assert comes_home(station) and presets(station) == 0


def test_a_patrol_is_not_interrupted_and_goes_on_later(station):
    add_place(station)
    station.map.set_patrol(True)
    assert station.pass_time(400, until=lambda: station.driver.patrolling)
    patrol = station.driver._drive
    station.follower.return_to_overview()
    station.driver.wait(60)
    assert patrol.outcome == "patrol_done"
    station.pass_time(5)
    assert station.driver._drive is patrol, "it ended at home itself"
    turn(station)
    assert comes_home(station)
    make_due(station)
    assert station.pass_time(400, until=lambda: station.driver.patrolling)
    assert presets(station) == 0


def test_the_way_home_counts_as_turning_and_not_as_following(station):
    turn(station)
    seen: list[tuple[bool, bool, str]] = []
    tick = station.link._on_tick

    def ticking() -> None:
        tick()
        drive = station.driver._drive
        if drive is not None and drive.kind == "return" and station.link.moving:
            origin = station.follower.snapshot_for_image_persistence()["ptz_origin"]
            seen.append((station.map.turning_camera(), station.is_following(), origin))

    station.link._on_tick = ticking
    assert comes_home(station)
    assert seen and set(seen) == {(True, False, "overview")}
