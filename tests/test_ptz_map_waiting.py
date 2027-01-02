"""The waiting place: after every way home the camera goes on to it, in the same job."""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

pytest.importorskip("image_guided_ptz")

from core import ptz_core, ptz_map_core, ptz_owner
from core.ptz_map_drive import WIDE_ZOOM, DriveRefused
from core.ptz_map_geometry import angle_between
from core.ptz_map_waiting import WaitingChoice
from tests.ptz_follow_sim import CAMERA, Detector, FollowStation
from tests.ptz_map_sim import build_setup
from tests.test_ptz_map_follow import (
    add_place,
    at_home,
    begin,
    ended,
    make_due,
    needs_following,
    sits,
)
from tests.test_ptz_map_follow import make_station as make_station  # a fixture
from tests.test_ptz_map_follow import setup as setup  # a fixture
from tests.test_ptz_map_way_home import change, comes_home, presets, turn
from web.services import ptz_map_service

WAIT = (14.0, -14.0)
FAST = Detector(interval=0.3, analysis=0.1, stream_delay=0.1, misses=0.0)


class Waiting:
    """A station with a waiting place, and where the camera truly looked there."""

    def __init__(self, station: FollowStation, zoom: float) -> None:
        self.station = station
        view = station.map._map.view
        x, y = view.to_fraction(*WAIT)
        half = math.degrees(math.atan(view.width / 2 / view.focal_wide_px / zoom))
        dx = half * view.overview.px_per_deg / view.overview.width
        station.map.save_place(
            view_id(station),
            "Perch",
            {"interval_min": None, "window": None, "dwell_s": 60},
            (x - dx, y - dx / 2, x + dx, y + dx / 2),
        )
        assert station.driver.wait(60)
        assert drive_of(station)["outcome"] == "saved"
        self.truth = station.camera.true_pose()
        self.id = station.map.status()["places"][-1]["id"]
        self.zoomed = self.truth[2] > WIDE_ZOOM
        station.map.drive_home()
        assert station.driver.wait(60)
        choose(station, self.id)
        assert station.map.status()["waiting_place"] == self.id
        moves = moves_of(station)
        station.pass_time(20)
        assert moves_of(station) == moves and at_home(station), "only chosen"

    def there(self) -> bool:
        pan, tilt, zoom = self.station.camera.true_pose()
        off = angle_between((pan, tilt), self.truth[:2])
        # An eighth of the picture: half of what the package accepts as reached.
        eighth = self.station.camera.params.hfov_wide_deg / zoom / 8
        return off <= min(2.5, eighth) and abs(math.log(zoom / self.truth[2])) < 0.1

    def comes(self, seconds: float = 200) -> bool:
        station = self.station
        return station.pass_time(
            seconds, until=lambda: self.there() and not station.driver.active
        )


def view_id(station: FollowStation) -> str:
    return station.map.status()["map"]["id"]


def choose(station: FollowStation, place_id: str | None) -> None:
    station.map.choose_waiting_place(view_id(station), place_id)


def moves_of(station: FollowStation) -> int:
    return sum("start" in entry for entry in station.link.log)


def drive_of(station: FollowStation) -> dict[str, Any]:
    drive = ptz_map_service.status(station.map)["drive"]
    assert drive is not None
    return drive


@pytest.fixture(autouse=True)
def close_ups(monkeypatch):
    monkeypatch.setattr("core.ptz_map_drive.close_ups_supported", lambda: True)
    monkeypatch.setattr("core.ptz_map_places.close_ups_supported", lambda: True)


@pytest.fixture
def station(make_station) -> FollowStation:
    needs_following()
    station = make_station(watch=True)
    station.pass_time(20)
    return station


@pytest.fixture(params=[3.0, 1.0], ids=["close-up", "wide"])
def place(request, station) -> Waiting:
    return Waiting(station, request.param)


@pytest.fixture
def close(station) -> Waiting:
    made = Waiting(station, 3.0)
    assert made.zoomed
    return made


def on_the_way(
    station: FollowStation, action: Callable[[], Any], when: Callable[[], bool]
) -> list[float]:
    """Run ``action`` once, as soon as ``when`` holds during a drive."""
    begun: list[int] = []
    done: list[float] = []
    tick = station.link._on_tick

    def ticking() -> None:
        tick()
        if not begun and station.driver.active and when():
            begun.append(1)
            action()
            done.append(station.now)

    station.link._on_tick = ticking
    return done


def going(station: FollowStation) -> bool:
    drive = station.driver._drive
    return drive is not None and drive.waiting == "going"


def restart(station: FollowStation) -> None:
    """As after a new start of the app: the map is loaded again."""
    station.map._drop_map()
    station.map._map_awaited = True  # as after ``start``
    station.follower.return_to_overview(allow_disabled=True)
    assert presets(station) == 0
    station.map._next_map_check = 0.0
    station.map.run_once()


# ------------------------------------------------------------------ the triggers
def test_the_home_button_leads_on_to_it(place):
    station = place.station
    seen: list[str] = []
    on_the_way(
        station, lambda: seen.append(drive_of(station)["text"]), lambda: going(station)
    )
    station.map.drive_home()
    assert station.driver.wait(60)
    assert place.there()
    assert seen == ["Driving home"]
    drive = drive_of(station)
    assert (drive["kind"], drive["outcome"]) == ("home", "home")
    assert drive["text"] == "At Home"
    ended(station)
    position = station.map.status()["position"]
    assert position["state"] == "known"
    assert position["zoom"] == pytest.approx(place.truth[2], rel=0.08)
    moves = moves_of(station)
    station.map.drive_home()
    assert station.driver.wait(60)
    station.pass_time(60)
    assert moves_of(station) == moves, "it is there already"
    assert drive_of(station)["text"] == "At Home"


def test_the_arrows_and_the_overview_button_end_there(place):
    station = place.station
    turn(station)
    assert place.comes()
    assert station.driver._drive.kind == "return"
    turn(station, pan=-1.0)
    station.pass_time(2)
    assert station.follower.return_to_overview(by_user=True)
    assert place.comes() and presets(station) == 0
    assert station.follower.status()["state"] == "overview"
    moves = moves_of(station)
    station.pass_time(120)
    assert moves_of(station) == moves


def test_after_a_bird_the_camera_waits_there_and_follows_from_there(place, monkeypatch):
    station = place.station
    begin(station)
    first = station.driver._drive
    station.pass_time(20)
    station.bird = None
    assert place.comes()
    assert first.kind == "follow" and first.waiting == "there"
    assert station.follower.status()["state"] == "overview"
    station.pass_time(10)

    controller = station.driver._controller
    told: list[float] = []
    follow = controller.follow

    def began(*args: Any, **kwargs: Any) -> Any:
        if not told:
            told.append(controller.runner.last_pose["zoom"])
        return follow(*args, **kwargs)

    monkeypatch.setattr(controller, "follow", began)
    pan, tilt, zoom = station.camera.true_pose()
    where = (pan + 6 / zoom, tilt + 2 / zoom)
    sits(station, where=where)
    assert station.pass_time(15, until=lambda: bool(told))
    assert told == [pytest.approx(zoom, rel=0.05)]
    station.pass_time(40)
    look = station.looks[-1]
    assert look.offset is not None, "the bird is in the picture"
    assert max(map(abs, look.offset)) < 0.25
    station.bird = None
    station.pass_time(30)
    assert place.comes() and presets(station) == 0


def test_after_a_patrol_it_waits_there_and_the_next_round_starts_from_there(place):
    station = place.station
    add_place(station)
    choose(station, place.id)
    station.map.set_patrol(True)
    make_due(station)
    for _ in range(2):
        assert station.pass_time(700, until=lambda: station.driver.patrolling)
        station.driver.wait(60)
        drive = station.driver._drive
        assert (drive.kind, drive.outcome) == ("patrol", "patrol_done")
        assert place.there()
        assert drive_of(station)["text"].endswith("at Home")
        make_due(station)
    places = {p["name"]: p for p in station.map.status()["places"]}
    assert places["Feeder"]["visits"] == places["Feeder"]["reached"] == 2
    assert places["Perch"]["visits"] == 0 and places["Perch"]["last_attempt"] is None


@pytest.mark.parametrize("where", ["there", "at home", "elsewhere", "zoomed elsewhere"])
def test_at_the_start_of_the_app(close, where):
    station = close.station
    if where == "there":
        station.map.drive_home()
        assert station.driver.wait(60)
    elif where == "elsewhere":
        turn(station)
    elif where == "zoomed elsewhere":
        ptz_core.continuous_move(CAMERA, pan=-1.0, duration_ms=1500)
        ptz_core.continuous_move(CAMERA, zoom=1.0, duration_ms=1500)
        assert station.camera.true_pose()[2] > 1.5
    moves = moves_of(station)
    restart(station)
    if where == "there":
        station.pass_time(60)
        assert moves_of(station) == moves and close.there()
        assert station.map.status()["position"]["state"] == "known"
        assert station.follower.status()["state"] == "overview"
        begin_at(close)
        return
    assert close.comes()
    assert presets(station) == 0


def begin_at(close: Waiting) -> None:
    pan, tilt, zoom = close.station.camera.true_pose()
    sits(close.station, 30, where=(pan + 4 / zoom, tilt))
    assert close.station.pass_time(
        15, until=lambda: close.station.driver.following_bird
    )


def test_from_home_it_does_not_go_home_first(close, monkeypatch):
    station = close.station
    assert at_home(station)
    station.pass_time(5)
    runner = station.driver._ready_controller().runner
    monkeypatch.setattr(runner, "go_home", lambda *_a, **_k: pytest.fail("not needed"))
    station.map.drive_home()
    assert station.driver.wait(60) and close.there()


def test_with_an_unknown_position_it_does(close, monkeypatch):
    station = close.station
    station.map.note_command(CAMERA)
    runner = station.driver._ready_controller().runner
    homes: list[int] = []
    go_home = runner.go_home
    monkeypatch.setattr(
        runner, "go_home", lambda *a, **k: homes.append(1) or go_home(*a, **k)
    )
    station.map.drive_home()
    assert station.driver.wait(60) and close.there() and homes == [1]


def test_with_following_by_the_map_switched_off(close):
    """The choice counts there as well, and the usual following does not zoom in."""
    station = close.station
    change(station, follow_with_map=False)
    turn(station)
    assert close.comes() and presets(station) == 0
    restart(station)
    station.pass_time(40)
    assert close.there() and presets(station) == 0
    pan, tilt, _ = station.camera.true_pose()
    sits(station, 5, where=(pan, tilt))
    station.pass_time(6)
    assert station.follower._zoom_in_locked_until_overview
    assert not any(c.zoom > 0 for _, c in station.worker.commands)
    choose(station, None)
    turn(station)
    assert comes_home(station)
    assert presets(station) == 0, "the wide view is a Home as any other"
    station.map._map.waiting.clear()
    turn(station)
    station.pass_time(60)
    assert presets(station) == 1, "without a choice the preset, as ever"


# ------------------------------------------------------------------- Stop and birds
@pytest.mark.parametrize("moving", [True, False], ids=["moving", "resting"])
@pytest.mark.parametrize("phase", ["home", "onward", "zooming"])
def test_stop_ends_it_at_once_and_nothing_starts_by_itself(close, phase, moving):
    station = close.station
    turn(station)
    seen: list[int] = []

    def now() -> bool:
        if station.link.moving != moving or not station.driver._grip.moves:
            return False
        if phase == "home":
            return not going(station)
        zoomed = station.camera.true_pose()[2] > 1.3
        return going(station) and zoomed == (phase == "zooming")

    def stop() -> None:
        assert ptz_map_service.stop_drive(station.map) is None
        seen.append(moves_of(station))
        assert not station.link.moving

    done = on_the_way(station, stop, now)
    station.pass_time(3)
    assert station.pass_time(200, until=lambda: bool(done))
    ended(station)
    assert drive_of(station)["text"] == "Stopped"
    station.pass_time(12)
    assert moves_of(station) == seen[0]
    assert close.comes(), "it returns some time later, as after any Stop"
    assert presets(station) == 0


@pytest.mark.parametrize("kind", ["follow", "patrol"])
def test_stop_on_the_way_on_after_a_bird_or_a_patrol(close, kind):
    station = close.station
    done = on_the_way(
        station,
        lambda: ptz_core.stop(CAMERA),
        lambda: going(station) and station.driver._drive.kind == kind,
    )
    if kind == "follow":
        begin(station)
        station.pass_time(15)
        station.bird = None
    else:
        add_place(station)
        station.map.set_patrol(True)
        make_due(station)
    assert station.pass_time(900, until=lambda: bool(done))
    ended(station)
    assert station.driver._drive.outcome == "stopped"
    moves = moves_of(station)
    station.pass_time(12)
    assert moves_of(station) == moves


@pytest.mark.parametrize("kind", ["return", "follow"])
def test_a_bird_on_the_way_there_waits_until_the_camera_is_there(close, kind):
    station = close.station
    where = (close.truth[0] + 1, close.truth[1])
    done = on_the_way(
        station,
        lambda: sits(station, where=where),
        lambda: going(station) and station.driver._drive.kind == kind,
    )
    if kind == "return":
        turn(station)
    else:
        begin(station)
        station.pass_time(15)
        station.bird = None
    assert station.pass_time(300, until=lambda: bool(done))
    way = station.driver._drive
    assert way.kind == kind
    station.driver.wait(60)
    assert way.waiting == "there" and close.there()
    assert not station.worker.commands
    assert station.pass_time(20, until=lambda: station.driver.following_bird)


def test_a_bird_ends_the_way_of_a_patrol_with_the_right_zoom(make_station, monkeypatch):
    """As in every part of a patrol, a bird comes first."""
    needs_following()
    station = make_station(watch=True, detector=FAST)
    close = Waiting(station, 4.0)
    add_place(station)
    controller = station.driver._controller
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
        if station.bird is None and zoomed and going(station):
            sits(station, 30, where=close.truth[:2])
        while station.map.follow._starting and station.driver.patrolling:
            threading.Event().wait(0.001)

    station.link._on_tick = ticking
    station.map.set_patrol(True)
    make_due(station)
    assert station.pass_time(900, until=lambda: bool(told))
    zoom, truth = told[0]
    assert zoom is None or zoom == pytest.approx(truth, rel=0.1)
    assert close.comes(400)


def test_the_way_on_is_no_time_spent_on_the_bird(close):
    station = close.station
    begin(station)
    station.pass_time(20)
    station.bird = None
    assert station.pass_time(200, until=lambda: going(station))
    spent = station.driver.followed_sec
    station.driver.wait(60)
    assert station.driver.followed_sec == pytest.approx(spent, abs=1)


# --------------------------------------------------------------------- not reached
@pytest.mark.parametrize("why", ["error", "elsewhere", "raises"])
def test_a_place_that_is_not_found_costs_one_way_back_and_no_loop(
    close, monkeypatch, why
):
    station = close.station
    controller = station.driver._ready_controller()
    tried: list[float] = []

    def lost(_name: str, **_start: Any) -> dict[str, Any]:
        tried.append(station.now)
        controller.rig.driver.pulse(pan=1, duration_ms=1500)
        if why == "raises":
            raise RuntimeError("no picture")
        if why == "error":
            return {"error": "place not found at the widest zoom"}
        return {"in_frame": False, "final": {"in_frame": False}}

    monkeypatch.setattr(controller, "go_to", lost)
    station.map.drive_home()
    assert station.driver.wait(60)
    assert at_home(station)
    text = "Home not reached, at the wide view of the map"
    assert drive_of(station)["text"] == text
    moves = moves_of(station)
    station.pass_time(300)
    assert len(tried) == 1 and moves_of(station) == moves
    assert presets(station) == 0
    monkeypatch.undo()
    monkeypatch.setattr("core.ptz_map_drive.close_ups_supported", lambda: True)
    use_camera_of(station, monkeypatch)
    turn(station)
    assert close.comes(), "the next way home tries again"


def use_camera_of(station: FollowStation, monkeypatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr("core.ptz_map_places.close_ups_supported", lambda: True)
    clock = SimpleNamespace(monotonic=lambda: station.now)
    monkeypatch.setattr(ptz_owner, "time", clock)
    monkeypatch.setattr(ptz_core, "_get_cached_client", lambda _id: station.link)


def test_if_home_fails_too_the_preset_is_used_once(close, monkeypatch):
    station = close.station
    controller = station.driver._ready_controller()
    turn(station)
    monkeypatch.setattr(controller, "go_to", lambda *_a, **_k: {"error": "not found"})
    go_home, homes = controller.go_home, []

    def once(**start: Any) -> dict[str, Any]:
        homes.append(1)
        return go_home(**start) if len(homes) == 1 else {"ok": False}

    monkeypatch.setattr(controller, "go_home", once)
    station.pass_time(300)
    assert presets(station) == 1 and len(homes) == 2


def test_a_first_move_that_ends_eight_degrees_off_is_corrected(close):
    """A map with a break: what is calculated across it is off by several degrees."""
    from image_guided_ptz.drivers.simulated import _Segment

    station = close.station
    turn(station)
    pushed: list[float] = []

    def push() -> None:
        now = station.now
        station.camera.segments.append(_Segment(now, now + 0.5, (16.0, 0.0, 0.0)))
        pushed.append(now)

    on_the_way(station, push, lambda: going(station) and station.link.moving)
    assert close.comes(300) and pushed
    assert station.driver._drive.waiting == "there"
    assert station.map.status()["position"]["state"] == "known"


# --------------------------------------------------------------------- the choice
def falls_back(station: FollowStation) -> None:
    assert station.map.status()["waiting_place"] is None
    turn(station)
    assert comes_home(station)
    assert station.driver._drive.waiting is None
    assert drive_of(station)["text"] == "At Home"


@pytest.mark.parametrize(
    "why", ["deleted", "deleted by the package", "blocked", "home"]
)
def test_without_a_usable_place_it_is_the_home_view(close, monkeypatch, why):
    station = close.station
    if why == "deleted":
        station.map.remove_place(close.id)
        assert station.map._map.waiting.place is None
    elif why == "deleted by the package":
        station.map._map.controller.remove_place(close.id)
    elif why == "blocked":
        monkeypatch.setattr("core.ptz_map_places.close_ups_supported", lambda: False)
        with pytest.raises(DriveRefused, match="close_up_unproven"):
            choose(station, close.id)
    else:
        choose(station, None)
    falls_back(station)


def test_another_map_does_not_know_it(close, tmp_path):
    station = close.station
    other = build_setup(tmp_path / "other", 5, zoom_timing=True, home=(2.0, -8.0))
    data = json.loads((other / "map" / "map.json").read_text())
    data["note"] = "another map"
    (other / "map" / "map.json").write_text(json.dumps(data))
    station.offer(other, "other")
    turn(station)
    station.map.use_setup(CAMERA, "other")
    assert station.map.status()["waiting_place"] is None
    assert not station.map.follow.has_home(CAMERA)
    assert not station.driver.waits()


@pytest.mark.parametrize(
    "content", ["", "{", "[]", '{"place": 7}', '{"map_id": 1, "place": "perch"}']
)
def test_a_damaged_file_is_no_choice(close, content):
    station = close.station
    file = station.map._waiting_file(station.map._map.camera_key)
    assert WaitingChoice(file, view_id(station)).place == close.id
    file.write_text(content)
    station.map._drop_map()
    assert not station.map._has_home(CAMERA)
    station.map.refresh_map()
    assert station.map.status()["waiting_place"] is None


def test_choosing_does_not_move_the_camera(close):
    station = close.station
    moves = moves_of(station)
    choose(station, None)
    choose(station, close.id)
    station.pass_time(120)
    assert moves_of(station) == moves
    with pytest.raises(DriveRefused, match="no_place"):
        choose(station, "nowhere")
    assert station.map.status()["waiting_place"] == close.id


def test_an_unfinished_setup_keeps_its_start_view(close, monkeypatch):
    station = close.station
    turn(station)
    monkeypatch.setattr(station.map.builder, "keeps_view", lambda: True)
    station.map.drive_home()
    assert station.driver.wait(60)
    assert at_home(station) and drive_of(station)["waiting"] is None


# --------------------------------------------------------------- the current view
def test_the_current_view_is_saved_and_the_zoom_stays_the_same(station):
    from image_guided_ptz.stages.places import ALIGNED_MAX_LN_SCALE

    turn(station)
    ptz_core.continuous_move(CAMERA, zoom=1.0, duration_ms=1800)
    station.follower.notify_manual_drive()
    station.pass_time(2)
    before = station.camera.true_pose()
    assert before[2] > 1.8
    station.map.wait_at_current_view(view_id(station))
    assert station.driver.wait(60)
    after = station.camera.true_pose()
    # The package's own tolerance for the zoom of a place.
    assert abs(math.log(after[2] / before[2])) <= ALIGNED_MAX_LN_SCALE
    assert angle_between(before[:2], after[:2]) <= 1.5 / before[2]
    status = station.map.status()
    assert [p["name"] for p in status["places"]] == ["Waiting place"]
    assert status["waiting_place"] == status["places"][0]["id"]
    assert status["places"][0]["interval_min"] is None
    assert drive_of(station)["text"] == "Saved. This view is Home now."
    moves = moves_of(station)
    station.pass_time(120)
    assert moves_of(station) == moves, "it is there already"
    turn(station, pan=-1.0)
    assert station.pass_time(
        200,
        until=lambda: (
            not station.driver.active
            and abs(math.log(station.camera.true_pose()[2] / before[2])) < 0.1
            and angle_between(station.camera.true_pose()[:2], before[:2])
            <= 2.5 / before[2]
        ),
    )


def test_a_new_current_view_replaces_the_old_one_and_keeps_its_schedule(station):
    station.map.wait_at_current_view(view_id(station))
    assert station.driver.wait(60)
    (first,) = station.map.status()["places"]
    schedule = {"interval_min": 30, "window": "08:00-16:00", "dwell_s": 180.0}
    station.map.update_place(first["id"], schedule)
    turn(station)
    station.map.wait_at_current_view(view_id(station))
    assert station.driver.wait(60)
    (second,) = station.map.status()["places"]
    assert second["id"] == first["id"] and abs(second["x"] - first["x"]) > 0.02
    assert (second["interval_min"], second["dwell_s"]) == (30, 180.0)
    assert second["window"] == ["08:00", "16:00"]


def test_a_view_that_cannot_be_saved_keeps_the_old_choice(close, monkeypatch):
    from image_guided_ptz.stages.places import PlaceError

    def fails(*_args: Any, **_kwargs: Any) -> None:
        raise PlaceError("the view does not localize on the map")

    station = close.station
    controller = station.driver._ready_controller()
    monkeypatch.setattr(controller, "add_place_here", fails)
    station.map.wait_at_current_view(view_id(station))
    assert station.driver.wait(60)
    assert drive_of(station)["outcome"] == "no_start"
    assert station.map.status()["waiting_place"] == close.id


# ------------------------------------------------------ photos, areas, statistics
def test_photos_areas_and_statistics_know_the_close_up(close, monkeypatch):
    station = close.station
    station.map.drive_home()
    assert station.driver.wait(60)
    station.pass_time(60)
    fields = station.map.photo_fields(1.7e9 + station.now - 5)
    pan, tilt, zoom = station.camera.true_pose()
    assert fields["ptz_position_state"] == "known"
    assert fields["ptz_zoom"] == pytest.approx(zoom, rel=0.05)
    found = (fields["ptz_pan"], fields["ptz_tilt"])
    # The map itself is up to a degree off here.
    assert angle_between(found, (pan, tilt)) <= 1.5
    asked: list[Any] = []
    alarms = station.map._map.alarms
    monkeypatch.setattr(type(alarms), "any_active", True)
    monkeypatch.setattr(alarms, "covers", lambda *a: asked.append(a) or True)
    assert station.map.is_false_alarm_area(
        1.7e9 + station.now - 5, (0.4, 0.4, 0.1, 0.1)
    )
    assert asked[0][0][2] == pytest.approx(zoom, rel=0.05)
    station.map._save_open_view()
    from utils.db.ptz_views import fetch_view_intervals

    with station.connect() as conn:
        rows = [dict(r) for r in fetch_view_intervals(conn, view_id(station), None)]
    assert rows[-1]["zoom"] == pytest.approx(zoom, rel=0.05)


def test_a_view_beside_the_place_is_located_where_it_truly_is(close):
    """Not at the place: the comparison says how far off it is, and how much closer."""
    station = close.station
    current = station.map._map
    pose = current.driver._place_pose(current.controller, close.id)
    offset = (pose[0] - close.truth[0], pose[1] - close.truth[1])
    for dpan, dtilt, factor in ((2.0, 0.0, 1.0), (0.0, -1.0, 1.1), (-2.0, 1.0, 0.93)):
        pan, tilt = close.truth[0] + dpan, close.truth[1] + dtilt
        zoom = close.truth[2] * factor
        frame = station.camera.world.render(pan, tilt, zoom)
        found = station.map._seen_waiting(
            current.controller, current.view, current.waiting, frame
        )
        assert found is not None
        shown = (found["pan"] - offset[0], found["tilt"] - offset[1])
        assert angle_between(shown, (pan, tilt)) < 0.4, (dpan, dtilt)
        assert found["zoom"] == pytest.approx(zoom, rel=0.03)
    frame = station.camera.world.render(*close.truth[:2], 1.0)
    assert not station.map._seen_waiting(
        current.controller, current.view, current.waiting, frame
    )
    frame = station.camera.world.render(-20.0, -14.0, 3.0)
    assert not station.map._seen_waiting(
        current.controller, current.view, current.waiting, frame
    )
    assert not station.map._seen_waiting(
        current.controller, current.view, current.waiting, np.full_like(frame, 128)
    )


def test_without_a_choice_nothing_is_written_or_compared(station, monkeypatch):
    monkeypatch.setattr(
        ptz_map_core, "locate_by_place", lambda *_a: pytest.fail("compared")
    )
    station.map.drive_home()
    assert station.driver.wait(60)
    turn(station)
    assert comes_home(station)
    assert drive_of(station)["waiting"] is None
    assert station.driver.waits() is None
    assert not station.map._waiting_file(station.map._map.camera_key).exists()


# ------------------------------------------------------- found in the first review
def test_a_lens_that_does_not_zoom_in_is_not_there(close, monkeypatch):
    station = close.station
    start = station.link.start_continuous

    def stuck(**velocity: float) -> Any:
        if velocity.get("zoom", 0) > 0:
            velocity["zoom"] = 0.0
        return start(**velocity)

    monkeypatch.setattr(station.link, "start_continuous", stuck)
    station.map.drive_home()
    assert station.driver.wait(120)
    assert at_home(station)
    text = "Home not reached, at the wide view of the map"
    assert drive_of(station)["text"] == text


@pytest.mark.parametrize("scale", [0.34, 0.85, 1.2])
def test_in_frame_with_another_zoom_is_not_there(close, monkeypatch, scale):
    station = close.station
    final = {"in_frame": True, "dx": 0.0, "dy": 0.0, "scale": scale}
    controller = station.driver._ready_controller()
    monkeypatch.setattr(controller, "go_to", lambda *_a, **_k: {"final": final})
    station.map.drive_home()
    assert station.driver.wait(60)
    assert drive_of(station)["waiting"] == "missed" and at_home(station)


def zoomed_view(station: FollowStation, pan: float = 1.0) -> None:
    turn(station, pan=pan)
    ptz_core.continuous_move(CAMERA, zoom=1.0, duration_ms=1800)
    station.follower.notify_manual_drive()
    station.pass_time(2)


@pytest.mark.parametrize("older", [False, True])
@pytest.mark.parametrize("leg", ["out", "back"])
def test_stop_while_the_current_view_is_saved_changes_nothing(station, older, leg):
    if older:
        station.map.wait_at_current_view(view_id(station))
        assert station.driver.wait(60)
        zoomed_view(station)
    else:
        zoomed_view(station)
    folder = station.map._map.controller.store.data_dir
    before = station.map.status()
    kept = {p: p.read_bytes() for p in (folder / "places").glob("*.jpg")}
    wide: list[int] = []

    def now() -> bool:
        zoom = station.camera.true_pose()[2]
        if zoom < 1.05:
            wide.append(1)
        return zoom < 1.6 if leg == "out" else bool(wide) and zoom > 1.25

    done = on_the_way(station, lambda: ptz_core.stop(CAMERA), now)
    station.map.wait_at_current_view(view_id(station))
    assert station.driver.wait(60) and done
    after = station.map.status()
    assert drive_of(station)["text"] == "Stopped"
    assert after["waiting_place"] == before["waiting_place"]
    assert after["places"] == before["places"]
    assert {p: p.read_bytes() for p in (folder / "places").glob("*.jpg")} == kept


def test_stop_in_the_correcting_visit_changes_nothing(close, monkeypatch):
    station = close.station
    zoomed_view(station)
    controller = station.driver._ready_controller()
    save = controller.add_place_here

    def not_back(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {**save(*args, **kwargs), "return": {"ok": False}}

    monkeypatch.setattr(controller, "add_place_here", not_back)
    done = on_the_way(station, lambda: ptz_core.stop(CAMERA), lambda: going(station))
    station.map.wait_at_current_view(view_id(station))
    assert station.driver.wait(60) and done
    status = station.map.status()
    assert [p["name"] for p in status["places"]] == ["Perch"]
    assert status["waiting_place"] == close.id


def darken(station: FollowStation, patch: pytest.MonkeyPatch) -> None:
    world = station.camera.world
    render = world.render
    patch.setattr(
        world, "render", lambda *a, **k: (render(*a, **k) * 0.03).astype(np.uint8)
    )


@pytest.mark.parametrize("auto", [True, False], ids=["auto", "auto off"])
@pytest.mark.parametrize("there", [True, False], ids=["there", "elsewhere"])
def test_a_restart_in_the_dark_waits_for_light(close, there, auto):
    station = close.station
    if there:
        station.map.drive_home()
        assert station.driver.wait(60)
        station.pass_time(5)
    if not auto:
        change(station, enabled=False)
    with pytest.MonkeyPatch.context() as night:
        darken(station, night)
        moves = moves_of(station)
        restart(station)
        station.pass_time(1500)
        assert moves_of(station) == moves and presets(station) == 0
    assert close.comes(700), "in the morning"
    station.pass_time(60)
    assert presets(station) == 0
    if there:
        assert moves_of(station) == moves
    assert station.follower.status()["state"] == "overview"


def test_a_first_try_at_dawn_that_fails_is_repeated_once(close, monkeypatch):
    station = close.station
    tried: list[float] = []

    def missed(_controller: Any, _before: Any) -> tuple[str, None]:
        tried.append(station.now)
        return "home_missed", None

    with pytest.MonkeyPatch.context() as night:
        darken(station, night)
        restart(station)
        station.pass_time(100)
    monkeypatch.setattr(station.driver, "_drive_to_rest", missed)
    station.pass_time(500)
    assert len(tried) == 1 and presets(station) == 0
    station.pass_time(400)
    assert len(tried) == 2 and presets(station) == 1
    assert tried[1] - tried[0] >= 600


def test_a_restart_in_the_dark_without_a_choice_uses_the_preset(station):
    with pytest.MonkeyPatch.context() as night:
        darken(station, night)
        restart_without_choice(station)
        station.pass_time(300)
        assert presets(station) == 1


def restart_without_choice(station: FollowStation) -> None:
    change(station, follow_with_map=True)
    restart(station)


@pytest.mark.parametrize("what", ["stop", "move"])
def test_the_user_wins_over_the_return_that_waits_for_light(close, what):
    station = close.station
    change(station, enabled=False)
    with pytest.MonkeyPatch.context() as night:
        darken(station, night)
        restart(station)
        station.pass_time(100)
        if what == "stop":
            ptz_core.stop(CAMERA)
            station.follower.notify_manual_drive()
        else:
            turn(station)
        station.pass_time(100)
    moves = moves_of(station)
    station.pass_time(2000)
    assert moves_of(station) == moves and presets(station) == 0


def test_a_patrol_that_ends_in_the_dark_does_not_go_on(close, monkeypatch):
    station = close.station
    controller = station.driver._ready_controller()
    monkeypatch.setattr(
        controller,
        "run_patrol",
        lambda *_a, **_k: {"reason": "too dark", "position": "home"},
    )
    controller.runner.last_pose = None
    controller.expect_pose(0.0, 0.0, 1.0)
    monkeypatch.setattr(controller, "go_to", lambda *_a, **_k: pytest.fail("went on"))
    station.driver.patrol([close.id], on_visit=lambda _ok: None, on_end=lambda _o: None)
    assert station.driver.wait(60)
    drive = drive_of(station)
    assert (drive["outcome"], drive["waiting"]) == ("dark", None)


@pytest.mark.parametrize("what", ["home view", "deleted"])
def test_a_choice_that_changed_on_the_way_is_not_called_the_waiting_place(close, what):
    station = close.station

    def change_it() -> None:
        if what == "deleted":
            station.map.remove_place(close.id)
        else:
            choose(station, None)

    done = on_the_way(station, change_it, lambda: going(station))
    station.map.drive_home()
    assert station.driver.wait(60) and done
    drive = drive_of(station)
    assert drive["waiting"] != "there"
    assert drive["text"] != "At Home"


def test_another_map_id_is_refused(close):
    station = close.station
    with pytest.raises(DriveRefused, match="map_changed"):
        station.map.wait_at_current_view("another")
    for place in (close.id, None):
        with pytest.raises(DriveRefused, match="map_changed"):
            station.map.choose_waiting_place("another", place)
    assert station.map.status()["waiting_place"] == close.id


@pytest.mark.parametrize("why", ["few points", "rotated", "middle not seen"])
def test_a_weak_comparison_is_no_position(close, monkeypatch, why):
    from dataclasses import replace

    from image_guided_ptz.vision.align import FeatureAligner

    station = close.station
    current = station.map._map
    align = FeatureAligner.align

    def weaker(self: Any, *args: Any, **kwargs: Any) -> Any:
        found = align(self, *args, **kwargs)
        if why == "few points":
            return replace(found, inliers=14)
        if why == "rotated":
            return replace(found, inliers=40, rotation_deg=20.0)
        return replace(found, inliers=40, rotation_deg=0.0)

    pan, tilt, zoom = close.truth
    if why == "middle not seen":
        # 30 % of the picture: more than a quarter, and still much of the same.
        pan += math.degrees(math.atan(0.6 * math.tan(math.radians(35)))) / zoom
    frame = station.camera.world.render(pan, tilt, zoom)

    def seen() -> dict[str, Any] | None:
        return station.map._seen_waiting(
            current.controller, current.view, current.waiting, frame
        )

    if why != "middle not seen":
        assert seen() is not None
    monkeypatch.setattr(FeatureAligner, "align", weaker)
    assert seen() is None
