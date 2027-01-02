"""Home by a camera preset: only the picture counts, and the map stays the way out."""

from __future__ import annotations

import json
import os
import random
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("image_guided_ptz")

from core import ptz_core, ptz_owner, ptz_preset_brake
from core.ptz_map_geometry import angle_between
from core.ptz_map_position import Position
from core.ptz_map_preset import (
    FAILURES,
    HOMES_KNOWN,
    LOOK_GAP_SEC,
    MAX_PAUSE_SEC,
    PAUSE_SEC,
    REST_SEC,
    SEARCH_TRIES,
    HomeTarget,
    PresetDrive,
    SaveCase,
    SlotMemory,
    all_slots,
    may_save,
    next_slot,
)
from tests.ptz_follow_sim import CAMERA, FollowStation
from tests.ptz_map_sim import SimPresets
from tests.test_ptz_map_follow import (
    add_place,
    begin,
    ended,
    make_due,
    needs_following,
    sits,
)
from tests.test_ptz_map_follow import make_station as make_station  # fixtures
from tests.test_ptz_map_follow import setup as setup
from tests.test_ptz_map_restart import start_anew
from tests.test_ptz_map_waiting import (
    Waiting,
    choose,
    drive_of,
    moves_of,
    on_the_way,
    view_id,
)
from tests.test_ptz_map_waiting import close_ups as close_ups
from tests.test_ptz_map_way_home import change, turn
from tests.test_ptz_map_way_home import presets as overview_presets


@pytest.fixture(autouse=True)
def no_brake():
    ptz_preset_brake.reset_for_tests()
    yield
    ptz_preset_brake.reset_for_tests()


class Home(Waiting):
    """A station with a Home, on a camera with presets."""

    def __init__(self, station: FollowStation, zoom: float = 3.0, **kind: Any) -> None:
        station.link.presets = self.presets = SimPresets(station.link, **kind)
        super().__init__(station, zoom)
        assert self.presets.gotos == self.presets.saves == []

    @property
    def memory(self) -> SlotMemory:
        return self.station.driver._slots

    @property
    def confirmed(self) -> bool:
        return any(kept["confirmed"] for kept in self.memory._data["homes"].values())

    @property
    def name(self) -> str:
        """What the memory calls the Home that is chosen now."""
        driver = self.station.driver
        return driver._home_target(driver._ready_controller()).id

    @property
    def count(self) -> dict[str, float]:
        """Its failures, tries and pauses."""
        return self.memory._count(self.name)

    @property
    def resting(self) -> bool:
        return self.memory.resting(self.name)

    def away(self, pan: float = -1.0, seconds: float = 3.0, zoom: float = 0.0) -> None:
        station = self.station
        ptz_core.continuous_move(CAMERA, pan=pan, duration_ms=int(seconds * 1000))
        if zoom:
            ptz_core.continuous_move(CAMERA, zoom=1.0, duration_ms=int(zoom * 1000))
        station.pass_time(4)

    def back(self) -> tuple[float, int]:
        """Home with the button: seconds, and pulses that were sent."""
        station = self.station
        began, moves = station.now, moves_of(station)
        station.map.drive_home()
        assert station.driver.wait(60)
        ended(station)
        # Turned to Home at once, it may still have to zoom to somebody's view there.
        assert not self.presets.driving or self.presets.pause
        return station.now - began, moves_of(station) - moves

    def learn(self) -> None:
        """The first way home finds and saves the preset, the second proves it."""
        self.away()
        self.back()
        assert self.there() and len(self.presets.saves) == 1
        self.away()
        self.back()
        assert self.there() and self.confirmed


@pytest.fixture
def station(make_station) -> FollowStation:
    needs_following()
    station = make_station(watch=True)
    station.link.presets = SimPresets(station.link)
    station.map._map.driver._drop_controller()
    station.pass_time(20)
    return station


@pytest.fixture
def home(station) -> Home:
    return Home(station)


def renew(station: FollowStation, **kind: Any) -> Home:
    station.driver._drop_controller()
    return Home(station, **kind)


# ----------------------------------------------------------------- the good way
@pytest.mark.parametrize("zoom", [3.0, 1.0], ids=["close-up", "wide place"])
def test_the_preset_is_found_proven_and_then_faster(station, zoom):
    home = Home(station, zoom)
    home.away()
    by_map, _ = home.back()
    assert home.there() and drive_of(station)["text"] == "At Home"
    assert home.presets.gotos == [
        *("32", "1", "32", "1", "32", "1"),  # each look between two witnesses
        "32",  # and once more at Home
    ]
    assert home.presets.saves == ["32"] and not home.confirmed
    home.away()
    by_preset, _ = home.back()
    assert home.there() and home.confirmed
    assert drive_of(station)["text"] == "At Home"
    assert home.presets.saves == ["32"]
    print(f"\nTIME {zoom}: by map {by_map:.0f} s, by preset {by_preset:.0f} s")
    assert by_preset < by_map / 2
    assert station.map.status()["position"]["state"] == "known"
    moves, gotos = moves_of(station), len(home.presets.gotos)
    station.pass_time(120)
    assert (moves_of(station), len(home.presets.gotos)) == (moves, gotos)


def test_every_way_home_uses_it(home):
    station = home.station
    home.learn()
    gotos = len(home.presets.gotos)

    def used() -> bool:
        """Only this one; twice if the gear slack hid Home the first time."""
        nonlocal gotos
        asked, gotos = home.presets.gotos[gotos:], len(home.presets.gotos)
        return set(asked) == {"32"} and len(asked) <= 2

    turn(station)  # the arrows, and nobody presses anything
    assert home.comes()
    assert station.driver._drive.kind == "return"
    assert used()

    begin(station)
    station.pass_time(15)
    station.bird = None
    assert home.comes()
    station.driver.wait(60)
    drive = station.driver._drive
    assert (drive.kind, drive.outcome, drive.waiting) == ("follow", "home", "there")
    assert used()

    add_place(station)
    choose(station, home.id)
    station.map.set_patrol(True)
    make_due(station)
    assert station.pass_time(700, until=lambda: station.driver.patrolling)
    station.driver.wait(60)
    station.map.set_patrol(False)
    assert station.driver._drive.kind == "patrol"
    assert station.driver._drive.outcome == "patrol_done"
    assert home.there() and used()

    home.away()
    assert station.follower.return_to_overview(by_user=True)
    assert home.comes() and used()
    assert overview_presets(station) == 0


def test_the_live_home_button_also_works_with_auto_ptz_off(home, monkeypatch):
    station = home.station
    assert station.follower.status()["home_on_map"]
    home.learn()
    change(station, enabled=False)
    camera = station.active_camera()
    # As in the app: the camera is only the active one while Auto PTZ is on.
    monkeypatch.setattr(station.follower, "_camera_provider", lambda: None)
    monkeypatch.setattr(ptz_core, "find_any_ptz_camera", lambda: camera)
    station.pass_time(5)
    home.away()
    gotos = len(home.presets.gotos)
    assert station.follower.return_to_overview(by_user=True)
    assert home.comes(60) and len(home.presets.gotos) == gotos + 1


def test_switched_off_and_without_a_home_return_moves_nothing(station, monkeypatch):
    camera = station.active_camera()
    monkeypatch.setattr(station.follower, "_camera_provider", lambda: None)
    monkeypatch.setattr(ptz_core, "find_any_ptz_camera", lambda: camera)
    turn(station)
    moves = moves_of(station)
    assert station.follower.return_to_overview(by_user=True) is False
    station.pass_time(5)
    assert not station.driver.active and overview_presets(station) == 0
    assert moves_of(station) == moves


def test_a_choice_that_changed_during_the_preset_drive(home):
    station = home.station
    home.learn()
    home.away()
    on_the_way(station, lambda: choose(station, None), lambda: home.presets.driving)
    station.map.drive_home()
    assert station.driver.wait(60)
    assert drive_of(station)["text"] == "At the Home chosen before, not at the new one"


def test_the_search_after_a_bird_keeps_the_fast_way(station, monkeypatch):
    """A preset that moved nothing leaves the way as it was."""
    home = renew(station, lists_all=False)  # no slot is tried then
    runner = station.driver._ready_controller().runner
    if not hasattr(type(runner), "go_home_from"):
        pytest.skip("this package has one way home")
    begun: list[object] = []
    kind = type(runner)
    way = kind.go_home_from

    def go_home_from(self: Any, rig: Any, at: Any, **options: Any) -> Any:
        begun.append(at)
        return way(self, rig, at, **options)

    station.driver._drop_controller()
    monkeypatch.setattr(kind, "go_home_from", go_home_from)
    sits(station, where=(-8.0, -12.0))
    assert station.pass_time(10, until=lambda: station.driver.following_bird)
    station.pass_time(15)
    station.bird = None
    assert home.comes()
    station.driver.wait(60)
    assert home.presets.gotos == home.presets.saves == []
    assert begun and begun[0] is not None


def test_the_wide_view_chosen_on_purpose_is_a_home_too(station):
    station.map.choose_waiting_place(view_id(station), None)
    status = station.map.status()
    assert status["home_chosen"] and status["waiting_place"] is None
    assert station.follower.status()["home_on_map"] is True
    truth = station.camera.true_pose()
    for _ in range(3):
        turn(station, pan=-1.0, seconds=3)
        station.pass_time(3)
        station.map.drive_home()
        assert station.driver.wait(60)
        assert angle_between(station.camera.true_pose()[:2], truth[:2]) < 2
    assert station.link.presets.saves == ["32"]
    assert station.link.presets.gotos.count("32") == 6


def test_a_bird_and_a_patrol_lead_to_a_wide_home_by_the_preset_too(station):
    station.map.choose_waiting_place(view_id(station), None)
    truth = station.camera.true_pose()
    presets = station.link.presets
    for _ in range(2):
        turn(station, pan=-1.0, seconds=3)
        station.pass_time(3)
        station.map.drive_home()
        assert station.driver.wait(60)
    station.pass_time(10)
    station.bird = None
    for kind in ("follow", "patrol"):
        if kind == "follow":
            begin(station)
            station.pass_time(15)
            station.bird = None
        else:
            add_place(station)
            station.map.set_patrol(True)
            make_due(station)
            assert station.pass_time(700, until=lambda: station.driver.patrolling)
        gotos = len(presets.gotos)
        assert station.pass_time(200, until=lambda: not station.driver.active)
        drive = station.driver._drive
        assert drive.kind == kind and drive.outcome in ("home", "patrol_done")
        assert len(presets.gotos) == gotos + 1
        assert angle_between(station.camera.true_pose()[:2], truth[:2]) < 2


def test_without_a_choice_no_preset_is_touched(station):
    assert not station.map.status()["home_chosen"]
    assert station.follower.status()["home_on_map"] is False
    turn(station)
    station.pass_time(3)
    station.map.drive_home()
    assert station.driver.wait(60)
    assert station.link.presets.gotos == station.link.presets.saves == []


def test_a_camera_without_presets_drives_by_the_map(station):
    home = renew(station, maximum=0)
    for _ in range(2):
        home.away()
        home.back()
        assert home.there()
    assert home.presets.gotos == home.presets.saves == []


# --------------------------------------------------------------- it does not work
@pytest.mark.parametrize("why", ["refused", "ignored", "deleted"])
def test_a_preset_that_moves_nothing_leaves_the_map(home, why):
    station = home.station
    home.learn()
    if why == "deleted":
        del home.presets.stored["32"]
    elif why == "refused":
        home.presets.refuses = True
    else:
        home.presets.ignores = True
    home.away()
    home.back()
    assert home.there() and drive_of(station)["text"] == "At Home"
    if why != "deleted":
        assert home.presets.saves == ["32"] and home.memory.token(home_id(home))
        home.presets.refuses = home.presets.ignores = False
        home.away()
        assert home.back()[0] < 15 and home.there(), "it is still known"
    else:
        assert home.presets.saves == ["32", "32"], "empty again, so it is ours"
        home.away()
        home.back()
        assert home.there() and home.confirmed


@pytest.mark.parametrize(
    ("error", "corrected"),
    [((0.8, -0.6), False), ((0.0, 0.5), False), ((-3.0, 0.0), True)],
)
def test_an_inaccurate_preset(home, error, corrected):
    """Up to the gear slack nothing is done; more is put right by short pulses."""
    home.learn()
    home.presets.error = error
    home.away()
    _, pulses = home.back()
    assert home.there() and home.presets.saves == ["32"]
    assert (0 < pulses <= 6) if corrected else pulses == 0


def test_gear_slack_does_not_cost_the_preset(home):
    """From the other side a close-up is missed by the slack alone."""
    home.learn()
    for turn_to in (1.0, -1.0, 1.0, 1.0):
        home.away(pan=turn_to)
        home.back()
        assert home.there() and home.confirmed
    assert home.presets.saves == ["32"] and not home.resting


@pytest.mark.parametrize(
    "zoom,more", [(1.0, 1.0), (1.0, 1.6), (3.0, 1.0), (3.0, 1.2), (5.0, 1.0)]
)  # with more slack the map does not bring a close-up Home either
def test_with_gear_slack_no_way_home_takes_long_for_ever(
    station, monkeypatch, zoom, more
):
    """A slot that fits from one side only is kept, and pauses."""
    from image_guided_ptz.motion_model import MotionModel

    params, real = station.camera.params, MotionModel.backlash_deg
    station.camera.params = replace(
        params,
        backlash_pan_deg=more * params.backlash_pan_deg,
        backlash_tilt_deg=more * params.backlash_tilt_deg,
    )
    monkeypatch.setattr(MotionModel, "backlash_deg", lambda *a: more * real(*a))
    home = renew(station, zoom=zoom)
    home.away()
    home.back()
    assert home.presets.saves == ["32"]
    by_map = 0
    for i in range(10):
        gotos = len(home.presets.gotos)
        home.away(pan=-1.0 if i % 2 else 1.0, seconds=2 + i % 3)
        _, pulses = home.back()
        asked = home.presets.gotos[gotos:]
        assert home.there() and set(asked) <= {"32"} and len(asked) <= 2
        by_map += pulses > 8
    assert home.presets.saves == ["32"] and home.confirmed
    assert by_map == 0, "the approach from the right side is enough"


def test_a_slot_that_never_fits_from_one_side_pauses(home, monkeypatch):
    """Good from the left and not from the right, not even with the second approach."""
    home.learn()
    monkeypatch.setattr(PresetDrive, "_slack_explains", lambda *_a: True)
    arrived, left = PresetDrive._arrived, [True]
    monkeypatch.setattr(PresetDrive, "_arrived", lambda d: left[0] and arrived(d))
    asked = []
    for i in range(10):
        left[0] = i % 2 == 1
        gotos = len(home.presets.gotos)
        home.away(pan=-1.0 if left[0] else 1.0)
        home.back()
        assert home.there()
        asked.append(home.presets.gotos[gotos:])
    two, one = ["32", "32"], ["32"]
    assert asked == [two, one, two, one, two, [], [], [], [], []]
    assert home.resting and home.presets.saves == ["32"] and home.confirmed


@pytest.mark.parametrize("fault", ["refuses", "ignores"])
def test_after_a_vain_second_approach_no_old_position_is_told(home, monkeypatch, fault):
    """The short turn before it moved the camera."""
    home.learn()
    driver, real, told = home.station.driver, home.station.driver._after_preset, []

    def after(controller: Any, before: Any) -> Any:
        seen = real(controller, before)
        told.append((seen.pose, home.station.camera.true_pose()))
        return seen

    monkeypatch.setattr(driver, "_after_preset", after)
    monkeypatch.setattr(PresetDrive, "_slack_explains", lambda *_a: True)
    monkeypatch.setattr(PresetDrive, "_arrived", lambda _drive: False)
    goto, asked = home.presets.goto, len(home.presets.gotos)

    def once(token: str) -> None:
        setattr(home.presets, fault, len(home.presets.gotos) > asked)
        goto(token)

    monkeypatch.setattr(home.presets, "goto", once)
    home.away()
    home.back()
    assert home.there() and len(told) == 1
    pose, true = told[0]
    assert pose is None or pose == pytest.approx(true, abs=0.5)


def test_a_slot_that_fits_from_one_side_only_pauses_longer_each_time(home):
    now, memory = [1e6], home.memory
    memory._wall = lambda: now[0]
    home.learn()
    name = next(iter(memory._data["homes"]))
    pauses = []
    for _ in range(12):
        if memory.resting(name):
            pauses.append(home.count["until"] - now[0])
            now[0] += pauses[-1] + 1
        memory.missed_by_slack(name)
        if not memory.resting(name):
            memory.worked(name)  # from the other side
    assert pauses[:3] == [3600, 7200, 14400] and memory.token(name) == "32"
    now[0] += 1e6
    for good in range(3):
        assert home.count["pauses"], good
        memory.worked(name)
    assert home.count["pauses"] == home.count["failures"] == 0


def test_a_view_that_is_not_home_is_somebody_elses(home):
    """Another view was stored there. It is not overwritten; Home gets a new slot."""
    home.learn()
    foreign = home.presets.stored["32"] = (-20.0, -20.0, 1.0)
    home.away(pan=1.0, seconds=4)
    home.back()
    assert home.there()
    assert home.presets.stored["32"] == foreign
    for turn_to in (-1.0, 1.0, -1.0):  # once may be a bird in front of the lens
        home.away(pan=turn_to)
        home.back()
        assert home.there()
    assert home.presets.saves == ["32", "31"] and home.confirmed
    assert home.presets.stored["32"] == foreign


def test_a_camera_that_ends_far_off_every_time_rests_its_preset(home):
    home.presets.error = (25.0, 0.0)
    gotos = []
    for _ in range(14):
        home.away()
        home.back()
        assert home.there()
        gotos.append(len(home.presets.gotos))
    assert home.resting
    assert gotos[-1] == gotos[-2], "it is not tried any more for a while"


def test_slots_that_do_not_store_are_left_soon(station):
    home = renew(station, stores_up_to=10)
    for _ in range(14):
        home.away()
        home.back()
        assert home.there()
        if home.confirmed:
            break
    assert home.presets.saves == ["32", "16", "8"]
    assert home.confirmed


def test_with_all_slots_used_none_is_overwritten(station):
    home = renew(station, maximum=6)
    theirs = views(range(1, 7))
    home.presets.stored = dict(theirs)
    for _ in range(SEARCH_TRIES + 1):
        home.away(pan=1.0, seconds=4)
        home.back()
        assert home.there()
    assert home.presets.stored == theirs and home.presets.saves == []
    assert home.resting


def views(slots: Iterable[int]) -> dict[str, tuple[float, float, float]]:
    """Presets of the user, none of them near Home."""
    return {str(n): (-30.0 + 4 * (n % 7), -20.0, 1.0) for n in slots}


def home_id(home: Home) -> str:
    driver = home.station.driver
    return driver._home_target(driver._ready_controller()).id


@pytest.mark.parametrize("phase", ["refuses", "ignores"])
@pytest.mark.parametrize("known", [True, False], ids=["overview", "no overview"])
def test_a_camera_that_obeys_no_preset_for_a_while(station, phase, known):
    """Every preset of the user looks free then, from every view."""
    home = renew(station, maximum=6)
    theirs = home.presets.stored = views(range(2, 7))
    if known:
        theirs["1"] = (0.0, -20.0, 1.0)
    else:
        home.presets.kept = []
    theirs = dict(theirs)
    for obeys in (False, True):
        setattr(home.presets, phase, not obeys)
        home.count.update(until=0.0, tried=0)
        for _ in range(4):
            home.away(pan=1.0, seconds=4)
            home.back()
            assert home.there() and home.presets.stored == theirs
    # It is full, or has nothing to prove a free slot by.
    assert home.presets.saves == []


# -------------------------------------------- only cameras that list all their slots
@pytest.mark.parametrize("phase", ["obeys", "refuses", "ignores"])
@pytest.mark.parametrize("listed", ["none", "some", "used"])
def test_a_camera_that_does_not_list_every_slot_drives_by_the_map(
    station, monkeypatch, phase, listed
):
    """Its list may miss a preset stored with the maker's app."""
    home = renew(station, lists_all=False)
    theirs = home.presets.stored = everywhere()
    theirs = dict(theirs)
    if phase != "obeys":
        setattr(home.presets, phase, True)
    if listed != "used":
        tokens = [] if listed == "none" else [str(n) for n in range(1, 32)]
        monkeypatch.setattr(home.presets, "tokens", lambda: tokens)
    else:
        del home.presets.stored["32"], theirs["32"]
    for _ in range(3):
        home.away()
        home.back()
        assert home.there() and home.presets.stored == theirs
    assert home.presets.gotos == home.presets.saves == []


def test_a_list_that_is_short_once_costs_nothing(home, monkeypatch):
    home.learn()
    tokens = home.presets.tokens
    monkeypatch.setattr(home.presets, "tokens", lambda: ["1", "2"])
    home.away()
    assert home.back()[0] < 15 and home.there(), "the saved one stays in use"
    new_view(home, 4.0)
    gotos = len(home.presets.gotos)
    home.away()
    home.back()
    assert home.there() and len(home.presets.gotos) == gotos, "no search"
    monkeypatch.setattr(home.presets, "tokens", tokens)
    home.away()
    home.back()
    assert home.there() and home.presets.saves == ["32", "31"]


def test_a_list_that_gets_short_before_saving_saves_nothing(home, monkeypatch):
    tokens = home.presets.tokens
    monkeypatch.setattr(
        home.presets, "tokens", lambda: [] if home.presets.gotos else tokens()
    )
    home.away()
    home.back()
    assert home.there() and home.presets.gotos and home.presets.saves == []


def test_only_a_listed_slot_is_ever_saved_to(station, monkeypatch):
    """Whatever the camera lists, declares and answers, no SetPreset goes out without
    a token, and none for a number that is not in a complete list."""
    rnd = random.Random(int(os.environ.get("PTZ_TEST_SEED", "0")))
    home = renew(station)
    presets = home.presets
    listed: list[str] = []
    sent: list[str] = []
    answers = [None, "1", "", "99", "same"]

    def tokens() -> list[str]:
        kind = rnd.choice(("all", "all", "all", "short", "random", "none"))
        numbers = {
            "all": range(1, max(presets.count, 32) + 1),
            "short": range(1, rnd.randrange(1, 32)),
            "random": rnd.sample(range(1, 40), 20),
            "none": [],
        }[kind]
        listed[:] = [str(n) for n in numbers]
        return list(listed)

    def save(_name: str, token: str) -> str | None:
        assert token and token in listed
        assert {str(n) for n in range(1, min(presets.count, 32) + 1)} <= set(listed)
        sent.append(token)
        answer = rnd.choice(answers)
        return token if answer == "same" else answer

    monkeypatch.setattr(presets, "tokens", tokens)
    monkeypatch.setattr(presets, "save", save)
    for _ in range(40):
        presets.count = rnd.choice((0, 5, 20, 32, 255, 300))
        home.memory._data.update(rests={}, homes={}, used=[], not_storing=[])
        home.away(rnd.choice((-1.0, 1.0)))
        home.back()
    assert len(sent) >= 3


def test_no_preset_is_stored_without_a_token(monkeypatch):
    monkeypatch.setattr(ptz_core, "_get_cached_client", lambda _camera: pytest.fail())
    with pytest.raises(ValueError, match="named slot"):
        ptz_core.PresetAccess(CAMERA).save("Home", "")


@pytest.mark.parametrize("overview", ["none", "deleted"])
def test_without_a_working_preset_nothing_is_ever_saved(station, overview):
    """However long: a camera may ignore its presets for more than a day."""
    home = renew(station)
    if overview == "none":
        home.presets.kept = []
    home.presets.ignores = True
    theirs = home.presets.stored = views(range(2, 33))
    now = [1_000_000.0]
    home.memory._wall = lambda: now[0]
    for _ in range(4):
        home.away()
        home.back()
        assert home.there()
        now[0] += 50 * 3600
    assert home.presets.saves == [] and home.presets.stored == theirs


def test_a_preset_like_home_survives_a_start_that_is_not_recognized(home, monkeypatch):
    """The camera stands at Home already, but the first picture does not tell."""
    station = home.station
    home.presets.stored["32"] = theirs = home.truth
    home.away()
    home.back()
    assert home.there() and home.presets.saves == []
    look, blind = PresetDrive._locate, [True]

    def first_is_blind(self: Any, *args: Any) -> Any:
        return None if blind and blind.pop() else look(self, *args)

    monkeypatch.setattr(PresetDrive, "_locate", first_is_blind)
    go, unknown = station.driver._drive_to_rest, Position("unknown", "moving")
    monkeypatch.setattr(station.driver, "_drive_to_rest", lambda c, _: go(c, unknown))
    home.back()
    assert home.there() and not blind
    # It zoomed out to find itself, and may have looked at the next slot from there.
    assert "32" not in home.presets.saves and home.presets.stored["32"] == theirs


@pytest.mark.parametrize("zoom", [1.2, 1.5, 0.7])
def test_a_view_near_home_in_our_slot_is_somebody_elses(home, zoom):
    """The same direction, and nearly the same picture."""
    home.learn()
    pan, tilt, before = home.presets.stored["32"]
    home.presets.stored["32"] = theirs = (pan, tilt, before * zoom)
    for turn_to in (-1.0, 1.0) * 3:
        home.away(pan=turn_to)
        home.back()
        assert home.there() and home.presets.stored["32"] == theirs
    assert home.confirmed and home.memory.token(home_id(home)) == "31"


def test_a_camera_that_ignores_obeys_and_ignores_again(home, monkeypatch):
    """Within one way home, at every pair of moments."""
    goto, asked, phases = home.presets.goto, [0], [(0, 0)]

    def changing(token: str) -> None:
        asked[0] += 1
        obeys_from, obeys_to = phases[0]
        home.presets.ignores = not obeys_from <= asked[0] <= obeys_to
        goto(token)

    monkeypatch.setattr(home.presets, "goto", changing)
    for obeys_from in range(1, 5):
        for obeys_to in range(obeys_from, 8):
            home.presets.saves.clear()
            home.memory._data.update(used=[], rests={})
            home.away()
            # What the camera sees where the way begins: it moves nothing there.
            theirs = home.station.camera.motor_pose()
            home.presets.stored = {"1": (0.0, -20.0, 1.0), "32": theirs}
            asked[0], phases[0] = 0, (obeys_from, obeys_to)
            home.back()
            assert home.there() and home.presets.saves == [], phases


def new_view(home: Home, pan: float) -> None:
    """The same as "Use the current view" somewhere else."""
    station = home.station
    station.map.drive_to(view_id(station), *station.map._map.view.to_fraction(pan, -9))
    assert station.driver.wait(60)
    station.map.wait_at_current_view(view_id(station))
    assert station.driver.wait(60)
    home.truth = station.camera.true_pose()


def full(station: FollowStation) -> Home:
    """5 and 4 are ours, for two former Homes; the user has the others."""
    home = renew(station, maximum=5)
    home.presets.stored = views((1, 2, 3))
    for pan in (12.0, -12.0):
        new_view(home, pan)
        home.away()
        home.back()
        assert home.there()
    assert home.presets.saves == ["5", "4"]
    new_view(home, 4.0)
    return home


def returns(home: Home, times: int) -> None:
    for i in range(times):
        home.away(pan=1.0 if i % 2 else -1.0)
        home.back()
        assert home.there()


@pytest.mark.parametrize("when", ["never", "before", "on the way"])
def test_a_slot_of_a_former_home_is_not_overwritten(station, monkeypatch, when):
    """It may be the user's by now, even if it was still ours a moment ago."""
    home = full(station)
    kept, theirs = home.presets.stored, (-22.0, -18.0, 1.0)
    if when == "before":
        kept["5"] = theirs
    if when == "on the way":

        def store(_drive: PresetDrive) -> None:
            kept["5"] = kept["4"] = theirs

        before_keeping(monkeypatch, store)
    before = dict(kept)
    returns(home, 6)
    assert home.presets.saves == ["5", "4"]
    if when != "on the way":
        assert kept == before
    else:
        assert kept["5"] == kept["4"] == theirs


def test_a_deleted_slot_of_a_former_home_is_free(station):
    home = full(station)
    theirs = dict(home.presets.stored)
    del theirs["5"], home.presets.stored["5"]
    returns(home, 4)
    assert home.presets.saves == ["5", "4", "5"] and home.confirmed
    assert theirs.items() <= home.presets.stored.items()


def four_homes(station: FollowStation) -> Home:
    """The wide view and three others have the four presets of the app."""
    home = renew(station)
    choose(station, None)
    home.away(seconds=6)
    home.back()
    for pan in (12.0, -12.0, 4.0):
        new_view(home, pan)
        returns(home, 1)
    assert home.presets.saves == ["32", "31", "30", "29"]
    return home


def looks_at_own(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    looks: list[str] = []
    look = PresetDrive._try_own

    def seen(drive: PresetDrive, slot: Any) -> bool:
        looks.append(slot.token)
        return look(drive, slot)

    monkeypatch.setattr(PresetDrive, "_try_own", seen)
    return looks


def test_with_four_former_homes_each_is_looked_at_once(station, monkeypatch, caplog):
    """The fifth Home is reached by the map, and the log says so once."""
    caplog.set_level("INFO", logger="core.ptz_map_preset")
    home = four_homes(station)
    now = [1e6]
    home.memory._wall = lambda: now[0]
    new_view(home, -4.0)
    looks = looks_at_own(monkeypatch)
    for pause in (3600, 7200):
        for i in range(4):
            assert not home.resting and len(looks) == i, "one on each way home"
            returns(home, 1)
        assert sorted(looks) == ["29", "30", "31", "32"] and home.resting
        returns(home, 2)
        assert len(looks) == 4
        assert home.count["until"] - now[0] == pause
        now[0] = home.count["until"] + 1
        looks.clear()
    assert len(home.presets.saves) == 4
    said = [r.getMessage() for r in caplog.records if "earlier Homes" in r.getMessage()]
    assert len(said) == 1 and all(n in said[0] for n in home.presets.saves)


@pytest.mark.parametrize("deleted", ["32", "31", "30", "29"])
def test_a_deleted_one_of_four_is_found_soon(station, deleted):
    """Whichever it is: on the fourth way home at the latest."""
    home = four_homes(station)
    new_view(home, -4.0)
    del home.presets.stored[deleted]
    theirs = dict(home.presets.stored)
    returns(home, 5)  # the last one in case the camera stood at a view of ours
    assert home.presets.saves[4:] == [deleted] and home.confirmed
    assert theirs.items() <= home.presets.stored.items()


def test_the_page_names_no_preset_once_there_is_room(station):
    """The user stored a view of their own there, so it is not ours any more."""
    home = four_homes(station)
    for kept in home.memory._data["homes"].values():
        kept["confirmed"] = True
    new_view(home, -4.0)
    returns(home, 1)
    assert said(station) is not None
    theirs = (-22.0, -18.0, 1.0)
    home.presets.stored.update(dict.fromkeys(("32", "31", "30", "29"), theirs))
    returns(home, 1)
    assert said(station) is None
    assert len(home.presets.saves) == 4, "no room is made by storing over one"


@pytest.mark.parametrize("restart", [False, True], ids=["at once", "after a restart"])
def test_a_home_without_a_preset_does_not_slow_down_another(station, restart):
    home = four_homes(station)
    new_view(home, -4.0)
    returns(home, 6)  # it finds none, and pauses
    choose(station, None)
    if restart:
        path = home.memory._path
        station.driver._slots = SlotMemory(path, view_id(station), home.memory._wall)
        station.driver._drop_controller()
    gotos = len(home.presets.gotos)
    home.away(seconds=6)
    seconds, _ = home.back()
    assert set(home.presets.gotos[gotos:]) == {"32"} and seconds < 35


def said(station: FollowStation) -> list[int] | None:
    return station.map.status()["presets_of_earlier_homes"]


def test_the_page_says_why_a_home_has_no_preset(station):
    """And names those that showed our view when the camera last went there."""
    home = four_homes(station)
    new_view(home, -4.0)
    assert said(station) is None
    returns(home, 1)
    assert said(station) == [32]
    returns(home, 3)
    everything = said(station)
    assert set(everything) <= {32, 31, 30, 29} and len(everything) >= 3
    assert everything == sorted(everything, reverse=True)
    path = home.memory._path
    station.driver._slots = SlotMemory(path, view_id(station), home.memory._wall)
    assert said(station) == everything, "after a restart as well"
    fifth = station.map.status()["waiting_place"]
    choose(station, None)
    assert said(station) is None, "that Home has one"
    choose(station, home.id)
    home.away()
    home.back()
    assert said(station) is not None, "a sixth Home has none either"
    choose(station, fifth)
    assert said(station) is not None, "nor has the fifth, still"
    home.count.update(until=0.0)
    del home.presets.stored["30"]
    returns(home, 5)
    assert home.presets.saves[4:] == ["30"] and said(station) is None


@pytest.mark.parametrize("theirs", [(-22.0, -18.0, 1.0), (11.0, -9.0, 1.0)])
def test_the_page_never_names_a_preset_that_shows_something_else(station, theirs):
    """It would say to delete a view of the user."""
    home = four_homes(station)
    new_view(home, -4.0)
    returns(home, 4)
    home.presets.stored["30"] = theirs
    home.count.update(until=0.0)
    looks: list[bool] = []
    for i in range(8):
        gotos = len(home.presets.gotos)
        returns(home, 1)
        looks.append("30" in home.presets.gotos[gotos:])
        assert not any(looks) or 30 not in (said(station) or []), i
        home.count.update(until=0.0)
    assert any(looks) and home.presets.stored["30"] == theirs


@pytest.mark.parametrize("answer", ["stands there already", "refused"])
def test_the_page_forgets_a_preset_that_did_not_show_our_view_again(station, answer):
    """The view of the user may be where the way home begins: then nothing moves."""
    home = four_homes(station)
    new_view(home, -4.0)
    returns(home, 4)
    assert 30 in (said(station) or [])
    if answer == "refused":
        home.presets.locked.add("30")
    for _ in range(4):
        home.count.update(until=0.0)
        home.away()
        if answer != "refused":
            home.presets.stored["30"] = station.link.camera.motor_pose()
        gotos = len(home.presets.gotos)
        home.back()
        if "30" in home.presets.gotos[gotos:]:
            break
    else:
        pytest.fail("no look at it")
    assert said(station) and 30 not in said(station)


def test_the_page_is_silent_when_the_camera_offers_no_presets(station):
    home = four_homes(station)
    new_view(home, -4.0)
    returns(home, 5)
    assert said(station) and home.resting
    home.presets.lists_all = False
    returns(home, 1)
    assert said(station) is None
    home.presets.lists_all = True
    returns(home, 1)
    assert said(station)


@pytest.mark.parametrize("homes", [3, 6])
def test_a_camera_that_ignores_everything_pauses_for_all_homes(
    station, monkeypatch, homes
):
    """As often as with one Home: when no witness moves it is not the Home."""
    home = renew(station)
    tries: list[str] = []
    note = SlotMemory.note_tried

    def noted(memory: SlotMemory, who: str, *most: int) -> None:
        tries.append(who)
        note(memory, who, *most)

    monkeypatch.setattr(SlotMemory, "note_tried", noted)
    home.presets.ignores = True
    now = [1e6]
    home.memory._wall = lambda: now[0]
    names = []
    for pan in (4.0, -4.0, 9.0, -9.0, 13.0, -13.0)[:homes]:
        new_view(home, pan)
        names.append(home.name)
        returns(home, 1)
    for i in range(20):
        if home.memory.resting(names[0]):
            break
        new_view(home, 4.0 if i % 2 else -4.0)
        returns(home, 1)
    assert tries == [""] * SEARCH_TRIES
    assert all(home.memory.resting(name) for name in [*names, "any other"])
    home.presets.ignores = False
    now[0] += PAUSE_SEC + 1
    returns(home, 3)
    assert home.confirmed and home.memory._data["rests"].get("") is None


def test_only_a_few_slots_are_ours(station):
    home = renew(station)
    for pan in (12.0, -12.0, 4.0, -4.0, 9.0, -9.0):
        new_view(home, pan)
        returns(home, 3)
        assert len(home.presets.stored) <= 1 + 4, "the user's one, and four of ours"
    assert home.presets.saves == ["32", "31", "30", "29"]


def test_a_preset_with_the_same_view_as_home_is_not_taken_for_free(home):
    """At Home alone it would move nothing either."""
    home.presets.stored["32"] = theirs = home.truth
    home.away()
    home.back()
    assert home.there() and home.presets.saves == []
    assert home.presets.stored["32"] == theirs


def test_a_preset_with_the_view_at_the_start_is_not_taken_for_free(home):
    station = home.station
    home.away()
    home.presets.stored["32"] = theirs = station.camera.motor_pose()
    home.back()
    assert home.there(), "it left Home for a moment and came back"
    assert home.presets.saves == [] and home.presets.stored["32"] == theirs


def test_presets_of_the_settings_are_no_candidates(home):
    home.presets.kept = ["1", "32", "31"]
    home.learn()
    assert set(home.presets.gotos) == {"30", "1"} and home.presets.saves == ["30"]
    home.presets.kept.append("30")  # the user takes ours as the overview
    home.away()
    home.back()
    assert home.there() and home.presets.saves == ["30", "29"]


def test_another_home_gets_another_slot_and_the_old_one_comes_back(home):
    station = home.station
    home.learn()
    old = home.presets.stored["32"]
    station.map.choose_waiting_place(view_id(station), None)
    home.away(seconds=6)  # clearly off the wide view as well
    home.back()
    assert home.presets.saves == ["32", "31"]
    assert home.presets.stored["32"] == old, "somebody may have a view there now"
    choose(station, home.id)
    home.away()
    home.back()
    assert home.there() and home.presets.gotos[-1] == "32"


def test_a_slow_drive_is_waited_for_and_an_endless_one_ended(home):
    ours = (home.name, "")

    def failures() -> float:
        """Of this Home, or of the camera if the witness seemed to stand as well."""
        rests = home.memory._data["rests"]
        assert all(rests[who]["failures"] == 0 for who in rests if who not in ours)
        return sum(rests[who]["failures"] for who in ours if who in rests)

    home.learn()
    home.presets.slowness = 1.8
    home.away()
    home.back()
    assert home.there() and failures() == 0
    home.presets.slowness = 20.0
    home.away()
    home.back()
    assert home.there() and failures() == 1


def test_a_lost_connection_leaves_the_map_or_is_told(home, monkeypatch):
    station = home.station
    home.learn()
    goto = home.presets.goto

    def unanswered(token: str) -> None:
        goto(token)
        raise ConnectionError("no answer")

    monkeypatch.setattr(home.presets, "goto", unanswered)
    home.away()
    home.back()
    assert home.there(), "it was stopped, and the map led home"

    def gone(token: str) -> None:
        goto(token)
        station.link.offline = True
        raise ConnectionError("no answer")

    monkeypatch.setattr(home.presets, "goto", gone)
    home.away()
    station.map.drive_home()
    station.driver.wait(60)
    assert drive_of(station)["outcome"] == "camera_error"
    monkeypatch.setattr(home.presets, "goto", goto)
    station.link.offline = False
    station.pass_time(5)
    assert home.comes(400)


def test_in_the_dark_no_preset_is_tried(home, monkeypatch):
    home.learn()
    home.away()
    gotos = len(home.presets.gotos)
    monkeypatch.setattr(home.station.driver, "_is_night", lambda: True)
    home.back()
    assert len(home.presets.gotos) == gotos


# --------------------------------------------------- what one picture must not decide
def everywhere() -> dict[str, tuple[float, float, float]]:
    """Every slot holds a view of the user."""
    return {"1": (0.0, -20.0, 1.0), **views(range(2, 33))}


@pytest.mark.parametrize("asked", [1, 3, 5])
def test_an_unclear_picture_does_not_show_that_nothing_moved(home, monkeypatch, asked):
    """Fog, or a lamp: the comparison says neither "still" nor "moved"."""
    from core import ptz_map_preset

    look, compare = PresetDrive._look_small, ptz_map_preset.compare_pictures
    foggy: list[Any] = []

    def look_into_fog(self: Any) -> Any:
        picture = look(self)
        # Until the camera has rested long enough.
        if len(home.presets.gotos) == asked and len(foggy) <= REST_SEC / LOOK_GAP_SEC:
            foggy.append(picture)
        return picture

    def unclear(before: Any, now: Any) -> str:
        fog = [any(p is one for one in foggy) for p in (before, now)]
        return "unclear" if fog[0] != fog[1] else compare(before, now)

    monkeypatch.setattr(PresetDrive, "_look_small", look_into_fog)
    monkeypatch.setattr(ptz_map_preset, "compare_pictures", unclear)
    home.away()
    home.back()
    assert home.there() and home.presets.saves == []


def never_clearly_moved(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start and end look alike, as after zooming out in the direction of Home."""
    from core import ptz_map_preset

    compare = ptz_map_preset.compare_pictures

    def alike(before: Any, now: Any) -> str:
        found = compare(before, now)
        return "unclear" if found == "moved" else found

    monkeypatch.setattr(ptz_map_preset, "compare_pictures", alike)


def test_an_unclear_drive_that_ended_at_home_needs_no_map(home, monkeypatch):
    home.learn()
    home.away()
    gotos, failures = len(home.presets.gotos), home.count["failures"]
    never_clearly_moved(monkeypatch)
    seconds, pulses = home.back()
    assert home.there() and drive_of(home.station)["text"] == "At Home"
    assert home.presets.gotos[gotos:] == ["32"]
    assert pulses == 0 and seconds < 20, "it stood there already"
    assert home.count["failures"] == failures and not home.resting
    assert home.station.map.status()["position"]["state"] == "known"


def test_an_unclear_drive_that_ended_elsewhere_still_takes_the_map(home, monkeypatch):
    home.learn()
    home.away()
    failures = home.count["failures"]
    never_clearly_moved(monkeypatch)
    monkeypatch.setattr(home.presets, "goto", lambda token: None)  # it stays there
    look = PresetDrive._look_small
    looks: list[Any] = []

    def passing(self: Any) -> Any:
        looks.append(look(self))
        return looks[-1] if len(looks) != 2 else 255 - looks[-1]

    monkeypatch.setattr(PresetDrive, "_look_small", passing)
    _, pulses = home.back()
    assert home.there() and pulses > 0
    assert home.count["failures"] >= failures


def before_keeping(monkeypatch: pytest.MonkeyPatch, act: Any) -> None:
    keep = PresetDrive.keep

    def kept(self: Any) -> bool:
        act(self)
        return keep(self)

    monkeypatch.setattr(PresetDrive, "keep", kept)


def test_the_start_has_to_look_different_from_home(home, monkeypatch):
    """The position says it began elsewhere, but the pictures are the same."""

    def same(drive: PresetDrive) -> None:
        drive._start = drive._look_small()

    before_keeping(monkeypatch, same)
    home.away()
    home.back()
    assert home.there() and len(home.presets.gotos) == 7
    assert home.presets.saves == []


def test_nothing_is_saved_where_the_picture_does_not_show_home(home, monkeypatch):
    def elsewhere(_drive: PresetDrive) -> None:
        monkeypatch.setattr(PresetDrive, "_located", lambda *_a, **_k: (0.0, -9.0, 1.0))

    before_keeping(monkeypatch, elsewhere)
    home.away()
    home.back()
    assert home.presets.gotos and home.presets.saves == []


@pytest.mark.parametrize("answer", ["drives", "refuses", "drives on and on"])
def test_the_answer_at_home_counts(home, monkeypatch, answer):
    """Free until then, but the user stores a view on the way home."""
    theirs = (-20.0, -20.0, 1.0)

    def store(_drive: PresetDrive) -> None:
        home.presets.stored["32"] = theirs
        home.presets.slowness = 1.0 if answer != "drives on and on" else 30.0
        if answer == "refuses":
            home.presets.locked = {"32"}

    before_keeping(monkeypatch, store)
    home.away()
    home.back()
    assert home.there() and home.presets.saves == []
    assert home.presets.stored["32"] == theirs


def test_nothing_is_saved_without_the_proof(home, monkeypatch):
    """A preset with the view at the start, and the witness does not come back."""
    goto = home.presets.goto

    def only_once(token: str) -> None:
        home.presets.ignores = home.presets.gotos.count("1") >= 1
        goto(token)

    monkeypatch.setattr(home.presets, "goto", only_once)
    home.away()
    home.presets.stored["32"] = theirs = home.station.camera.motor_pose()
    home.back()
    assert home.there() and home.presets.gotos.count("1") == 2
    assert home.presets.saves == [] and home.presets.stored["32"] == theirs


@pytest.mark.parametrize("closer", [False, True], ids=["arrows", "arrows and zoom"])
def test_from_a_close_up_the_search_goes_on(home, monkeypatch, closer):
    """The map does not know a close-up; 32 is in use, so a second search is due."""
    driver = home.station.driver
    zooms: list[float] = []
    find = driver._find_twice

    def seen(controller: Any) -> Any:
        zooms.append(home.station.camera.true_pose()[2])
        return find(controller)

    monkeypatch.setattr(driver, "_find_twice", seen)
    home.presets.stored["32"] = theirs = (-28.0, -20.0, 1.0)
    for turn_to in (-1.0, 1.0, -1.0):
        home.away(pan=turn_to, zoom=0.5 if closer else 0.0)
        home.back()
        assert home.there()
    assert home.presets.saves == ["31"] and home.presets.stored["32"] == theirs
    assert home.confirmed and max(zooms) < 1.1
    looks = len(zooms)
    home.away(zoom=0.5)
    home.back()
    assert len(zooms) == looks, "a look at the whole map takes long"


def test_no_slot_is_looked_for_close_to_home(station):
    home = Home(station, 1.0, maximum=0)
    home.away()
    home.back()
    home.presets.count = 255
    home.away(seconds=0.5)
    assert not home.there()
    home.back()
    assert home.there() and home.presets.gotos == home.presets.saves == []


def test_a_slot_that_is_refused_although_others_work_is_not_free(home):
    home.presets.stored["32"] = (-20.0, -20.0, 1.0)
    theirs = home.presets.stored["32"]
    home.presets.locked = {"32"}
    for _ in range(3):
        home.away()
        home.back()
        assert home.there() and home.presets.stored["32"] == theirs
    assert "32" not in home.presets.saves


def test_arrival_takes_two_pictures(home, monkeypatch):
    """One that shows Home in passing is not enough."""
    station = home.station
    home.learn()
    home.presets.stored["32"] = (-20.0, -20.0, 1.0)
    look, shown = PresetDrive._locate, []

    def once(self: Any, *args: Any) -> Any:
        if not home.presets.gotos or shown or home.presets.driving:
            return look(self, *args)
        shown.append(home.truth)
        return home.truth

    home.away()
    home.presets.gotos.clear()
    monkeypatch.setattr(PresetDrive, "_locate", once)
    home.back()
    assert shown and home.there() and drive_of(station)["text"] == "At Home"


@pytest.mark.parametrize(("blind", "kept"), [(1, True), (2, True), (3, False)])
def test_a_view_that_is_not_recognized_costs_the_slot_only_the_third_time(
    home, monkeypatch, blind, kept
):
    home.learn()
    locate, ways = PresetDrive._locate, [blind]

    def nothing(self: Any, *args: Any) -> Any:
        return None if ways[0] > 0 else locate(self, *args)

    monkeypatch.setattr(PresetDrive, "_locate", nothing)
    for _ in range(blind):
        home.away()
        home.back()
        assert home.there()
        ways[0] -= 1
    assert (home.memory.token(home_id(home)) == "32") is kept
    home.away()
    home.back()
    assert home.there() and home.presets.saves == (["32"] if kept else ["32", "31"])


def test_a_camera_that_is_never_right_does_not_fill_up(home):
    """Over months: a preset ends elsewhere each time, after every pause."""
    now = [1_000_000.0]
    home.memory._wall = lambda: now[0]
    home.learn()
    home.presets.error = (25.0, 0.0)
    for _ in range(12):
        home.away()
        home.back()
        assert home.there()
        now[0] += 25 * 3600
    assert len(home.presets.saves) <= 3


@pytest.mark.parametrize("latency", [0.9, 2.0])
def test_home_right_after_an_arrow_with_a_late_picture(home, latency):
    """The picture still shows Home, but the camera has left it."""
    station = home.station
    home.learn()
    station.pass_time(5)
    late = replace(station.camera.params, latency_s=latency)
    station.camera.params = late
    ptz_core.continuous_move(CAMERA, pan=-1.0, duration_ms=700)
    assert not home.there()
    home.back()
    assert home.there() and drive_of(station)["text"] == "At Home"


@pytest.mark.parametrize("latency", [0.9, 2.0])
def test_a_correction_with_a_late_picture(home, latency):
    station = home.station
    home.learn()
    home.presets.error = (-3.0, 0.0)
    home.away()
    station.camera.params = replace(station.camera.params, latency_s=latency)
    _, pulses = home.back()
    assert home.there() and 0 < pulses <= 6


def test_a_late_picture_does_not_blame_the_slot(home):
    """An arrow, then Home at once, on a camera that ignores its presets just now."""
    station = home.station
    home.learn()
    station.camera.params = replace(station.camera.params, latency_s=2.0)
    home.presets.ignores = True
    for _ in range(4):
        home.away()
        ptz_core.continuous_move(CAMERA, pan=1.0, duration_ms=500)
        home.back()  # such a camera does not always get home by the map either
    assert home.memory.token(home_id(home)) == "32"


# ------------------------------------------------------------------------- Stop
@pytest.mark.parametrize("after", [1.5, 2.5])
def test_stop_while_the_camera_pauses_before_it_zooms(home, after):
    """The picture stands still, but the zoom is still to come."""
    station = home.station
    home.learn()
    home.presets.pause = 3.0
    home.away(seconds=3, zoom=1.0)
    seen: list[bool] = []

    def pausing() -> bool:
        parts, now = home.presets.segments, station.now
        return len(parts) == 3 and max(p.t_off for p in parts[:2]) + after < now

    def stop() -> None:
        ptz_core.stop(CAMERA)
        seen.append(home.presets.driving)

    on_the_way(station, stop, pausing)
    station.map.drive_home()
    station.driver.wait(60)
    ended(station)
    assert seen == [False]
    station.pass_time(1)
    zoom = station.camera.motor_pose()[2]
    station.pass_time(5)
    assert station.camera.motor_pose()[2] == pytest.approx(zoom)


def test_a_pause_before_the_zoom_is_waited_for(home):
    home.learn()
    home.presets.pause = 2.5
    home.away()
    seconds, pulses = home.back()
    assert home.there() and pulses == 0 and seconds < 20
    assert home.count["failures"] == 0


@pytest.mark.parametrize("obeys", [False, True], ids=["ignores Stop", "obeys Stop"])
def test_stop_ends_a_preset_drive_and_nothing_goes_on(home, obeys):
    station = home.station
    home.learn()
    home.presets.obeys_stop = obeys
    home.away(seconds=4)
    seen: list[tuple[float, ...]] = []

    def stop() -> None:
        station.map.stop_drive()
        assert not home.presets.driving
        seen.append(station.camera.true_pose())

    on_the_way(station, stop, lambda: home.presets.driving)
    station.map.drive_home()
    station.driver.wait(60)
    ended(station)
    assert drive_of(station)["text"] == "Stopped"
    station.pass_time(8)
    now = station.camera.true_pose()
    assert angle_between(now[:2], seen[0][:2]) < 1.0
    assert not home.there()
    assert home.comes(), "it returns some time later, as after any Stop"


@pytest.mark.parametrize("who", ["arrows", "map click", "home again"])
def test_whoever_takes_the_camera_ends_the_preset_drive_first(home, who):
    station = home.station
    home.learn()
    home.away(seconds=4, zoom=1.0)
    begun: list[int] = []

    def take() -> None:
        begun.append(len(station.link.log))
        if who == "arrows":
            ptz_core.continuous_move(CAMERA, pan=-1.0, duration_ms=300)
            assert not home.presets.driving, "its zoom would go on"
        elif who == "map click":
            station.map.drive_to(view_id(station), 0.5, 0.5)
        else:
            station.map.drive_home()

    # Another thread: the drive has to end before it gets the camera.
    import threading

    def taking() -> None:
        thread = threading.Thread(target=take)
        thread.start()
        thread.join(0.2)

    on_the_way(station, taking, lambda: home.presets.driving)
    station.map.drive_home()
    station.driver.wait(60)
    station.driver.wait(60)
    station.pass_time(3)
    ended(station)
    assert not home.presets.driving
    log = station.link.log[begun[0] :]
    assert log[:3] == ["stop", "start", "stop"], log[:6]


def test_a_bird_on_the_way_waits_until_the_camera_is_home(home):
    station = home.station
    home.learn()
    where = (home.truth[0] + 1, home.truth[1])
    done = on_the_way(
        station, lambda: sits(station, where=where), lambda: home.presets.driving
    )
    turn(station)
    assert station.pass_time(100, until=lambda: bool(done))
    station.driver.wait(60)
    assert station.driver._drive.kind == "return" and home.there()
    assert station.pass_time(20, until=lambda: station.driver.following_bird)


def test_a_restart_in_the_middle_ends_at_home(home, monkeypatch):
    """The app dies; the camera goes on to the preset by itself."""
    station = home.station
    home.learn()
    home.away(seconds=4)
    marker = station.map._drive_marker(station.map._map.camera_key)
    marker.write_text("preset")
    home.presets.goto("32")
    start_anew(station, monkeypatch, pictures_after=4)
    assert not home.presets.driving, "ended by Stop, zoom pulse, Stop"
    assert home.comes(300)
    assert not marker.exists() and overview_presets(station) == 0
    assert home.presets.saves == ["32"], "the slot is remembered"


# -------------------------------------------------------------- the package's way
def test_the_package_drives_home_by_what_is_wrapped(home):
    """If this fails, the package leads home another way than ``runner.go_home``:
    without the preset, but still home."""
    runner = home.station.driver._ready_controller().runner
    assert "go_home" in vars(runner), "not wrapped"
    if hasattr(type(runner), "go_home_from"):
        assert "go_home_from" in vars(runner)


def test_a_package_that_renames_its_way_home_still_works(home, monkeypatch):
    from types import SimpleNamespace

    changed = SimpleNamespace(runner=SimpleNamespace())
    home.station.driver._lead_ways_home(changed)
    assert vars(changed.runner) == {}


# --------------------------------------------------------------------- may it save
FREE = SaveCase(
    at_home=True,
    listed=True,
    in_settings=False,
    began_elsewhere=True,
    proven_empty=True,
    at_home_it_did="nothing",
)


def test_what_may_be_saved_to():
    assert may_save(FREE)
    assert not may_save(replace(FREE, in_settings=True))
    assert not may_save(replace(FREE, at_home=False))
    assert not may_save(replace(FREE, listed=False))
    assert not may_save(replace(FREE, began_elsewhere=False))
    assert not may_save(replace(FREE, proven_empty=False))
    for did in ("", "moved", "late", "unclear", "refused"):
        assert not may_save(replace(FREE, at_home_it_did=did))


@pytest.mark.parametrize("order", range(8))
def test_no_order_of_events_costs_the_user_a_preset(station, monkeypatch, order):
    """Phases, presets saved by the user, restarts, new Homes, night, a stuck picture,
    something in front of the lens, a late stream, a pause between turning and zooming."""
    rnd = random.Random(1000 * int(os.environ.get("PTZ_TEST_SEED", "0")) + order)
    home = renew(station, maximum=rnd.choice((6, 12, 40)), lists_all=rnd.random() < 0.8)
    presets, driver = home.presets, station.driver
    slots = [str(n) for n in range(1, presets.count + 1)]
    look, goto = PresetDrive._look, presets.goto
    stuck: list[Any] = []
    passing: list[int] = []  # so many looks from now something is in front of the lens
    night = [False]

    def seen(self: Any) -> Any:
        if passing:
            passing[:] = [n - 1 for n in passing if n > -3]
            if any(n < 0 for n in passing):
                return station.camera.world.render(0.0, -15.0, 1.5)
        return stuck[0] if stuck else look(self)

    monkeypatch.setattr(PresetDrive, "_look", seen)
    monkeypatch.setattr(driver, "_is_night", lambda: night[0])
    changes: list[int] = []  # so many commands from now the camera changes its mind

    def goto_and_change(token: str) -> None:
        if changes and len(presets.gotos) >= changes[0]:
            changes.pop(0)
            change_phase()
        goto(token)

    def change_phase() -> None:
        presets.refuses = presets.ignores = False
        if (phase := rnd.choice(("obeys", "refuses", "ignores"))) != "obeys":
            setattr(presets, phase, True)

    monkeypatch.setattr(presets, "goto", goto_and_change)

    def user_saves(slot: str) -> None:
        pan, tilt, zoom = rnd.choice((home.truth, station.camera.motor_pose()))
        near = (pan + rnd.uniform(1, 2), tilt, zoom * rnd.choice((0.8, 1.2)))
        far = (rnd.uniform(-30, 30), rnd.uniform(-20, -5), rnd.choice((1.0, 2.0)))
        same = home.truth if slot not in ours() else near
        overview = theirs.get("1", far)  # where the witness leads
        presets.stored[slot] = theirs[slot] = rnd.choice((near, far, same, overview))

    def ours() -> set[str]:
        return {kept["token"] for kept in home.memory._data["homes"].values()}

    theirs = dict(presets.stored)
    for slot in rnd.sample(slots, rnd.randrange(len(slots) - 1)):
        user_saves(slot)
    for _ in range(14):
        event = rnd.random()
        if event < 0.25:
            user_saves(rnd.choice([*slots, *ours()]))
        elif event < 0.35:
            theirs.pop(slot := rnd.choice(slots), None)
            presets.stored.pop(slot, None)
        elif event < 0.45:
            new_view(home, rnd.uniform(-12, 12))
        elif event < 0.55:
            path = home.memory._path
            if rnd.random() < 0.5:
                path.write_text("{")  # damaged
            driver._slots = SlotMemory(path, view_id(station), home.memory._wall)
            driver._drop_controller()
        night[0] = rnd.random() < 0.1
        if rnd.random() < 0.3:
            home.count.update(until=0.0)
        home.away(rnd.choice((-1.0, 1.0)), rnd.uniform(0.5, 4), rnd.choice((0, 0, 1.0)))
        late = rnd.choice((0.25, 0.25, 0.9, 2.0))
        station.camera.params = replace(station.camera.params, latency_s=late)
        presets.pause = rnd.choice((0.0, 0.0, 1.5, 3.0))
        presets.locked = {rnd.choice(slots)} if rnd.random() < 0.2 else set()
        if rnd.random() < 0.3:
            ptz_core.continuous_move(CAMERA, pan=1.0, duration_ms=rnd.randrange(900))
        passing[:] = [rnd.randrange(150) for _ in range(rnd.randrange(4))]
        sent = len(presets.gotos)
        changes[:] = sorted(sent + rnd.randrange(9) for _ in range(rnd.randrange(3)))
        if rnd.random() < 0.15:
            stuck.append(station.map._map.driver and picture(station))
        home.back()
        stuck.clear()
        passing.clear()
        assert theirs.items() <= presets.stored.items(), presets.saves


def picture(station: FollowStation) -> Any:
    return station.camera.world.render(*station.camera.true_pose())


# ---------------------------------------------------------------- slots, on paper
def test_the_search_goes_down_and_never_starts_above_32():
    slots = all_slots(255, [f"Preset{n:03d}" for n in range(257)])
    # Higher numbers are functions of the camera on many models.
    assert max(slots) == 32 and slots[7] == "Preset007" and 0 not in slots
    assert next_slot(slots, set(), set()) == "Preset032"
    assert next_slot(slots, {32, 31}, set()) == "Preset030"
    assert next_slot(slots, set(), {32}) == "Preset016"
    assert next_slot(slots, {7}, {15}) == "Preset011"
    assert next_slot(slots, set(range(1, 8)), {8}) is None


def test_which_cameras_list_every_slot():
    def numbers(first: int, last: int) -> list[str]:
        return [str(n) for n in range(first, last + 1)]

    assert list(all_slots(3, numbers(1, 3))) == [1, 2, 3]
    for maximum, last in ((300, 256), (255, 256), (32, 32)):
        assert list(all_slots(maximum, numbers(1, last))) == list(range(1, 33))
    for maximum, listed in (
        (0, []),
        (0, numbers(1, 40)),
        (3, []),
        (3, ["1", "3"]),
        (255, numbers(1, 31)),
        (255, numbers(2, 256)),
        (255, ["1"] * 300),
        (8, numbers(0, 7)),
        (8, ["door", "tree"]),
    ):
        assert all_slots(maximum, listed) == {}


def test_a_short_list_never_passes_for_a_complete_one():
    rnd = random.Random(1)
    for _ in range(5000):
        maximum = rnd.randrange(1, 301)
        asked = min(maximum, 32)
        kept = rnd.sample(range(1, maximum + 1), rnd.randrange(maximum + 1))
        slots = all_slots(maximum, [f"P{n}" for n in kept])
        assert bool(slots) == (set(range(1, asked + 1)) <= set(kept))
        assert set(slots.values()) <= {f"P{n}" for n in kept}


def test_the_pause_doubles_up_to_a_day_and_ends(tmp_path):
    now = [1000.0]
    path = tmp_path / "home_preset.json"
    memory = SlotMemory(path, "map", wall=lambda: now[0])
    pause = PAUSE_SEC
    for _ in range(8):
        # After a pause a single failure is enough.
        for _ in range(FAILURES if pause == PAUSE_SEC else 1):
            assert not memory.resting("x")
            memory.failed("x")
        assert SlotMemory(path, "map", wall=lambda: now[0]).resting("x")
        now[0] += pause - 1
        assert memory.resting("x") and not memory.resting("another")
        now[0] += 2
        pause = min(2 * pause, MAX_PAUSE_SEC)
    now[0] -= 10 * MAX_PAUSE_SEC  # the clock was wrong
    assert not memory.resting("x")


@pytest.mark.parametrize("content", ["", "[]", '{"map_id": "map"}', "{"])
def test_a_damaged_memory_starts_anew(tmp_path, content):
    path = tmp_path / "home_preset.json"
    path.write_text(content)
    memory = SlotMemory(path, "map")
    assert memory.token("x") is None and not memory.resting("x")
    view = (1.0, 2.0, 1.0)
    target = HomeTarget("x", view, path)
    memory.saved(target, "9", view, np.zeros((9, 16, 3), np.uint8))
    assert json.loads(path.read_text())["homes"]["x"]["token"] == "9"
    assert SlotMemory(path, "map").token("x") == "9"
    assert SlotMemory(path, "another map").token("x") is None


@pytest.mark.parametrize("paused", [False, True])
def test_after_a_pause_no_slot_is_given_up_for_misses_alone(tmp_path, paused):
    """The camera may be inaccurate, and would take slot after slot."""
    memory = SlotMemory(tmp_path / "home_preset.json", "map")
    view = (1.0, 2.0, 1.0)
    target = HomeTarget("earlier", view, tmp_path / "picture.png")
    memory.saved(target, "9", view, np.zeros((9, 16, 3), np.uint8))
    for _ in range(FAILURES if paused else 0):
        memory.failed("present")
    misses = [memory.missed("earlier", False, "present") for _ in range(4)]
    assert misses == [False, False, not paused, not paused]


def test_a_memory_without_pauses_of_each_home_is_read(tmp_path):
    """As the app wrote it when one pause held for all Homes."""
    path = tmp_path / "home_preset.json"
    slot = {"token": "9", "confirmed": True, "pose": [1.0, 2.0, 1.0], "missed": 0}
    old = {"homes": {"x": slot}, "used": ["7"], "not_storing": ["40"], "map_id": "map"}
    common = {"failures": 1, "tried": 3, "pauses": 2, "rests_until": 1500.0}
    path.write_text(json.dumps({**old, **common, "told": ["y"]}))
    memory = SlotMemory(path, "map", wall=lambda: 1000.0)
    assert memory.token("x") == "9" and memory.confirmed("x")
    assert not memory.resting("x") and memory.of_earlier_homes("x") is None
    memory.failed("x")
    kept = json.loads(path.read_text())
    assert old.items() <= kept.items() and kept["told"] == ["y"]
    assert kept["rests"]["x"]["failures"] == 1 and not common.keys() & kept.keys()


def test_single_ignored_moments_never_add_up_to_a_pause(station):
    """The count of the camera ends as soon as a witness moves it."""
    home = renew(station)
    home.presets.ignores = True
    returns(home, 1)
    assert home.memory._data["rests"][""]["tried"] == 1
    home.presets.ignores = False
    returns(home, 1)
    assert home.presets.saves and not home.confirmed, "no drive Home by preset yet"
    assert "" not in home.memory._data["rests"]


def test_a_deleted_witness_does_not_pause_the_other_homes(station):
    """The camera obeys; the settings name no preset that could show it."""
    home = renew(station)
    names = []
    for pan in (12.0, -12.0):
        new_view(home, pan)
        returns(home, 3)
        assert home.confirmed
        names.append(home.name)
    home.presets.kept = []
    first = home.memory.token(names[0])
    assert first == "32" and home.memory.token(names[1]) == "31"
    del home.presets.stored[first]
    new_view(home, 4.0)
    returns(home, 9)
    assert "" not in home.memory._data["rests"]
    assert not home.memory.resting(names[1])


SLOT = {"token": "9", "confirmed": True, "pose": [1.0, 2.0, 1.0], "missed": 0}
COUNT = {"failures": 0, "tried": 0, "pauses": 1, "until": 1500.0}


@pytest.mark.parametrize(
    "part,wrong",
    [
        ("full", {"home": "h:1"}),
        ("full", {"h:1": None}),
        ("full", {"h:1": [5]}),
        ("full", "h:1"),
        ("rests", {"h:1": 1}),
        ("rests", {"h:1": {}}),
        ("rests", {"h:1": {**COUNT, "until": None}}),
        ("rests", {"": {"until": "x"}}),
        ("homes", {"h:2": 1}),
        ("homes", {"h:2": {"confirmed": True}}),
        ("homes", {"h:2": {**SLOT, "token": 9}}),
        ("homes", {"h:2": {**SLOT, "missed": None}}),
        ("used", [1, None]),
        ("told", {"h:1": 1}),
    ],
)
def test_only_the_wrong_part_of_the_memory_is_dropped(tmp_path, part, wrong):
    """The map status reads it as well, and must not fail."""
    path = tmp_path / "home_preset.json"
    good = {
        "map_id": "map",
        "homes": {"x:1": {**SLOT, "shown": True}},
        "used": ["7"],
        "not_storing": ["40"],
        "rests": {"y:1": COUNT},
        "told": ["y:1"],
        "full": {"y:1": ["9"]},
    }
    whole = part == "told" or not isinstance(wrong, dict)
    mixed = wrong if whole else {**good[part], **wrong}
    path.write_text(json.dumps({**good, part: mixed}))
    memory = SlotMemory(path, "map", wall=lambda: 1000.0)
    assert memory.of_earlier_homes("h") is None and not memory.resting("h:1")
    kept = dict(memory._data)
    assert kept.pop(part) in (good[part], type(good[part])())
    assert kept == {key: value for key, value in good.items() if key != part}
    if part != "full":
        assert memory.of_earlier_homes("y") == [9]
    memory.failed("h:1")
    memory.note_full("h:1", ["9"])
    assert memory.of_earlier_homes("h") == [9]


def test_no_file_whatsoever_makes_the_memory_fail(tmp_path):
    path = tmp_path / "home_preset.json"
    memory = SlotMemory(path, "map")
    memory.note_full("h:1", ["5", "4"])
    whole = path.read_bytes()
    for content in (*(whole[:n] for n in range(len(whole))), bytes(300), b"\xff\xfe"):
        path.write_bytes(content)
        memory = SlotMemory(path, "map")
        assert memory.of_earlier_homes("h") is None and not memory.resting("h:1")


def test_the_pauses_of_forgotten_homes_do_not_pile_up(tmp_path):
    memory = SlotMemory(tmp_path / "home_preset.json", "map")
    for n in range(100):
        memory.note_full(f"waiting-place:{n}", ["5"])
    kept = memory._data
    assert len(kept["rests"]) == len(kept["told"]) == len(kept["full"]) == HOMES_KNOWN
    assert memory.resting("waiting-place:99")


# --------------------------------------------------------------- the brake itself
class Motor:
    def __init__(self, fail: dict[int, Exception] | None = None) -> None:
        self.sent: list[str] = []
        self.fail = fail or {}

    def _send(self, what: str) -> None:
        self.sent.append(what)
        if (error := self.fail.get(len(self.sent))) is not None:
            raise error

    def stop(self) -> None:
        self._send("stop")

    def pulse(self) -> None:
        self._send("pulse")

    def brake(self) -> None:
        ptz_preset_brake.stop(CAMERA, self.stop, self.pulse)


def test_the_brake_is_only_used_while_a_preset_drives():
    motor = Motor()
    motor.brake()
    ptz_preset_brake.begun(CAMERA)
    motor.brake()
    motor.brake()
    ptz_preset_brake.begun(CAMERA, 0.0)
    motor.brake()
    ptz_preset_brake.begun(CAMERA)
    ptz_preset_brake.over(CAMERA)
    motor.brake()
    assert motor.sent == ["stop", "stop", "pulse", "stop", "stop", "stop", "stop"]


def test_a_failed_pulse_makes_a_stop_no_worse():
    from zeep.exceptions import Fault

    ptz_preset_brake.begun(CAMERA)
    refused = Motor({2: Fault("no zoom")})
    refused.brake()
    assert refused.sent == ["stop", "pulse", "stop"], "it may be zooming all the same"
    assert not ptz_preset_brake.running(CAMERA)

    ptz_preset_brake.begun(CAMERA)
    unanswered = Motor({2: ConnectionError()})
    unanswered.brake()
    assert unanswered.sent == ["stop", "pulse", "stop"], "it may be zooming"

    ptz_preset_brake.begun(CAMERA)
    lost = Motor({3: ConnectionError()})
    with pytest.raises(ConnectionError):
        lost.brake()
    assert ptz_preset_brake.running(CAMERA), "the repeated Stop does all of it again"


def test_a_lost_stop_of_the_pulse_is_repeated(home):
    station = home.station
    home.learn()
    home.away(seconds=4)

    def stop() -> None:
        def lose() -> None:
            station.link.lost_stops = 3

        pulse = station.link.start_continuous

        def once(**velocity: float) -> None:
            station.link.start_continuous = pulse
            pulse(**velocity)
            lose()

        station.link.start_continuous = once
        with pytest.raises(ConnectionError):
            ptz_core.stop(CAMERA)

    on_the_way(station, stop, lambda: home.presets.driving)
    station.map.drive_home()
    station.driver.wait(60)
    assert ptz_core.stop_until_confirmed(CAMERA).wait(10)
    assert not station.link.moving and not home.presets.driving
    assert ptz_owner.holder(CAMERA) is None


def test_the_arrows_end_an_overview_preset_that_is_still_driving(station):
    presets = station.link.presets
    presets.stored["1"] = (-30.0, -20.0, 3.0)
    ptz_core.goto_preset(CAMERA, "1")
    station.link.sleep(1.0)
    assert presets.driving
    ptz_core.continuous_move(CAMERA, pan=1.0, duration_ms=200)
    assert not presets.driving
    pulses = station.link.log.count("user start")
    ptz_core.continuous_move(CAMERA, pan=1.0, duration_ms=200)
    assert station.link.log.count("user start") == pulses + 1, "no brake any more"


def brake_clock(station: FollowStation, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ptz_preset_brake, "_clock", lambda: station.now)


def arrow(station: FollowStation) -> list[str]:
    sent = len(station.link.log)
    ptz_core.continuous_move(CAMERA, pan=1.0, duration_ms=200)
    ptz_core.stop(CAMERA, release=True)
    return station.link.log[sent:]


def test_where_the_map_looks_the_brake_ends_with_the_drive(station, monkeypatch):
    brake_clock(station, monkeypatch)
    station.link.presets.stored["1"] = (-10.0, -10.0, 3.0)
    station.pass_time(2)
    ptz_core.goto_preset(CAMERA, "1")
    assert ptz_preset_brake.running(CAMERA)
    began = station.now
    assert station.pass_time(14, until=lambda: not ptz_preset_brake.running(CAMERA))
    assert not station.link.presets.driving and station.now - began < 14
    zoom = station.camera.true_pose()[2]
    assert arrow(station).count("user start") == 1
    assert station.camera.true_pose()[2] == pytest.approx(zoom)


def test_where_nobody_looks_only_a_stop_that_is_meant_brakes(station, monkeypatch):
    brake_clock(station, monkeypatch)
    ptz_preset_brake.reset_for_tests()
    presets = station.link.presets
    presets.stored["1"] = (-10.0, -10.0, 3.0)
    ptz_core.goto_preset(CAMERA, "1")
    station.link.sleep(10)
    assert not presets.driving and ptz_preset_brake.running(CAMERA)
    zoom = station.camera.true_pose()[2]
    assert arrow(station).count("user start") == 1
    with ptz_owner.acting_as(ptz_owner.Owner.FOLLOW):
        ptz_core.stop(CAMERA)  # following without a map lost its bird
    assert station.camera.true_pose()[2] == pytest.approx(zoom)
    assert ptz_preset_brake.running(CAMERA)

    presets.stored["1"] = (20.0, -10.0, 3.0)
    ptz_core.goto_preset(CAMERA, "1")
    station.link.sleep(1)
    assert presets.driving
    ptz_core.stop(CAMERA)
    assert not presets.driving


def test_a_drive_that_began_since_is_not_over(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(ptz_preset_brake, "_clock", lambda: now[0])
    ptz_preset_brake.begun(CAMERA)
    now[0] += 3
    ptz_preset_brake.over(CAMERA, 4.0)
    assert ptz_preset_brake.running(CAMERA)
    now[0] += 1
    ptz_preset_brake.over(CAMERA, 4.0)
    assert not ptz_preset_brake.running(CAMERA)
