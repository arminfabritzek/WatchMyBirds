"""The fast drive of the package behind a click, and when it is not used."""

from __future__ import annotations

from importlib.util import find_spec
from typing import Any

import pytest

# Not imported yet: the package fixes its work folder at the first import.
pytest.importorskip("image_guided_ptz")
if find_spec("image_guided_ptz.stages.fast") is None:
    pytest.skip("needs a package with the fast drive", allow_module_level=True)

from core.ptz_map_geometry import LENS_ZOOM_WITHIN_DEG, angle_between, lens_zoom
from tests.test_ptz_map_drive import (  # noqa: F401 - fixtures
    CAMERA,
    FAR,
    click,
    finish,
    make_station,
    ptz_core,
    scene,
    station,
    stops_follow_starts,
    true_error,
)


@pytest.fixture
def steady_station(scene, make_station):  # noqa: F811
    """Its motor turns exactly as calculated. The usual one is off by 8 % from pulse
    to pulse, so how far a calculated position may be off would be a matter of luck."""
    return make_station(*scene, speed_noise=0.0, duration_jitter_s=0.0)


@pytest.fixture
def searches(monkeypatch):
    """Every search on the map: near a position (True) or on all of it (False)."""
    from image_guided_ptz.stages import fast, goto, places

    seen: list[bool] = []
    real = goto.localize

    def localize(*args, **kwargs):
        seen.append(kwargs.get("prior") is not None)
        return real(*args, **kwargs)

    for module in (goto, places):
        monkeypatch.setattr(module, "localize", localize)
    assert fast.near_localization is goto.near_localization
    return seen


def camera_time(station, action) -> float:  # noqa: F811
    before = station.link.now()
    action()
    drive = finish(station)
    assert drive["outcome"] in {"arrived", "home"}
    return station.link.now() - before


def test_known_position_starts_at_once_and_searches_only_nearby(station, searches):  # noqa: F811
    station.run(5)
    assert station.map.status()["position"]["state"] == "known"
    searches.clear()
    clicked = station.link.now()
    first_move: list[float] = []

    def on_sleep(moving: bool) -> None:
        if moving and not first_move:
            first_move.append(station.link.now() - clicked)

    station.link.on_sleep = on_sleep
    target = (32.0, -20.0)
    seconds = camera_time(station, lambda: click(station, *target))
    assert first_move[0] <= 1.0
    assert true_error(station, target) <= 2.0
    assert seconds <= 13.0, "about 9 s of motor time and one look"
    assert searches and all(searches)
    assert stops_follow_starts(station.link.log)


def test_home_is_fast_too(station, searches):  # noqa: F811
    station.run(5)
    click(station, 32.0, -20.0)
    finish(station)
    searches.clear()
    assert camera_time(station, station.map.drive_home) <= 16.0
    assert searches and all(searches)
    home = station.map._map.controller.runner.home_view().wide_pose
    assert true_error(station, home) <= 2.0


def test_unknown_position_is_looked_up_near_the_last_one(station, searches):  # noqa: F811
    station.run(5)
    ptz_core.continuous_move(CAMERA, pan=1.0, duration_ms=800)
    assert station.map.status()["position"]["state"] == "estimated"
    searches.clear()
    click(station, -20.0, -15.0)
    assert finish(station)["outcome"] == "arrived"
    assert true_error(station, (-20.0, -15.0)) <= 2.0
    assert searches and all(searches)
    assert station.map._map.controller.list_places() == [], "no careful drive"


def test_frame_travels_by_calculation_and_is_marked_as_estimated(steady_station):
    steady_station.run(5)
    errors = []

    def on_sleep(moving: bool) -> None:
        position = steady_station.map.status()["position"]
        if moving and position["pan"] is not None:
            assert position["state"] == "estimated"
            shown = (position["pan"], position["tilt"])
            errors.append(true_error(steady_station, shown))

    steady_station.link.on_sleep = on_sleep
    click(steady_station, *FAR)
    finish(steady_station)
    assert len(errors) >= 4 and max(errors) <= 6.0


def shown_errors(station) -> list[float]:  # noqa: F811
    """How far the frame on the map is off, whenever the camera or the drive waits."""
    errors: list[float] = []

    def on_sleep(moving: bool) -> None:
        status = station.map.status()
        if status["drive"] and status["drive"]["active"]:
            position = status["position"]
            errors.append(true_error(station, (position["pan"], position["tilt"])))

    station.link.on_sleep = on_sleep
    return errors


def test_frame_does_not_jump_back_while_the_picture_is_aligned(station):  # noqa: F811
    """Seen on a real map: the last 4 seconds showed the start of the drive again."""
    station.run(5)
    click(station, *FAR)
    finish(station)
    errors = shown_errors(station)
    station.map.drive_home()
    assert finish(station)["outcome"] == "home"
    assert len(errors) >= 6 and max(errors) <= 6.0


def test_frame_travels_with_the_careful_drive(steady_station):
    """Saving a drawn area drives the careful way; the frame stood still for 77 s."""
    steady_station.run(5)
    errors = shown_errors(steady_station)
    view = steady_station.map.status()["map"]
    x, y = steady_station.map._map.view.overview.pixel(*FAR)
    x, y = x / view["width"], y / view["height"]
    area = (x - 0.03, y - 0.05, x + 0.03, y + 0.05)
    schedule = {"interval_min": None, "dwell_s": 10.0, "window": None}
    for _ in range(3):
        # The package refuses a close-up when it loses the spot after the zoom. Which
        # scene that hits depends on the processor; a user tries again as well.
        steady_station.map.save_place(view["id"], "Feeder", schedule, area)
        outcome = finish(steady_station)["outcome"]
        if outcome == "saved":
            break
        assert outcome == "not_saved"
    assert outcome == "saved"
    assert len(errors) >= 15 and max(errors) <= 6.0


def test_stopped_drive_is_found_again_near_its_calculated_end(steady_station, searches):
    steady_station.run(5)
    stopped_at: list[float] = []

    def on_sleep(moving: bool) -> None:
        if moving and steady_station.link.log.count("start") == 3 and not stopped_at:
            stopped_at.append(steady_station.link.now())
            ptz_core.stop(CAMERA)

    steady_station.link.on_sleep = on_sleep
    click(steady_station, *FAR)
    assert finish(steady_station)["outcome"] == "stopped"
    position = steady_station.map.status()["position"]
    assert position["state"] == "estimated"
    # The simulated clock sleeps to the end of the stopped pulse, so the calculation
    # goes on for as long as that takes (7 to 10 degrees); a real one wakes at once.
    slept = steady_station.link.now() - stopped_at[0]
    further = slept * steady_station.camera.params.pan_speed_dps
    assert (
        true_error(steady_station, (position["pan"], position["tilt"])) <= further + 1.0
    )
    steady_station.link.on_sleep = None
    searches.clear()
    steady_station.run(40)
    assert steady_station.map.status()["position"]["state"] == "known"
    assert searches and all(searches)


def weaken(monkeypatch, inliers: int) -> None:
    """Every match is weak, as at some views of a real map in winter."""
    from image_guided_ptz.stages import places

    real = places.localize

    def localize(*args, **kwargs):
        found = real(*args, **kwargs)
        found.inliers = min(found.inliers, inliers)
        return found

    monkeypatch.setattr(places, "localize", localize)


def stop_during_pulse(station, number: int) -> None:  # noqa: F811
    def on_sleep(moving: bool) -> None:
        if moving and station.link.log.count("start") == number:
            ptz_core.stop(CAMERA)

    station.link.on_sleep = on_sleep
    click(station, *FAR)
    assert finish(station)["outcome"] == "stopped"
    station.link.on_sleep = None


def test_click_after_a_stop_does_not_search_the_whole_map(
    station,  # noqa: F811
    searches,
    monkeypatch,
):
    """On a NAS every search of the whole map costs 15 s; three made 55 s."""
    station.run(5)
    stop_during_pulse(station, 3)
    weaken(monkeypatch, 60)
    searches.clear()
    click(station, 10.0, -15.0)
    assert finish(station)["outcome"] == "arrived"
    assert true_error(station, (10.0, -15.0)) <= 3.5
    assert searches and all(searches)


def hide_below(monkeypatch, station, tilt: float) -> None:  # noqa: F811
    """Plain ground: no view that looks down that far is found on the map."""
    from image_guided_ptz.mapping import LocalizationResult
    from image_guided_ptz.stages import goto, places

    real = places.localize

    def localize(*args, **kwargs):
        if station.camera.true_pose()[1] < tilt:
            method = "local" if kwargs.get("prior") is not None else "global"
            return LocalizationResult(False, method=method, reason="plain ground")
        return real(*args, **kwargs)

    for module in (goto, places):
        monkeypatch.setattr(module, "localize", localize)


def test_spot_without_detail_ends_soon_and_home_works_from_there(
    station,  # noqa: F811
    searches,
    monkeypatch,
):
    """On a NAS the click took 97 s and said "Not started"; Home then searched for
    more than 80 s until somebody moved the camera up."""
    station.run(5)
    hide_below(monkeypatch, station, -17.0)
    station.run(1)
    searched: list[bool] = []
    from image_guided_ptz.stages import places

    hidden = places.localize
    monkeypatch.setattr(
        places,
        "localize",
        lambda *a, **k: searched.append(k.get("prior") is None) or hidden(*a, **k),
    )
    spot = (10.0, -25.0)
    clicked = station.link.now()
    click(station, *spot)
    assert finish(station)["outcome"] == "unconfirmed"
    assert station.link.now() - clicked <= 25.0
    assert searched.count(True) == 1, "one look on the whole map"
    assert true_error(station, spot) <= 6.0
    assert station.map._map.controller.list_places() == [], "no careful drive"

    station.run(40)
    searched.clear()
    station.map.drive_home()
    assert finish(station)["outcome"] == "home"
    assert not any(searched)
    home = station.map._map.controller.runner.home_view().wide_pose
    assert true_error(station, home) <= 2.0


def test_arrow_after_an_unconfirmed_end_makes_the_calculation_worthless(
    station,  # noqa: F811
    monkeypatch,
):
    station.run(5)
    hide_below(monkeypatch, station, -17.0)
    click(station, 10.0, -25.0)
    assert finish(station)["outcome"] == "unconfirmed"
    ptz_core.continuous_move(CAMERA, tilt=1.0, duration_ms=2000)
    click(station, 0.0, -8.0)
    assert finish(station)["outcome"] == "arrived"
    assert station.map._map.driver._left_at is None
    assert true_error(station, (0.0, -8.0)) <= 2.5


def test_noisy_looks_at_a_still_view_still_start_the_fast_drive(
    station,  # noqa: F811
    monkeypatch,
):
    """Real looks at one still view differed by 0.9 degrees; the careful drive that
    followed took 73 s."""
    from image_guided_ptz.stages import places

    station.run(5)
    ptz_core.continuous_move(CAMERA, pan=1.0, duration_ms=800)
    real, looks = places.localize, []

    def noisy(*args, **kwargs):
        found = real(*args, **kwargs)
        found.pan += 0.45 if len(looks) % 2 else -0.45
        looks.append(found.pan)
        return found

    monkeypatch.setattr(places, "localize", noisy)
    click(station, 10.0, -15.0)
    assert finish(station)["outcome"] == "arrived"
    assert station.map._map.controller.list_places() == [], "no careful drive"
    assert true_error(station, (10.0, -15.0)) <= 3.5


def test_wide_view_far_from_where_it_was_expected_starts_the_fast_drive(
    steady_station, monkeypatch
):
    """After a stopped drive the first look is near the calculated position. Where the
    matched picture of the map lies depends on the seed: 22 to 27 degrees away. Past
    the limit of the correction the careful drive is right."""
    angles: list[float] = []

    def noted(found: dict[str, Any], keyframes: Any) -> float:
        matched = next(k for k in keyframes if k.id == found["keyframe"])
        seen = (found["pan"], found["tilt"])
        angles.append(angle_between(seen, (matched.pan, matched.tilt)))
        return lens_zoom(found, keyframes)

    steady_station.run(5)
    stop_during_pulse(steady_station, 2)
    monkeypatch.setattr("core.ptz_map_drive.lens_zoom", noted)
    click(steady_station, 10.0, -15.0)
    assert finish(steady_station)["outcome"] == "arrived"
    careful = steady_station.map._map.controller.list_places() != []
    assert careful == (angles[0] > LENS_ZOOM_WITHIN_DEG), angles


def test_lost_camera_searches_the_whole_map_once(station, searches, monkeypatch):  # noqa: F811
    station.run(5)
    for _ in range(3):  # far away from where it was last seen
        ptz_core.continuous_move(CAMERA, pan=1.0, duration_ms=2000)
    weaken(monkeypatch, 60)
    searches.clear()
    click(station, -10.0, -15.0)
    assert finish(station)["outcome"] == "arrived"
    assert true_error(station, (-10.0, -15.0)) <= 3.5
    assert searches.count(False) <= 1


def test_card_says_finding_while_the_camera_stands_still(station, monkeypatch):  # noqa: F811
    from web.services import ptz_map_service

    station.run(5)
    stop_during_pulse(station, 2)
    texts = []
    controller = station.map._map.driver._controller
    real = controller.current_pose

    def looking(**kwargs):
        texts.append(ptz_map_service.status(station.map)["position"]["text"])
        return real(**kwargs)

    monkeypatch.setattr(controller, "current_pose", looking)
    click(station, 10.0, -15.0)
    finish(station)
    assert texts and texts[0] == "Finding position…"


def test_camera_moved_by_someone_else_still_ends_at_the_spot(station):  # noqa: F811
    station.run(5)
    station.camera.state.pan.motor += 30.0
    station.camera.state.pan.cam += 30.0
    click(station, -10.0, -15.0)
    assert finish(station)["outcome"] == "arrived"
    assert true_error(station, (-10.0, -15.0)) <= 2.0


def test_zoomed_in_uses_the_careful_drive(station, monkeypatch):  # noqa: F811
    station.camera.state.ln_zoom = 0.7
    station.run(40)
    assert station.map.status()["position"]["reason"] == "zoomed"
    click(station, 10.0, -15.0)
    assert finish(station)["outcome"] == "arrived"
    assert true_error(station, (10.0, -15.0)) <= 2.0
    assert station.camera.true_pose()[2] == pytest.approx(1.0, abs=0.05)


def test_zoomed_in_view_is_not_looked_up_on_the_whole_map(
    station,  # noqa: F811
    searches,
    monkeypatch,
):
    """It took 15 s on a NAS, and the careful drive zooms out first anyway."""
    station.run(5)
    ptz_core.continuous_move(CAMERA, zoom=1.0, duration_ms=100)
    station.camera.state.ln_zoom = 1.2
    controller = station.map._map.driver._ready_controller()
    whole_before_careful = []
    real = controller.add_place_from_overview

    def careful(*args, **kwargs):
        whole_before_careful.append(searches.count(False))
        return real(*args, **kwargs)

    monkeypatch.setattr(controller, "add_place_from_overview", careful)
    searches.clear()
    click(station, 10.0, -15.0)
    assert finish(station)["outcome"] == "arrived"
    assert whole_before_careful == [0]
    assert true_error(station, (10.0, -15.0)) <= 2.0


def test_failed_look_does_not_forget_the_last_direction(
    station,  # noqa: F811
    searches,
    monkeypatch,
):
    station.run(5)
    ptz_core.continuous_move(CAMERA, pan=1.0, duration_ms=300)
    controller = station.map._map.controller
    with monkeypatch.context() as unseen:
        unseen.setattr(
            controller, "current_pose", lambda **_: {"measured": {"success": False}}
        )
        station.run(40)
    position = station.map.status()["position"]
    assert (position["state"], position["reason"]) == ("unknown", "no_match")
    assert position["outline"] is None, "the card shows no direction it does not know"
    searches.clear()
    click(station, 10.0, -15.0)
    assert finish(station)["outcome"] == "arrived"
    assert searches and all(searches)


def test_camera_is_connected_before_the_first_click(station):  # noqa: F811
    assert station.map._map.driver._controller is None
    station.now += 60
    station.run(1)
    assert station.map._map.driver._controller is not None
    assert station.link.log == [], "nothing is sent to the motor"


def test_angle_helper_is_the_one_the_drive_uses():
    assert angle_between((0, 0), (3, 4)) == pytest.approx(5.0, abs=0.01)
