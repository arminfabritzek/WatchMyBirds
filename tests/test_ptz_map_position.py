"""State changes of the live camera position."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("image_guided_ptz")

from core.ptz_map_position import (
    MEASURE_INTERVAL_MAX_SECONDS,
    FrameSample,
    PositionTracker,
    compare_pictures,
    small_grey,
)

WALL = 1_700_000_000.0


class World:
    """A camera whose picture is one number; the clock is moved by hand."""

    def __init__(self, brightness: int = 120) -> None:
        self.now = 1000.0
        self.pan = 0.0
        self.zoom = 1.0
        self.brightness = brightness
        self.found: list[dict] = []
        self.answer = None
        self.views: list = []
        self.frames = 0
        self.tracker = PositionTracker(
            self.measure,
            clock=lambda: self.now,
            on_view=lambda view: self.views.append(view),
            compare=self.compare,
        )

    @staticmethod
    def compare(before, now) -> str:
        if min(before.mean(), now.mean()) < 40:
            return "unclear"
        return "still" if abs(float(before.mean() - now.mean())) < 0.5 else "moved"

    def measure(self, _frame, _near=None, _near_only=False) -> dict:
        result = self.answer(len(self.found)) if self.answer else {}
        found = {
            "success": True,
            "pan": self.pan,
            "tilt": -8.0,
            "zoom": self.zoom,
            "trusted": self.zoom <= 1.3,
            **result,
        }
        self.found.append(found)
        return found

    def sample(self) -> FrameSample:
        self.frames += 1
        level = int(self.brightness + self.pan)
        frame = np.full((90, 160, 3), level, np.uint8)
        return FrameSample(frame, self.frames, WALL + self.now, self.now)

    def run(self, seconds: int, **kwargs) -> None:
        for _ in range(seconds):
            self.now += 1.0
            self.tracker.tick(self.sample(), **kwargs)

    @property
    def state(self) -> str:
        return self.tracker.position().state


def test_still_picture_is_located_once_and_then_left_alone():
    world = World()
    world.run(10)
    position = world.tracker.position()
    assert (position.state, position.pose) == ("known", (0.0, -8.0, 1.0))
    assert len(world.found) == 2
    world.run(600)
    assert len(world.found) == 2, "a known view must not be measured again"


def test_command_makes_the_position_an_estimate_at_once():
    world = World()
    world.run(10)
    world.tracker.note_command()
    position = world.tracker.position()
    assert (position.state, position.reason) == ("estimated", "moving")
    assert position.pose == (0.0, -8.0, 1.0), "the last position stays visible"
    world.pan = 20.0
    world.run(40)
    assert world.tracker.position().pose == (20.0, -8.0, 1.0)
    assert world.state == "known"


def test_the_cautious_zoom_is_kept_beside_the_position_until_the_camera_moves():
    """Photos, birds and following go by the zoom of the lens."""
    world = World()
    world.answer = lambda _n: {"drive_zoom": 1.2}
    world.run(10)
    position = world.tracker.position()
    assert (position.pose, position.drive_zoom) == ((0.0, -8.0, 1.0), 1.2)
    world.tracker.note_command()
    assert world.tracker.position().drive_zoom is None


def test_move_by_another_app_is_noticed_from_the_picture():
    world = World()
    world.run(10)
    world.pan = 30.0
    world.run(1)
    assert world.state == "estimated"
    world.run(40)
    assert world.tracker.position().pose[0] == 30.0


def test_nothing_is_measured_while_the_camera_moves():
    world = World()
    for step in range(20):
        world.pan = step * 3.0
        world.run(1)
    assert world.found == []
    assert world.state == "unknown"


def test_two_frames_that_disagree_give_no_position():
    world = World()
    world.answer = lambda n: {"pan": 10.0 * n}
    world.run(10)
    position = world.tracker.position()
    assert (position.state, position.reason) == ("unknown", "disagree")
    assert position.pose is None


def test_no_match_is_repeated_with_growing_pauses():
    world = World()
    world.answer = lambda _n: {"success": False}
    world.run(3600)
    assert world.tracker.position().reason == "no_match"
    # 30, 60, 120 ... capped: a plain wall must not keep the processor busy
    assert 5 <= len(world.found) <= 10
    assert MEASURE_INTERVAL_MAX_SECONDS == 900


def test_zoomed_view_is_only_an_estimate():
    world = World()
    world.zoom = 2.0
    world.run(60)
    position = world.tracker.position()
    assert (position.state, position.reason) == ("estimated", "zoomed")
    assert position.pose[2] == 2.0
    assert len(world.found) == 2


def test_known_position_survives_the_night_until_something_moves():
    world = World()
    world.run(10)
    world.brightness = 10
    world.run(300)
    assert world.state == "known"
    world.tracker.note_command()
    world.run(60)
    position = world.tracker.position()
    assert (position.state, position.reason) == ("unknown", "dark")
    world.brightness = 120
    world.run(1000)
    assert world.state == "known"


def test_stale_and_repeated_frames_prove_nothing():
    world = World()
    old = world.sample()
    for _ in range(20):
        world.now += 1.0
        world.tracker.tick(old)
    assert world.found == []
    world.tracker.tick(None)
    assert world.tracker.position().reason == "no_frames"


def test_result_is_dropped_when_the_camera_moves_during_the_measurement():
    world = World()

    def answer(_n):
        world.tracker.note_command()
        return {}

    world.answer = answer
    world.run(6)
    assert world.state != "known"


def test_something_passing_the_lens_does_not_cost_a_new_measurement():
    world = World()
    world.run(10)
    world.pan = 50.0  # a bird fills the picture
    world.run(1)
    world.pan = 0.0
    world.run(6)
    assert world.state == "known"
    assert len(world.found) == 2


def test_measurement_failure_is_reported_not_raised():
    world = World()

    def answer(_n):
        raise OSError("broken map")

    world.answer = answer
    world.run(10)
    assert world.tracker.position().reason == "error"


def test_photo_gets_the_position_of_the_moment_it_was_taken():
    world = World()
    world.run(10)
    first_view = WALL + world.now
    world.tracker.note_command()
    moving = WALL + world.now + 0.5
    world.pan = 40.0
    world.run(3)
    waiting = WALL + world.now
    assert world.tracker.position_at(waiting) == ("pending", None)
    world.run(40)
    state, position = world.tracker.position_at(first_view)
    assert (state, position.pose[0]) == ("known", 0.0)
    assert world.tracker.position_at(moving)[0] == "unknown"
    assert world.tracker.position_at(WALL + world.now)[1].pose[0] == 40.0
    assert world.tracker.position_at(WALL)[0] == "unknown", "before the app ran"


def test_watch_time_counts_only_while_the_detector_runs():
    world = World()
    world.run(10)
    world.run(100, detector_active=True)
    world.run(50, detector_active=False)
    world.run(1, detector_active=True, following=True)
    world.tracker.note_command()
    view = world.views[0]
    assert view.detector_seconds == pytest.approx(100.0)
    assert view.following is False
    assert view.ended_at - view.started_at == pytest.approx(160.0, abs=3.0)
    last = world.views[-1]
    assert (last.detector_seconds, last.following) == (pytest.approx(1.0), True)


def test_drive_result_is_used_without_measuring():
    world = World()
    world.run(10)
    measured = len(world.found)
    world.tracker.begin_drive()
    world.pan = 25.0
    world.run(30)
    assert world.state == "estimated"
    world.tracker.end_drive((25.0, -8.0, 1.0), seen_at=WALL + world.now)
    world.run(30)
    assert world.tracker.position().pose[0] == 25.0
    assert len(world.found) == measured
    assert world.tracker.position_at(WALL + world.now)[0] == "known"


def test_failed_drive_is_measured_again():
    world = World()
    world.run(10)
    world.tracker.begin_drive()
    world.pan = 25.0
    world.tracker.end_drive(None, seen_at=WALL + world.now)
    assert world.state == "estimated"
    world.run(40)
    assert (world.state, world.tracker.position().pose[0]) == ("known", 25.0)


@pytest.mark.real_pictures
def test_pictures_are_told_apart_by_camera_motion_not_by_light():
    from tests.ptz_map_sim import render, sim_camera

    camera = sim_camera()
    before = small_grey(render(camera, 0, -8))
    assert compare_pictures(before, small_grey(render(camera, 0, -8))) == "still"
    assert compare_pictures(before, small_grey(render(camera, 2, -8))) == "moved"
    assert compare_pictures(before, small_grey(render(camera, 60, -8))) == "moved"
    dimmer = (before * 0.6).astype(np.uint8)
    assert compare_pictures(before, dimmer) == "still"
    assert compare_pictures(before, (before * 0.1).astype(np.uint8)) == "unclear"
    assert compare_pictures(before, np.full_like(before, 128)) != "still"


def test_hours_before_following_do_not_count_as_following():
    """Following begins while the camera still stands at its overview."""
    world = World()
    world.run(3600, detector_active=True)
    noticed = WALL + world.now
    world.run(3, detector_active=True, following=True)
    world.tracker.note_command()
    stored = {view.started_at: view for view in world.views}.values()
    before, during = sorted(stored, key=lambda view: view.started_at)
    assert (before.following, during.following) == (False, True)
    assert before.detector_seconds > 3500
    assert during.detector_seconds <= 3
    assert during.position == before.position
    state, position = world.tracker.position_at(noticed)
    assert (state, position.pose) == ("known", (0.0, -8.0, 1.0))


def test_view_that_opens_while_following_is_marked():
    world = World()
    world.run(20, detector_active=True, following=True)
    assert {view.following for view in world.views} == {True}
    world.run(20, detector_active=True)
    assert not world.views[-1].following


def test_night_is_no_watch_time():
    world = World()
    world.run(60, detector_active=True)
    day = world.views[-1].detector_seconds
    assert day > 50
    world.brightness = 10
    world.run(600, detector_active=True)
    world.tracker.note_command()
    assert sum({id(v): v.detector_seconds for v in world.views}.values()) <= day + 1
