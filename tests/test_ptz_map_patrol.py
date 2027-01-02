"""Places and the patrol: a simulated camera keeps its schedule and yields."""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("image_guided_ptz")

from core import ptz_core, ptz_map_places, ptz_owner
from core.ptz_map_drive import DriveRefused
from core.ptz_map_geometry import angle_between
from core.ptz_map_places import CLICK_PLACE, PlaceNames, due_at, in_window
from tests.ptz_map_sim import build_setup
from tests.test_ptz_map_contract import Station
from tests.test_ptz_map_drive import Follower, stops_follow_starts

CAMERA = 0
SNOW = np.full((448, 800, 3), 200, np.uint8)
MORNING = datetime(2026, 5, 4, 5, 0).timestamp()  # local time


class WatchingFollower(Follower):
    def __init__(self) -> None:
        super().__init__()
        self.state = "overview"

    def status(self) -> dict:
        return {"state": self.state, "external_pause_reason": self.reason}


class PatrolStation(Station):
    """One virtual clock for the camera, WatchMyBirds and the time of day."""

    def __init__(self, base, seed, **camera) -> None:
        super().__init__(base, seed, **camera)
        self.live = True
        self.dark = False
        self.follower = WatchingFollower()
        self.map._wall = self.wall

    now = property(lambda self: self.camera.clock.now(), lambda self, _value: None)

    def wall(self) -> float:
        return MORNING + self.camera.clock.now()

    def sample(self):
        sample = super().sample()
        if self.dark:
            sample.frame[:] = sample.frame // 8
        return sample

    def pass_time(self, seconds: float, step: float = 30.0) -> None:
        end = self.now + seconds
        while self.now < end:
            self.camera.clock.sleep(step)
            self.map.run_once()
            assert self.driver.wait(60.0)

    @property
    def driver(self):
        return self.map._map.driver

    def places(self) -> dict:
        return {p["name"]: p for p in self.map.status()["places"]}


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("patrol")
    os.environ.setdefault("IMAGE_GUIDED_PTZ_HOME", str(root / "home"))
    return build_setup(root / "setup", 5)


@pytest.fixture
def station(setup, tmp_path, monkeypatch):
    from image_guided_ptz.stages import places as package_places

    ptz_owner.reset_for_tests()
    station = PatrolStation(tmp_path, 5)

    class Today(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(station.wall(), tz)

    monkeypatch.setattr(package_places, "datetime", Today)
    monkeypatch.setattr(
        ptz_owner, "time", SimpleNamespace(monotonic=lambda: station.now)
    )
    monkeypatch.setattr(ptz_core, "_get_cached_client", lambda _id: station.link)
    monkeypatch.setattr(ptz_map_places, "close_ups_supported", lambda: True)
    monkeypatch.setattr("core.ptz_map_drive.close_ups_supported", lambda: True)
    station.offer(setup)
    station.map.use_setup(CAMERA, "garden")
    ptz_core.add_motion_listener(station.map.note_command)
    yield station
    station.map.stop()
    ptz_owner.reset_for_tests()


def save(station, name, spot, *, half=0.02, **schedule):
    view = station.map._map.view
    x, y = view.to_fraction(*spot)
    station.map.save_place(
        station.map.status()["map"]["id"],
        name,
        {"interval_min": 60, "window": None, "dwell_s": 10, **schedule},
        (x - half, y - half, x + half, y + half),
    )
    assert station.driver.wait(60)
    return station.map.status()["drive"]["outcome"]


def wide(monkeypatch):
    """Places at the widest view, as on machines without proven close-ups."""
    monkeypatch.setattr("core.ptz_map_drive.close_ups_supported", lambda: False)


def test_places_are_saved_visited_changed_and_removed(station, monkeypatch):
    wide(monkeypatch)
    assert save(station, "Feeder", (30, -10)) == "saved"
    assert save(station, "巣箱", (-30, -15), interval_min=None) == "saved"
    places = station.places()
    assert set(places) == {"Feeder", "巣箱"}
    assert places["Feeder"]["interval_min"] == 60
    assert places["巣箱"]["interval_min"] is None
    with pytest.raises(DriveRefused, match="name_taken"):
        save(station, "巣箱", (0, -10))
    for name in ("", "   ", "x" * 61):
        with pytest.raises(DriveRefused, match="bad_name"):
            save(station, name, (0, -10))

    station.map.visit_place(places["Feeder"]["id"])
    assert station.driver.wait(60)
    drive = station.map.status()["drive"]
    assert (drive["kind"], drive["outcome"]) == ("visit", "arrived")
    assert angle_between(station.camera.true_pose()[:2], (30, -10)) <= 2.0
    assert station.map.status()["position"]["state"] == "known"

    station.map.update_place(
        places["巣箱"]["id"], {"interval_min": 30, "window": "08:00-16:00"}
    )
    changed = station.places()["巣箱"]
    assert (changed["interval_min"], changed["window"]) == (30, ["08:00", "16:00"])
    station.map.remove_place(places["巣箱"]["id"])
    assert set(station.places()) == {"Feeder"}
    assert PlaceNames(station.map._map.setup_dir).load() == {}
    with pytest.raises(DriveRefused, match="no_place"):
        station.map.visit_place(places["巣箱"]["id"])
    assert stops_follow_starts(station.link.log)


def test_clicks_never_become_places(station, monkeypatch):
    # The careful drive keeps the spot as a place of the package.
    monkeypatch.setattr(station.driver, "_start_pose", lambda *_args: None)
    station.map.drive_to(station.map.status()["map"]["id"], 0.6, 0.5)
    assert station.driver.wait(60)
    assert station.map._map.controller.get_place(CLICK_PLACE)
    assert station.places() == {}


def test_saving_the_current_view_keeps_where_it_looks(station):
    station.map.save_place(
        station.map.status()["map"]["id"], "Here", {"interval_min": None}
    )
    assert station.driver.wait(60)
    assert station.map.status()["drive"]["outcome"] == "saved"
    here = station.map._map.controller.get_place("Here")
    truth = station.camera.true_pose()
    assert angle_between((here["pan"], here["tilt"]), truth[:2]) <= 2.0


@pytest.mark.parametrize(
    ("machine", "supported"),
    [
        ("arm64", True),
        ("aarch64", True),
        ("x86_64", True),
        ("AMD64", True),
        ("armv7l", False),
        ("", False),
    ],
)
def test_which_computers_may_take_close_ups(monkeypatch, machine, supported):
    monkeypatch.setattr(ptz_map_places.platform, "machine", lambda: machine)
    assert ptz_map_places.close_ups_supported() is supported


def test_close_up_is_refused_where_it_is_not_proven(station, monkeypatch):
    assert save(station, "Close", (20, -12), half=0.04) == "saved"
    place = station.places()["Close"]
    assert place["zoom"] > 1.3 and place["blocked"] is None
    monkeypatch.setattr(ptz_map_places, "close_ups_supported", lambda: False)
    assert station.places()["Close"]["blocked"] == "close_up_unproven"
    with pytest.raises(DriveRefused, match="close_up_unproven"):
        station.map.visit_place(place["id"])
    station.map.set_patrol(True)
    station.link.log.clear()
    station.pass_time(4000)
    assert station.link.log == []
    assert station.map.status()["patrol"]["reason"] == "no_places"


def test_blocked_zoom_is_named(station, monkeypatch):
    assert save(station, "Close", (20, -12), half=0.04) == "saved"
    runner = station.map._map.controller.runner
    monkeypatch.setattr(runner, "zoom_blocked", lambda _place: "Zoom nicht vermessen")
    assert station.places()["Close"]["blocked"] == "zoom_unmeasured"


def patrol_with(station, monkeypatch, spots, **schedule) -> None:
    wide(monkeypatch)
    for name, spot in spots.items():
        assert save(station, name, spot, **schedule) == "saved"
    station.map.drive_home()  # so that every visit begins with a real drive
    assert station.driver.wait(60)
    station.map.set_patrol(True)


def test_patrol_yields_to_the_user_and_comes_back(station, monkeypatch):
    patrol_with(station, monkeypatch, {"A": (30, -10), "B": (-30, -12)})
    station.pass_time(60)
    assert station.map.status()["patrol"]["reason"] == "user", (
        "saving was a user action"
    )
    fired = []

    def on_sleep(moving: bool) -> None:
        if not moving and not fired and station.link.log.count("start") > 1:
            fired.append(1)
            ptz_core.continuous_move(CAMERA, pan=0.3, duration_ms=200)
            station.link.log.append("USER")

    station.link.log.clear()
    station.link.on_sleep = on_sleep
    station.pass_time(330)
    assert fired
    log = station.link.log
    assert "start" not in log[log.index("USER") :]
    assert station.map.status()["drive"]["outcome"] == "stopped"
    assert ptz_owner.holder(CAMERA) is None
    assert station.places()["A"]["visits"] == 0, "an interrupted visit is not a visit"
    status = station.map.status()["patrol"]
    assert (status["state"], status["reason"]) == ("waiting", "user")
    station.pass_time(400)
    assert {p["visits"] for p in station.places().values()} == {1}
    assert station.map.status()["drive"]["outcome"] == "patrol_done"
    station.pass_time(10, step=1)
    assert station.map.status()["position"]["state"] == "known"


def test_patrol_yields_to_following(station, monkeypatch):
    patrol_with(station, monkeypatch, {"A": (30, -10)})
    fired = []

    def on_sleep(moving: bool) -> None:
        if not moving and not fired and station.link.log.count("start") > 1:
            fired.append(1)
            station.follower.state = "tracking"
            with ptz_owner.acting_as(ptz_owner.Owner.FOLLOW):
                ptz_core.continuous_move(CAMERA, pan=0.3, duration_ms=200)

    station.link.log.clear()
    station.link.on_sleep = on_sleep
    station.pass_time(900)
    assert fired and station.follower.reason == ""
    assert "pause" not in station.follower.calls[-1:], "following is never paused"
    assert station.places()["A"]["visits"] == 0
    assert station.map.status()["patrol"]["reason"] == "following"
    station.follower.state = "overview"
    station.pass_time(120)
    assert station.places()["A"]["visits"] == 1
    assert station.map.status()["patrol"]["state"] == "waiting"


def test_patrol_starts_after_the_boot_return_to_overview(station, monkeypatch):
    """The app parks the camera at every start, also with following switched off.
    Until a bird comes, the controller stays in the state that left behind."""
    from core.ptz_tracking_core import AutoPtzController

    camera = {"id": CAMERA, "ptz": {"enabled": False, "overview_preset": "home"}}
    monkeypatch.setattr(ptz_core, "find_any_ptz_camera", lambda: camera)
    following = AutoPtzController(
        camera_provider=lambda: None,
        command_runner=lambda _command: None,
        worker_enabled=False,
    )
    assert following.return_to_overview(allow_disabled=True)
    following.handle_no_detection()
    station.follower.state = following.status()["state"]

    patrol_with(station, monkeypatch, {"A": (30, -10)})
    station.pass_time(900)
    assert station.places()["A"]["visits"] == 1


def test_stop_button_and_switch_end_a_round(station, monkeypatch):
    patrol_with(station, monkeypatch, {"A": (30, -10)}, interval_min=15)
    seen = []

    def on_sleep(moving: bool) -> None:
        if not moving and station.driver.patrolling and station.link.log:
            seen.append(1)
            station.link.on_sleep = None
            action()

    action = lambda: ptz_core.stop(CAMERA)  # noqa: E731
    station.link.log.clear()
    station.link.on_sleep = on_sleep
    station.pass_time(400)
    assert seen and station.map.status()["patrol"]["reason"] == "user"
    action = lambda: station.map.set_patrol(False)  # noqa: E731
    station.link.log.clear()
    station.link.on_sleep = on_sleep
    station.pass_time(700)
    assert len(seen) == 2
    assert station.map.status()["patrol"] == {
        "enabled": False,
        "state": "off",
        "reason": None,
        "next_at": None,
    }
    station.link.log.clear()
    station.pass_time(3600)
    assert station.link.log == [] and ptz_owner.holder(CAMERA) is None


def test_nothing_due_sends_nothing(station, monkeypatch):
    patrol_with(station, monkeypatch, {"A": (30, -10)})
    station.pass_time(30)
    assert station.map.status()["patrol"]["reason"] == "user"
    while not station.places()["A"]["visits"]:
        station.pass_time(30)
    assert station.map.status()["patrol"]["reason"] == "due", "right after the round"
    station.pass_time(300)
    station.link.log.clear()
    station.pass_time(2400)
    assert station.link.log == []
    status = station.map.status()["patrol"]
    assert status["reason"] == "due" and status["next_at"] > station.wall()


def test_failed_visits_pause_the_patrol(station, monkeypatch):
    patrol_with(
        station,
        monkeypatch,
        {"A": (30, -10), "B": (-30, -12), "C": (0, -20)},
        interval_min=15,
    )
    station.pass_time(700)
    # Snow over the lens: bright, but nothing to recognise.
    monkeypatch.setattr(
        type(station.camera.world),
        "render",
        lambda self, *_a, **_k: SNOW.copy(),
    )
    station.pass_time(3000)
    status = station.map.status()["patrol"]
    assert status["reason"] in ("failed", "unsteady")
    assert status["next_at"] > station.wall()
    assert ptz_owner.holder(CAMERA) is None and not station.link.moving
    station.link.log.clear()
    station.pass_time(300)
    assert station.link.log == []


def test_patrol_waits_in_the_dark(station, monkeypatch):
    patrol_with(station, monkeypatch, {"A": (30, -10)}, interval_min=15)
    station.dark = True
    station.link.log.clear()
    station.pass_time(3600)
    assert station.link.log == []
    assert station.map.status()["patrol"]["reason"] == "dark"
    station.dark = False
    station.pass_time(120)
    assert station.places()["A"]["visits"] == 1


def test_offline_camera_is_tried_again_later(station, monkeypatch):
    patrol_with(station, monkeypatch, {"A": (30, -10)})
    monkeypatch.setattr("core.ptz_map_drive.time.sleep", lambda _s: None)
    station.link.offline = True
    station.pass_time(700)
    status = station.map.status()["patrol"]
    assert status["reason"] == "camera_error"
    station.link.offline = False
    station.pass_time(900)
    assert station.places()["A"]["visits"] == 1


def test_patrol_goes_on_after_a_restart(station, monkeypatch):
    patrol_with(station, monkeypatch, {"A": (30, -10)})
    station.pass_time(700)
    before = station.places()["A"]
    assert before["visits"] == 1
    station.map.stop()
    station.map._map = None
    station.map._stop.clear()  # as ``start`` does
    station.link.log.clear()
    station.camera.clock.sleep(600)
    station.map.refresh_map()
    assert station.map.status()["patrol"]["enabled"]
    station.pass_time(600)
    assert station.link.log == [], "the interval survives the restart"
    station.pass_time(3000)
    assert station.places()["A"]["visits"] == 2


def test_a_day_with_interruptions_keeps_its_schedule(station, monkeypatch):
    wide(monkeypatch)
    assert save(station, "Feeder", (30, -10), interval_min=60) == "saved"
    assert save(station, "Pond", (-30, -12), interval_min=120) == "saved"
    assert (
        save(station, "Hedge", (0, -20), interval_min=60, window="08:00-12:00")
        == "saved"
    )
    station.map.set_patrol(True)
    visited: dict[str, list[float]] = {}
    attempts = 0
    interrupted = 0

    def on_sleep(moving: bool) -> None:
        """Every fourth round is taken over, by turns by a bird and the user."""
        nonlocal interrupted
        drive = station.driver.status()
        if moving or not station.driver.patrolling or drive["id"] in rounds:
            return
        if station.driver._grip.moves < 2:
            return
        rounds[drive["id"]] = True
        if len(rounds) % 4 == 0:
            interrupted += 1
            owner = ptz_owner.Owner.FOLLOW if interrupted % 2 else ptz_owner.Owner.USER
            with ptz_owner.acting_as(owner):
                ptz_core.continuous_move(CAMERA, pan=0.4, duration_ms=300)

    rounds: dict[str, bool] = {}
    station.link.on_sleep = on_sleep
    for _ in range(19 * 60):
        hour = datetime.fromtimestamp(station.wall()).hour
        station.dark = hour < 6 or hour >= 20
        station.pass_time(60, step=60)
        for name, place in station.places().items():
            if place["visits"] > len(visited.setdefault(name, [])):
                visited[name].append(place["last_attempt"])
                attempts += 1
    assert interrupted >= 3
    hours = {n: [datetime.fromtimestamp(t).hour for t in v] for n, v in visited.items()}
    assert set(hours["Hedge"]) <= {8, 9, 10, 11}
    for name, interval in (("Feeder", 60), ("Pond", 120), ("Hedge", 60)):
        times = visited[name]
        gaps = [(b - a) / 60 for a, b in zip(times, times[1:], strict=False)]
        assert min(gaps) >= interval - 0.1, (name, gaps)
        # A takeover costs the rest of the round and the pause after the user.
        assert max(gaps) <= interval + 15, (name, gaps)
    assert len(visited["Feeder"]) >= 12 and len(visited["Pond"]) >= 6
    assert len(visited["Hedge"]) >= 3
    assert all(6 <= h < 20 for values in hours.values() for h in values)
    assert ptz_owner.holder(CAMERA) is None and not station.link.moving
    assert stops_follow_starts(station.link.log)
    assert station.follower.reason == ""


def test_hours_follow_the_package_rule():
    from image_guided_ptz import places as package

    for window in (None, ["08:00", "12:00"], ["22:00", "04:30"], ["06:00", "06:00"]):
        for minute in range(0, 1440, 15):
            local = datetime(2026, 5, 4, minute // 60, minute % 60)
            assert in_window(window, local) == package.in_window(window, local)


def test_a_place_that_was_never_visited_is_due_now():
    place = {"blocked": None, "interval_min": 60, "window": None, "last_attempt": None}
    now = datetime.now(UTC).timestamp()
    assert due_at(place, now) == now
    assert due_at({**place, "last_attempt": now}, now) == now + 3600
    assert due_at({**place, "interval_min": None}, now) is None
    assert due_at({**place, "blocked": "zoom_unmeasured"}, now) is None


def test_old_visit_pictures_go_and_the_inbox_stays(tmp_path):
    from core.technical_storage import prune_temporary_files
    from utils.path_manager import PathManager

    paths = PathManager(str(tmp_path))
    root = paths.get_ptz_map_root()
    old = [
        root / "abc123" / "setup" / "visits" / "2026-05-01" / "120000Z_a.jpg",
        root / "abc123" / "setup" / "places" / "log" / "create_a.json",
        root / "abc123" / "setup" / "patrol_runs" / "r.json",
        root / "work" / "data" / "sessions" / "20260501_visit" / "journal.jsonl",
    ]
    kept = [
        root / "abc123" / "setup" / "places" / "a.jpg",
        root / "abc123" / "setup" / "map" / "map.json",
        root / "abc123" / "setup" / "patrol_state.json",
        root / "inbox" / "setup" / "visits" / "2026-05-01" / "120000Z_a.jpg",
    ]
    fresh = root / "abc123" / "setup" / "visits" / "2026-05-14" / "120000Z_a.jpg"
    for path in (*old, *kept, fresh):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    now = time.time()
    for path in (*old, *kept):
        os.utime(path, (now - 15 * 86400,) * 2)
    os.utime(fresh, (now - 13 * 86400,) * 2)
    assert prune_temporary_files(paths, now) == len(old)
    assert not any(path.exists() for path in old)
    assert all(path.exists() for path in (*kept, fresh))
    assert not old[0].parent.exists() and not old[3].parent.exists()
