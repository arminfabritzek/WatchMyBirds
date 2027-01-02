"""Every call WatchMyBirds makes into ``image-guided-ptz``, against its simulator.

This file runs unchanged inside the built image, without a network. Several
scenes and tolerances are used instead of exact numbers, because image matching
rounds differently from processor to processor.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("image_guided_ptz")

from core.ptz_map_core import PtzMap
from core.ptz_map_geometry import angle_between
from core.ptz_map_position import FrameSample
from core.ptz_map_rig import NoMotionDriver, load_package, open_measuring_controller
from core.ptz_map_setup import SetupError, install_setup
from tests.ptz_map_sim import SimLink, build_setup, render, sim_camera
from utils.camera_storage import CameraStorage
from utils.path_manager import PathManager

SEEDS = (5, 3)
KNOWN_WITHIN_DEG = 2.0


@pytest.fixture(scope="module", params=SEEDS, ids=lambda seed: f"scene{seed}")
def scene(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("sim")
    os.environ.setdefault("IMAGE_GUIDED_PTZ_HOME", str(root / "home"))
    return request.param, build_setup(root / "setup", request.param)


class Station:
    """WatchMyBirds around one simulated camera; the clock is moved by hand."""

    def __init__(
        self, base: Path, seed: int, *, world: Any = None, **camera: Any
    ) -> None:
        self.paths = PathManager(str(base))
        self.storage = CameraStorage(str(base / "cameras.yaml"))
        self.storage.add_camera(ip="192.0.2.10", name="Test")
        self.camera = sim_camera(seed, world=world, **camera)
        self.link = SimLink(self.camera)
        self.live = False  # True: the stream shows where the camera really looks
        self.follower: Any = None
        self.view = (0.0, -8.0, 1.0)
        self.now = 5000.0
        self.frames = 0
        self.blank = False
        self.database = base / "images.db"
        self.map = PtzMap(
            frame_provider=self.sample,
            detector_active=lambda: True,
            camera_provider=self.active_camera,
            storage_provider=lambda: self.storage,
            paths_provider=lambda: self.paths,
            connect=self.connect,
            clock=lambda: self.now,
            follower=lambda: self.follower,
            camera_link=self.link.camera_link,
        )

    def connect(self):
        import sqlite3

        from utils.db.connection import _init_schema

        fresh = not self.database.exists()
        conn = sqlite3.connect(self.database)
        conn.row_factory = sqlite3.Row
        if fresh:
            _init_schema(conn)
        return closing(conn)

    def active_camera(self):
        return self.storage.get_camera(0)

    def sample(self) -> FrameSample:
        self.frames += 1
        frame = (
            np.full((448, 800, 3), 128, np.uint8)
            if self.blank
            else render(
                self.camera, *(self.camera.true_pose() if self.live else self.view)
            )
        )
        return FrameSample(frame, self.frames, 1.7e9 + self.now, self.now)

    def run(self, seconds: int) -> None:
        for _ in range(seconds):
            self.now += 1.0
            self.map.run_once()

    def offer(self, setup: Path, name: str = "garden") -> None:
        shutil.copytree(setup, self.paths.get_ptz_map_inbox_dir() / name)


@pytest.fixture
def station(scene, tmp_path) -> Station:
    seed, setup = scene
    station = Station(tmp_path, seed)
    station.offer(setup)
    station.map.use_setup(0, "garden")
    return station


def test_measuring_controller_cannot_move_the_camera(scene, tmp_path):
    api = load_package(tmp_path / "work")
    controller, _ = open_measuring_controller(api, scene[1])
    assert isinstance(controller.rig.driver, NoMotionDriver)
    with pytest.raises(PermissionError):
        controller.rig.driver.pulse(pan=1, duration_ms=100)


def test_the_seed_changes_what_the_camera_does(scene, tmp_path, monkeypatch):
    """Another ``PTZ_TEST_SEED`` is another run, and the same one the same run."""
    from core import ptz_core, ptz_owner

    def drive(name: str, seed: str) -> list[tuple[float, ...]]:
        monkeypatch.setenv("PTZ_TEST_SEED", seed)
        ptz_owner.reset_for_tests()
        testing = sys.modules["image_guided_ptz.testing"]
        testing.restart()
        station = Station(tmp_path / name, scene[0])
        monkeypatch.setattr(ptz_core, "_get_cached_client", lambda _id: station.link)
        station.live = True
        station.offer(scene[1])
        station.map.use_setup(0, "garden")
        commands = []
        start = station.camera.start_motion

        def noted(at, *velocity):
            commands.append((round(at, 3), *velocity))
            return start(at, *velocity)

        station.camera.start_motion = noted
        map_id = station.map.status()["map"]["id"]
        station.map.drive_to(map_id, *station.map._map.view.to_fraction(30.0, -20.0))
        assert station.map._map.driver.wait(60)
        station.map.stop()
        assert commands
        return commands

    first = drive("first", "11")
    assert drive("again", "11") == first
    assert drive("other", "12") != first


def test_building_the_map_leaves_no_trace_in_the_chance_of_the_test(tmp_path):
    """Else a test alone, which builds the map, is another run than in a series."""
    testing = sys.modules["image_guided_ptz.testing"]
    camera = sim_camera(5)
    build_setup(tmp_path / "setup", 5)
    after_building = render(camera, 3.0, -9.0)
    testing.restart()
    assert (after_building == render(camera, 3.0, -9.0)).all()


def test_every_known_view_is_within_two_degrees(station):
    known = 0
    views = [(p, t, z) for p in (-38, -15, 0, 22, 38) for t in (-3, -26) for z in (1,)]
    for view in [*views, (10, -12, 1.2)]:
        station.view = view
        station.map.note_command(0)
        station.run(40)
        position = station.map.status()["position"]
        if position["state"] != "known":
            continue
        known += 1
        error = angle_between((position["pan"], position["tilt"]), view[:2])
        assert error <= KNOWN_WITHIN_DEG, (view, position)
        assert len(position["outline"]) == 32
    assert known >= 8, "most views of a textured scene must be found"


def test_zoomed_view_is_shown_as_an_estimate(station):
    station.view = (10.0, -12.0, 2.0)
    station.run(40)
    position = station.map.status()["position"]
    assert position["state"] == "estimated"
    assert position["reason"] == "zoomed"
    assert position["zoom"] == pytest.approx(2.0, rel=0.1)


def test_plain_wall_gives_no_frame(station):
    station.blank = True
    station.map.note_command(0)
    station.run(40)
    position = station.map.status()["position"]
    assert (position["state"], position["outline"]) == ("unknown", None)


def test_photo_taken_before_the_measurement_is_filled_in_afterwards(station):
    from utils.db.images import insert_image

    station.run(3)
    captured = 1.7e9 + station.now
    fields = station.map.photo_fields(captured)
    assert fields["ptz_position_state"] == "pending"
    stamp = time.strftime("%Y%m%d_%H%M%S_000000", time.localtime(captured))
    with station.connect() as conn:
        insert_image(conn, {"filename": f"{stamp}.jpg", "timestamp": stamp, **fields})
    station.run(10)
    with station.connect() as conn:
        row = conn.execute("SELECT * FROM images").fetchone()
        assert row["ptz_position_state"] == "known"
        assert angle_between((row["ptz_pan"], row["ptz_tilt"]), (0, -8)) <= 2
        assert row["ptz_map_id"] == station.map.status()["map"]["id"]
        station.run(120)
        interval = conn.execute("SELECT * FROM ptz_view_intervals").fetchall()
    assert len(interval) == 1
    assert interval[0]["state"] == "known"
    assert interval[0]["detector_seconds"] > 60


def test_take_over_needs_the_current_view_on_the_map(scene, tmp_path):
    seed, setup = scene
    station = Station(tmp_path, seed)
    station.offer(setup)
    station.blank = True
    with pytest.raises(SetupError, match="view_not_found"):
        station.map.use_setup(0, "garden")
    station.blank = False
    station.view = (0.0, -8.0, 2.5)
    with pytest.raises(SetupError, match="zoomed_in"):
        station.map.use_setup(0, "garden")
    assert station.map.status() == {"available": False, "problem": None}
    key = station.storage.get_camera(0)["ptz_map_key"]
    assert list(station.paths.get_ptz_map_camera_dir(key).iterdir()) == []
    assert (station.paths.get_ptz_map_inbox_dir() / "garden").is_dir()


def test_replaced_map_is_kept_and_positions_do_not_mix(station, scene, tmp_path):
    first = station.map.status()["map"]["id"]
    other = build_setup(tmp_path / "other", scene[0])
    text = (other / "map" / "map.json").read_text()
    (other / "map" / "map.json").write_text(text + "\n")
    station.offer(other, "newer")
    station.map.use_setup(0, "newer")
    assert station.map.status()["map"]["id"] != first
    key = station.storage.get_camera(0)["ptz_map_key"]
    names = [
        p.name
        for p in station.paths.get_ptz_map_camera_dir(key).iterdir()
        if p.is_dir()
    ]
    assert len(names) == 2 and any(n.startswith("setup_replaced_") for n in names)


def test_only_the_newest_replaced_map_is_kept(tmp_path):
    setup = tmp_path / "camera" / "setup"
    for name in ("setup_replaced_20260101T000000Z", "setup_replaced_20991231T000000Z"):
        (setup.parent / name / "map").mkdir(parents=True)
    unrelated = setup.parent / "setup_mine"
    unrelated.mkdir()
    for text in ("old", "new"):
        prepared = tmp_path / "prepared"
        prepared.mkdir()
        (prepared / "text").write_text(text)
        install_setup(prepared, setup)

    assert (setup / "text").read_text() == "new"
    (kept,) = setup.parent.glob("setup_replaced_*")
    assert (kept / "text").read_text() == "old"
    assert unrelated.is_dir()


def test_map_follows_the_camera_when_another_one_is_deleted(station):
    station.storage.add_camera(ip="192.0.2.11", name="Second")
    station.storage.delete_camera(1)
    station.map.refresh_map()
    assert station.map.status()["available"] is True
    station.storage.delete_camera(0)
    station.storage.add_camera(ip="192.0.2.12", name="Third")
    station.map.refresh_map()
    assert station.map.status()["available"] is False
