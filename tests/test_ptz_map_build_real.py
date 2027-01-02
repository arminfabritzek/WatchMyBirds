"""The package's own setup command, started by the app, against a camera on the
network: digest login, still pictures, ONVIF moves.

The camera and the command run faster than real time. The full setup takes some
minutes even so and runs only with ``PTZ_MAP_FULL_SETUP=1``.
"""

from __future__ import annotations

import http.server
import json
import os
import signal
import sys
import threading
import time

import pytest

pytest.importorskip("image_guided_ptz")

from core import ptz_core, ptz_map_build, ptz_owner
from core.ptz_map_build import MapBuilder
from core.ptz_map_core import PtzMap
from core.ptz_map_position import FrameSample
from tests import ptz_onvif_camera as network
from tests.test_ptz_map_build import process_list
from utils.camera_storage import CameraStorage
from utils.path_manager import PathManager

SPEED = float(os.environ.get("PTZ_MAP_TEST_SPEED", "6"))


def see_like_the_tests(monkeypatch, folder, garden) -> None:
    """The command is a process of its own: it gets the same exact pictures."""
    testing = sys.modules.get("image_guided_ptz.testing")
    if testing is None or not testing.is_installed():
        return
    real = MapBuilder._environment

    def environment(builder):
        env, secrets = real(builder)
        chosen = ("PTZ_TEST_SEED", "PTZ_SIM_END_STOP")
        env |= {name: os.environ[name] for name in chosen if name in os.environ}
        env["PTZ_MAP_TEST_GARDEN"] = json.dumps(garden)
        return testing.child_env(folder, env), secrets

    monkeypatch.setattr(MapBuilder, "_environment", environment)


class NetworkStation:
    def __init__(self, base, monkeypatch, **camera) -> None:
        garden = {"start_tilt": -8.0, **camera}
        params = network.garden_params(**garden)
        see_like_the_tests(monkeypatch, base / "child", garden)
        self.camera = network.OnvifCamera(params, speed=SPEED).start()
        self.storage = CameraStorage(str(base / "cameras.yaml"))
        self.storage.add_camera(
            ip="127.0.0.1",
            port=self.camera.port,
            username=network.USER,
            password=network.PASSWORD,
            name="Garden",
        )
        monkeypatch.setattr(ptz_core, "get_camera_storage", lambda: self.storage)
        self.paths = PathManager(str(base))
        self.frames = 0
        self.map = self.app()

    def app(self) -> PtzMap:
        map_ = PtzMap(
            frame_provider=self.sample,
            detector_active=lambda: True,
            camera_provider=lambda: self.storage.get_camera(0),
            storage_provider=lambda: self.storage,
            paths_provider=lambda: self.paths,
        )
        map_.builder._command = lambda arguments: [
            sys.executable,
            "-m",
            "tests.ptz_map_fast_command",
            str(SPEED),
            *arguments,
        ]
        return map_

    @property
    def builder(self) -> MapBuilder:
        return self.map.builder

    def sample(self) -> FrameSample:
        self.frames += 1
        now = time.time()
        return FrameSample(self.camera.picture(), self.frames, now, time.monotonic())

    def until(self, condition, seconds: float = 120) -> None:
        end = time.monotonic() + seconds
        while not condition():
            assert time.monotonic() < end, self.builder.status()["job"]
            time.sleep(0.05)

    def step(self, name: str) -> str:
        steps = self.builder.status()["job"]["steps"]
        return next(s["status"] for s in steps if s["step"] == name)


@pytest.fixture
def station(request, tmp_path, monkeypatch):
    # Little slack in the gear unless a test asks for more: fewer moves, less time.
    camera = getattr(request, "param", {"backlash_tilt_deg": 0.5})
    station = NetworkStation(tmp_path, monkeypatch, **camera)
    yield station
    station.builder.shutdown()
    station.camera.close()


def test_wrong_login_is_reported_before_any_move(station):
    station.storage.update_camera(0, password="wrong")
    station.builder.start()
    station.builder.join(60)
    job = station.builder.status()["job"]
    assert (job["state"], job["reason"]) == ("refused", "login")
    assert station.camera.moves == []


# The 3 degrees of slack that common cheap cameras have.
@pytest.mark.parametrize("station", [{}], ids=["usual_slack"], indirect=True)
def test_stop_restart_and_resume_with_the_real_command(station, tmp_path):
    station.builder.start()
    station.until(lambda: station.step("bringup") == "running")
    listed = process_list(station.builder._child.pid)
    assert "ptz_map_fast_command" in listed
    station.until(lambda: station.step("calibrate") == "running")
    station.until(lambda: station.camera.moving)

    station.builder.shutdown()  # the app ends in the middle of a move
    time.sleep(0.5)
    assert not station.camera.moving
    moves = len(station.camera.moves)

    station.map = station.app()
    assert station.builder.resume_after_restart()
    station.until(lambda: len(station.camera.moves) > moves)
    assert station.step("bringup") == "done"
    station.until(lambda: station.step("calibrate") == "running")
    station.until(lambda: station.camera.moving)
    station.builder.halt()
    station.builder.join(15)
    assert not station.camera.moving
    assert station.builder.status()["job"]["reason"] == "stopped"

    for path in tmp_path.rglob("*"):
        if path.is_file() and path.name != "cameras.yaml":
            assert network.PASSWORD.encode() not in path.read_bytes(), path.name
    assert network.PASSWORD not in listed


def to_calibration(station) -> None:
    station.builder.start()
    station.until(lambda: station.step("calibrate") == "running")
    station.until(lambda: station.camera.moving)


@pytest.mark.parametrize("dark", [False, True])
def test_camera_stops_when_the_command_is_killed_in_a_move(station, dark):
    to_calibration(station)
    station.camera.dark = dark
    os.kill(station.builder._child.pid, signal.SIGKILL)
    assert station.camera.moving
    station.until(lambda: not station.camera.moving, 5)
    if dark:
        station.builder.join(30)
        assert station.builder.status()["job"]["reason"] == "dark"
        assert not station.camera.moving


def test_camera_stops_when_the_network_is_back(station, monkeypatch):
    monkeypatch.setattr(ptz_map_build, "CAMERA_RETRY_SECONDS", 1)
    monkeypatch.setattr(ptz_map_build, "CAMERA_WAIT_SECONDS", 4)
    monkeypatch.setattr(ptz_owner, "HANDOVER_TIMEOUT_SEC", 0.5)
    to_calibration(station)
    station.camera.offline = True
    station.builder.join(90)
    job = station.builder.status()["job"]
    assert (job["state"], job["reason"]) == ("paused", "camera_away")
    assert station.camera.moving  # nothing can reach it
    with pytest.raises(ptz_owner.LeaseRefused), ptz_owner.motion(0):
        pass
    station.camera.offline = False
    station.until(lambda: not station.camera.moving, 15)


def test_setup_from_a_close_up_begins_with_the_widest_view(station):
    station.camera._move(0.0, 0.0, 1.0)
    time.sleep(0.5)
    station.camera._stop()
    assert station.camera.pose()[2] > 2
    station.builder.start()
    station.until(lambda: station.step("bringup") == "done")
    assert station.camera.pose()[2] < 1.2
    station.builder.halt()
    station.builder.join(15)
    assert station.builder.status()["job"]["reason"] == "stopped"


@pytest.mark.parametrize("answer", [200, 404, 501])
def test_wrong_port_is_told_from_a_fixed_camera(station, answer):
    class Page(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - name given by the base class
            self.send_response(answer)
            self.send_header("Content-Length", "13")
            self.end_headers()
            self.wfile.write(b"<html></html>")

        def log_message(self, *_args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    right = station.camera.port
    station.storage.update_camera(0, port=server.server_address[1])
    station.builder.start()
    station.builder.join(60)
    server.shutdown()
    assert station.builder.status()["job"]["reason"] == "not_onvif"

    station.storage.update_camera(0, port=right)
    station.camera.declares_move = False
    station.builder.start()
    station.builder.join(60)
    assert station.builder.status()["job"]["reason"] == "cannot_turn"


@pytest.mark.skipif(
    os.environ.get("PTZ_MAP_FULL_SETUP") != "1", reason="takes several minutes"
)
def test_complete_setup_gives_a_usable_map(station):
    station.builder.start()
    station.builder.join(3600)
    job = station.builder.status()["job"]
    assert job["state"] == "done", job
    assert station.map.status()["available"]
