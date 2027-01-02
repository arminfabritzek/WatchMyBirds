"""Creating the camera map: every way a setup can end, go on or be stopped.

The package's command is replaced by a small program that follows a script, so
each exit code can be produced in seconds. The real command runs against a camera
on the network in ``test_ptz_map_build_real.py``.
"""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("image_guided_ptz")

from core import ptz_map_build, ptz_map_build_check, ptz_owner
from core.ptz_map_build import STEP_SECONDS, BuildRefused
from tests.ptz_map_sim import build_setup
from tests.test_ptz_map_contract import Station

PASSWORD = "S3cret&Nest-box"
USER = "bird-owner"
ADDRESS = "192.0.2.10"
ALL = list(STEP_SECONDS)

COMMAND = """
import json, os, shutil, signal, sys, time
from pathlib import Path
plan_file = Path(sys.argv[1]); args = sys.argv[2:]
home = Path(os.environ["IMAGE_GUIDED_PTZ_HOME"])
plan = json.loads(plan_file.read_text())
step = plan.pop(0) if plan else {"exit": 1}
plan_file.write_text(json.dumps(plan))
with plan_file.with_name("calls.jsonl").open("a") as calls:
    calls.write(json.dumps({"args": args, "env": dict(os.environ),
        "rig": json.loads((home / "data" / "rig.json").read_text())}) + "\\n")
def end(*_):
    signal.signal(signal.SIGTERM, lambda *_: os._exit(130))
    time.sleep(step.get("way_back", 0))
    os._exit(130)
signal.signal(signal.SIGTERM, end)
if "ignore_signals" in step:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
setup = home.parent / "setup"
if step.get("finished_setup"):
    shutil.copytree(step["finished_setup"], setup, dirs_exist_ok=True)
if "stages" in step:
    setup.mkdir(exist_ok=True)
    (setup / "setup_state.json").write_text(json.dumps({"stages": step["stages"]}))
if "bringup" in step:
    report = setup / "stage_reports" / "bringup"; report.mkdir(parents=True, exist_ok=True)
    (report / "bringup.json").write_text(json.dumps({"summary": step["bringup"]}))
if "home_usable" in step:
    report = home / "reports" / "setup" / "setup"; report.mkdir(parents=True, exist_ok=True)
    (report / "home_selection.json").write_text(json.dumps({"usable": step["home_usable"]}))
for text in step.get("print", []):
    print(text, flush=True)
plan_file.with_name("started").write_text("x")
time.sleep(step.get("sleep", 0))
os._exit(step["exit"])
"""

GOOD_MOVES = {a: {"moves": True, "sign_ok": True} for a in ("pan", "tilt", "zoom")}


def process_list(root: int) -> str:
    """What every user of the computer can see of ``root`` and all it started."""
    rows = []
    if Path("/proc/self/stat").exists():  # small images have no ``ps``
        for folder in Path("/proc").glob("[0-9]*"):
            try:
                # The name before it, in brackets, may contain spaces.
                parent = (folder / "stat").read_text().rpartition(")")[2].split()[1]
                command = (folder / "cmdline").read_bytes().replace(b"\0", b" ")
            except OSError:
                continue  # ended meanwhile
            rows.append((int(folder.name), int(parent), command.decode()))
    else:
        listed = subprocess.run(
            ["ps", "-axww", "-o", "pid=,ppid=,command="],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for line in listed.splitlines():
            pid, parent, command = line.split(None, 2)
            rows.append((int(pid), int(parent), command))
    family = {root}
    while more := {pid for pid, parent, _ in rows if parent in family} - family:
        family |= more
    return "\n".join(command for pid, _, command in rows if pid in family)


def stages(done: list[str] = ALL, **others: dict[str, Any]) -> dict[str, Any]:
    result = {name: {"status": "pending"} for name in ALL}
    result |= {name: {"status": "done", "seconds": 60} for name in done}
    return result | others


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    return build_setup(tmp_path_factory.mktemp("build") / "setup")


class Build:
    """A station whose setup command follows ``plan``."""

    def __init__(self, base: Path, monkeypatch, setup: Path) -> None:
        self.setup = setup
        self.station = Station(base, 5)
        self.station.live = True
        self.builder = self.station.map.builder
        self.scripts = base / "command"
        self.scripts.mkdir()
        (self.scripts / "command.py").write_text(COMMAND)
        self.plan_file = self.scripts / "plan.json"
        self.login = {
            "ip": ADDRESS,
            "port": 80,
            "username": USER,
            "password": PASSWORD,
            "profile_index": 0,
        }
        self.stops = 0
        self.events: list[str] = []  # stops, looks and zoom moves in their order
        self.zoom_direction = 1.0
        self.at_start = True
        self.offline = False
        monkeypatch.setattr(
            "core.ptz_core.connection_settings", lambda _id: dict(self.login)
        )
        monkeypatch.setattr("core.ptz_core.stop_until_confirmed", self._stop)
        monkeypatch.setattr("core.ptz_core.continuous_move", self._zoom)
        monkeypatch.setattr(ptz_map_build, "ZOOM_SETTLE_SECONDS", 0.0)
        self.answer: Any = {
            "nodes": [{}],
            "declared": {"continuous_pan_tilt": True},
        }
        monkeypatch.setattr(ptz_map_build, "_ask_camera", self._ask)
        monkeypatch.setattr(
            ptz_map_build, "same_view", lambda _reference, _picture: self.at_start
        )
        monkeypatch.setattr(ptz_map_build_check, "RETRY_SECONDS", 0.0)
        monkeypatch.setattr(ptz_map_build, "CAMERA_RETRY_SECONDS", 0.05)
        monkeypatch.setattr(ptz_map_build, "STREAM_DELAY_SECONDS", 0.05)
        link = self.builder._camera_link

        def connect(camera_id: int, width: int):
            self.events.append("look")
            if self.offline:
                raise ConnectionError
            return link(camera_id, width)

        self.builder._camera_link = connect
        self.renew()

    def renew(self) -> None:
        self.builder._command = lambda arguments: [
            sys.executable,
            str(self.scripts / "command.py"),
            str(self.plan_file),
            *arguments,
        ]

    def _zoom(self, _camera_id: int, *, zoom: float, duration_ms: int) -> None:
        self.events.append("zoom")
        link = self.station.link
        link.start_continuous(pan=0.0, tilt=0.0, zoom=zoom * self.zoom_direction)
        link.sleep(duration_ms / 1000)
        link.stop()

    def _stop(self, camera_id: int) -> threading.Event:
        self.stops += 1
        holder = ptz_owner.holder(camera_id)
        mine = holder is not None and holder.owner == ptz_owner.Owner.SETUP
        self.events.append("stop" if mine else "stop without the camera")
        done = threading.Event()
        done.set()
        return done

    def _ask(self, _camera_id: int) -> Any:
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def plan(self, *steps: dict[str, Any]) -> None:
        self.plan_file.write_text(json.dumps(steps))
        (self.scripts / "started").unlink(missing_ok=True)

    def run(self, *steps: dict[str, Any], **start: Any) -> dict[str, Any]:
        self.plan(*steps)
        self.builder.start(**start)
        return self.end()

    def go_on(self, *steps: dict[str, Any]) -> dict[str, Any]:
        self.plan(*steps)
        self.builder.resume()
        return self.end()

    def end(self) -> dict[str, Any]:
        self.builder.join(30)
        assert not self.builder.running
        holder = ptz_owner.holder(0)
        assert holder is None or holder.owner != ptz_owner.Owner.SETUP
        return self.job

    def wait_for_command(self) -> None:
        end = time.monotonic() + 20
        while not (self.scripts / "started").exists():
            assert time.monotonic() < end
            time.sleep(0.02)

    def wait_for_calls(self, count: int) -> None:
        end = time.monotonic() + 20
        while len(self.calls) < count:
            assert time.monotonic() < end
            time.sleep(0.02)
        time.sleep(0.3)  # until the command has set its signals

    @property
    def job(self) -> dict[str, Any]:
        return self.builder.status()["job"]

    @property
    def calls(self) -> list[dict[str, Any]]:
        path = self.scripts / "calls.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]

    @property
    def folder(self) -> Path:
        key = self.station.storage.get_camera(0)["ptz_map_key"]
        return self.station.paths.get_ptz_map_build_dir(key)

    @property
    def first(self) -> dict[str, Any]:
        return {"exit": 3, "bringup": GOOD_MOVES, "stages": stages(["bringup"])}

    def last(self, code: int = 0) -> dict[str, Any]:
        return {"exit": code, "finished_setup": str(self.setup), "stages": stages()}


@pytest.fixture
def build(tmp_path, monkeypatch, setup):
    build = Build(tmp_path, monkeypatch, setup)
    yield build
    build.builder.shutdown()


# ------------------------------------------------------------ the exit codes
def test_finished_setup_is_in_use_at_once(build):
    job = build.run(build.first, {"exit": 3}, build.last())
    assert (job["state"], job["percent"]) == ("done", 100)
    assert job["result"]["zoom_complete"] is True
    assert build.station.map.status()["available"]
    assert not (build.folder / "setup").exists()
    # The directions it was measured with belong to the map.
    assert (build.folder.with_name("setup") / "rig.json").is_file()
    limits = [c["args"][c["args"].index("--max-seconds") + 1] for c in build.calls]
    assert limits == ["1", "900", "900"]


def test_incomplete_zoom_still_gives_a_map_and_can_be_repeated(build):
    job = build.run(build.first, build.last(5))
    assert (job["state"], job["result"]["zoom_complete"]) == ("done", False)
    job = build.run({"exit": 3}, build.last(), kind="zoom")
    assert (job["state"], job["result"]["zoom_complete"]) == ("done", True)
    asked = ["--redo-zoom" in call["args"] for call in build.calls[-2:]]
    assert asked == [True, False]


def test_failed_criterion_keeps_the_old_map_and_repeats_the_test_drives(build):
    build.run(build.first, build.last())
    old = build.station.map.status()["map"]["id"]
    good = {"status": "done", "summary": {"global_success_rate": 0.97}}
    job = build.run(build.first, {**build.last(2), "stages": stages(localization=good)})
    assert (job["state"], job["reason"]) == ("failed", "selfcheck")
    assert build.station.map.status()["map"]["id"] == old
    build.plan({"exit": 3, "sleep": 30})
    build.builder.resume()
    build.wait_for_command()
    state = json.loads((build.folder / "setup" / "setup_state.json").read_text())
    assert state["stages"]["selfcheck"]["status"] == "pending"
    assert state["stages"]["localization"]["status"] == "done"


def test_map_that_cannot_locate_itself_has_to_be_made_again(build):
    bad = {"status": "done", "summary": {"global_success_rate": 0.6}}
    job = build.run(build.first, {**build.last(2), "stages": stages(localization=bad)})
    assert (job["state"], job["reason"]) == ("failed", "map_unreliable")
    with pytest.raises(BuildRefused):
        build.builder.resume()


def test_step_that_fails_twice_can_be_tried_again(build):
    failed = stages(["bringup"], calibrate={"status": "failed"})
    job = build.run(build.first, {"exit": 1, "stages": failed})
    assert (job["state"], job["reason"]) == ("failed", "step")
    assert job["step"] == "calibrate"
    assert build.go_on(build.last())["state"] == "done"


def test_changed_start_view_pauses_until_it_is_back(build):
    build.at_start = True
    job = build.run(build.first, *[{"exit": 4}] * 4)
    assert (job["state"], job["reason"]) == ("paused", "view_changed")
    assert build.go_on(build.last())["state"] == "done"


def test_command_that_fails_without_a_step_is_tried_again(build):
    assert build.run(build.first, {"exit": 1}, build.last())["state"] == "done"


def test_command_that_is_killed_again_and_again(build):
    job = build.run(build.first, *[{"exit": 137}] * 9)
    assert (job["state"], job["reason"]) == ("failed", "interrupted")


def test_missing_package_in_the_command(build):
    job = build.run({"exit": 70})
    assert (job["state"], job["reason"]) == ("failed", "package_missing")


def test_setup_without_progress_ends(build, monkeypatch):
    monkeypatch.setattr(ptz_map_build, "MAX_CHUNKS", 3)
    job = build.run(build.first, *[{"exit": 3}] * 9)
    assert (job["state"], job["reason"]) == ("failed", "too_long")


def test_hanging_command_is_ended(build, monkeypatch):
    monkeypatch.setattr(ptz_map_build, "CHUNK_OVERRUN_SECONDS", 0)
    job = build.run({"exit": 0, "sleep": 60, "ignore_signals": True})
    assert (job["state"], job["reason"]) == ("failed", "too_long")
    assert build.stops >= 1


# ---------------------------------------------------------- what the camera can do
def test_reversed_axes_are_found_and_told_to_the_package(build):
    reversed_tilt = {**GOOD_MOVES, "tilt": {"moves": True, "sign_ok": False}}
    job = build.run(
        {**build.first, "bringup": reversed_tilt}, build.first, build.last()
    )
    assert job["state"] == "done"
    assert "invert_tilt" not in build.calls[0]["rig"]
    assert [c["rig"].get("invert_tilt") for c in build.calls[1:]] == [True, True]
    rig = json.loads((build.folder.with_name("setup") / "rig.json").read_text())
    assert rig["invert_tilt"] is True


def test_directions_that_stay_wrong_are_reported_after_the_first_step(build):
    wrong = {**build.first, "bringup": {**GOOD_MOVES, "pan": {"moves": True}}}
    job = build.run(wrong, wrong)
    assert (job["state"], job["reason"]) == ("failed", "directions")


@pytest.mark.parametrize(
    ("still", "reason"),
    [
        (["pan"], "cannot_pan"),
        (["tilt"], "cannot_tilt"),
        (["pan", "tilt"], "cannot_pan_tilt"),
    ],
)
def test_camera_that_does_not_turn_is_reported_after_the_first_step(
    build, still, reason
):
    moves = GOOD_MOVES | {axis: {"moves": False} for axis in still}
    failed = stages([], bringup={"status": "failed"})
    job = build.run({"exit": 1, "bringup": moves, "stages": failed})
    assert (job["state"], job["reason"]) == ("failed", reason)


def test_camera_without_zoom_gets_a_map(build):
    moves = GOOD_MOVES | {"zoom": {"moves": False}}
    job = build.run({**build.first, "bringup": moves}, build.last(5))
    assert (job["state"], job["has_zoom"]) == ("done", False)


def test_unusable_home_view_can_be_replaced_by_the_current_one(build):
    failed = stages(["bringup", "calibrate", "range", "map"], home={"status": "failed"})
    job = build.run(build.first, {"exit": 1, "home_usable": False, "stages": failed})
    assert (job["state"], job["reason"]) == ("failed", "home_unusable")
    build.plan({"exit": 0}, build.last())
    build.builder.use_current_view()
    assert build.end()["state"] == "done"
    assert build.calls[-2]["args"][0] == "set-home"


# ------------------------------------------------------- before the camera moves
def refused(build: Build, reason: str, **start: Any) -> None:
    job = build.run(**start)
    assert (job["state"], job["reason"]) == ("refused", reason)
    assert build.calls == []


def test_login_is_needed(build):
    build.login["password"] = ""
    refused(build, "no_login")


def test_fixed_camera_is_refused_at_once(build):
    build.answer = {"nodes": [{}], "declared": {"continuous_pan_tilt": False}}
    refused(build, "cannot_turn")


def test_camera_that_does_not_answer(build):
    build.answer = ConnectionError("refused")
    refused(build, "no_answer")


def test_camera_without_still_pictures(build):
    build.offline = True
    refused(build, "no_snapshot")


def test_no_picture_from_the_stream(build):
    build.builder._frame_provider = lambda: None
    refused(build, "no_picture")


def test_darkness_and_night_view(build):
    from dataclasses import replace

    sample = build.builder._frame_provider
    bright = sample().frame
    dark = (bright * 0.2).astype(np.uint8)
    grey = np.repeat(bright.mean(axis=2, keepdims=True), 3, axis=2).astype(np.uint8)
    build.builder._frame_provider = lambda: replace(sample(), frame=dark)
    refused(build, "dark")
    build.builder._frame_provider = lambda: replace(sample(), frame=grey)
    refused(build, "night_view")
    assert build.run(build.first, build.last(), night_allowed=True)["state"] == "done"


def test_plain_view_and_other_view(build):
    build.station.live = False  # the stream shows another part of the garden
    build.station.view = (40.0, -8.0, 1.0)
    refused(build, "other_view")
    build.station.live = True
    from dataclasses import replace
    from types import SimpleNamespace

    plain = np.full((450, 800, 3), (90, 150, 110), np.uint8)
    sample = build.builder._frame_provider
    build.builder._frame_provider = lambda: replace(sample(), frame=plain)
    frames = SimpleNamespace(
        read=lambda: SimpleNamespace(image=plain), close=lambda: None
    )
    build.builder._camera_link = lambda *_: SimpleNamespace(frames=frames)
    refused(build, "plain_view")


def test_full_disk(build, monkeypatch):
    monkeypatch.setattr(ptz_map_build, "KEEP_FREE_BYTES", 1 << 60)
    refused(build, "disk_full")


def test_a_refused_login_is_told_from_a_lost_connection():
    fault = RuntimeError("anything")
    fault.subcodes = ["{http://www.onvif.org/ver10/error}NotAuthorized"]
    assert ptz_map_build_check._connection_problem(fault) == "login"
    assert ptz_map_build_check._connection_problem(TimeoutError()) == "no_answer"


# --------------------------------------------------- pause, stop, restart, offline
def test_pause_lets_the_camera_go_back_first(build):
    build.plan(build.first, {"exit": 0, "sleep": 60, "way_back": 1.0})
    build.builder.start()
    build.wait_for_command()
    while len(build.calls) < 2:
        time.sleep(0.02)
    time.sleep(0.3)
    begun = time.monotonic()
    build.builder.pause()
    job = build.end()
    assert (job["state"], job["reason"]) == ("paused", "user")
    assert time.monotonic() - begun >= 1.0
    assert build.go_on(build.last())["state"] == "done"


@pytest.mark.parametrize("stubborn", [False, True])
def test_stop_halts_the_camera_within_seconds(build, stubborn):
    step = {"exit": 0, "sleep": 60, "way_back": 30}
    if stubborn:
        step["ignore_signals"] = True
    build.plan(step)
    build.builder.start()
    build.wait_for_command()
    time.sleep(0.3)
    stops, begun = build.stops, time.monotonic()
    ptz_owner.prepare_stop(0)  # what every Stop button of the app does
    job = build.end()
    assert (job["state"], job["reason"]) == ("paused", "stopped")
    assert time.monotonic() - begun < 5
    assert build.stops > stops


def test_only_the_release_of_an_arrow_does_not_halt_the_setup(build):
    """A Stop right after a refused press is as good as any other."""
    build.plan({"exit": 0, "sleep": 60})
    build.builder.start()
    build.wait_for_command()
    with pytest.raises(ptz_owner.LeaseRefused), ptz_owner.motion(0):
        pass
    assert ptz_owner.prepare_stop(0, release=True) is False
    assert build.job["state"] == "running"
    assert ptz_owner.prepare_stop(0) is True
    assert build.end()["reason"] == "stopped"


def test_setup_goes_on_after_a_restart_of_the_app(build, monkeypatch):
    build.plan(build.first, {"exit": 0, "sleep": 60}, build.last())
    build.builder.start()
    while len(build.calls) < 2:
        time.sleep(0.02)
    time.sleep(0.3)
    build.builder.shutdown()
    assert not build.builder.running
    stored = json.loads((build.folder / "job.json").read_text())
    assert stored["state"] == "running"

    again = ptz_map_build.MapBuilder(
        camera_provider=build.builder._camera_provider,
        storage_provider=build.builder._storage_provider,
        paths_provider=build.builder._paths_provider,
        frame_provider=build.builder._frame_provider,
        camera_link=build.builder._camera_link,
        install=build.builder._install,
        install_zoom=build.builder._install_zoom,
    )
    build.builder = again
    build.renew()
    stops = build.stops
    assert again.resume_after_restart() is True
    assert build.end()["state"] == "done"
    assert build.stops > stops  # it may have been left turning
    assert again.resume_after_restart() is False


def test_restart_finds_its_way_back_to_the_start_view(build):
    build.plan(build.first, {"exit": 0, "sleep": 60})
    build.builder.start()
    while len(build.calls) < 2:
        time.sleep(0.02)
    time.sleep(0.3)
    build.builder.halt()
    build.end()
    build.at_start = False
    job = build.go_on({"exit": 0})
    assert build.calls[-1]["args"] == ["return-home"]
    assert (job["state"], job["reason"]) == ("paused", "view_changed")
    # After somebody else moved the camera its own way back leads nowhere.
    build.builder.note_move(0)
    calls = len(build.calls)
    assert build.go_on()["reason"] == "view_changed"
    assert len(build.calls) == calls


def test_camera_that_comes_back_is_waited_for(build):
    link, looks = build.builder._camera_link, []

    def lost_for_a_while(camera_id: int, width: int):
        if len(build.calls) == 2 and len(looks) < 4:
            looks.append(1)
            raise ConnectionError
        return link(camera_id, width)

    build.builder._camera_link = lost_for_a_while
    assert build.run(build.first, {"exit": 1}, build.last())["state"] == "done"
    assert len(looks) == 4


def test_camera_that_stays_away_pauses(build, monkeypatch):
    monkeypatch.setattr(ptz_map_build, "CAMERA_WAIT_SECONDS", 0.3)
    build.plan({"exit": 1, "sleep": 1.0})
    build.builder.start()
    build.wait_for_command()
    build.offline = True
    job = build.end()
    assert (job["state"], job["reason"]) == ("paused", "camera_away")


def test_darkness_during_the_setup_pauses(build):
    from dataclasses import replace

    sample = build.builder._frame_provider
    build.plan({**build.first, "sleep": 1.0})
    build.builder.start()
    build.wait_for_command()
    build.builder._frame_provider = lambda: replace(
        sample(), frame=np.zeros((450, 800, 3), np.uint8)
    )
    job = build.end()
    assert (job["state"], job["reason"]) == ("paused", "dark")


def test_damaged_map_file_is_replaced_by_the_last_good_one(build):
    build.run(build.first, {"exit": 137, "finished_setup": str(build.setup)})
    path = build.folder / "setup" / "map" / "map.json"
    good = path.read_text()
    path.write_text("")
    build.go_on({"exit": 137})
    assert path.read_text() == good


# --------------------------------------------------------- the login stays secret
def test_login_reaches_only_the_environment_of_the_command(build, monkeypatch, caplog):
    monkeypatch.setenv("SOME_OTHER_TOKEN", "do-not-pass-on")
    caplog.set_level("DEBUG")
    leaks = [
        f"connect {USER}:{PASSWORD}@{ADDRESS}",
        "S3cret&amp;Nest-box",
        "S3cret%26Nest-box",
    ]
    build.plan({"exit": 1, "print": leaks, "sleep": 2.0})
    build.builder.start()
    build.wait_for_command()
    listed = process_list(build.builder._child.pid)
    assert "command.py" in listed
    build.end()
    environment = build.calls[0]["env"]
    assert environment["PTZ_PASSWORD"] == PASSWORD
    assert "SOME_OTHER_TOKEN" not in environment
    written = "".join(
        path.read_text("utf-8", "replace")
        for path in build.folder.rglob("*")
        if path.is_file()
    )
    assert "[hidden]" in written
    for text in (listed, written, caplog.text, json.dumps(build.job)):
        for secret in (PASSWORD, USER, "Nest-box", ADDRESS):
            assert secret not in text


# ------------------------------------------------------- the rest of the app
def test_nothing_else_moves_the_camera_and_no_position_is_counted(build):
    build.run(build.first, build.last())
    map_ = build.station.map
    build.station.run(3)
    build.plan({"exit": 0, "sleep": 60})
    build.builder.start()
    build.wait_for_command()
    with pytest.raises(ptz_owner.LeaseRefused):
        ptz_owner.acquire(0, ptz_owner.Owner.USER, "arrows")
    assert map_.photo_fields(0.0)["ptz_pan"] is None
    assert map_.status()["position"]["reason"] == "setup"
    with pytest.raises(BuildRefused, match="running"):
        build.builder.start()
    build.builder.halt()
    build.end()


def test_map_is_kept_when_another_camera_was_chosen_meanwhile(build):
    build.plan({**build.first, "sleep": 1.0}, build.last())
    build.builder.start()
    build.wait_for_command()
    folder = build.folder
    build.station.map._camera_provider = lambda: None
    build.builder.join(30)
    assert json.loads((folder / "job.json").read_text())["state"] == "done"
    assert not build.station.map.status()["available"]
    build.station.map._camera_provider = build.station.active_camera
    build.station.map.refresh_map()
    assert build.station.map.status()["available"]


def test_photos_wait_only_while_the_camera_turns(build):
    build.plan({"exit": 0, "sleep": 60})
    build.builder.start()
    build.wait_for_command()
    session = build.folder / "home" / "data" / "sessions" / "one"
    session.mkdir(parents=True)
    (session.parent / "LATEST").write_text(str(session))
    journal = session / "journal.jsonl"

    def note(event: str, ago: float) -> None:
        with journal.open("a") as file:
            file.write(json.dumps({"event": event, "wall": time.time() - ago}) + "\n")

    assert build.station.map.turning_camera() is False
    note("pulse_intent", 0)
    assert build.station.map.turning_camera() is True
    note("pulse_done", 0.5)
    assert build.station.map.turning_camera() is True
    note("pulse_done", 5)
    assert build.station.map.turning_camera() is False
    build.builder.halt()


def test_command_ends_with_its_parent(tmp_path):
    """The app is killed: nothing may go on turning the camera."""
    read, write = os.pipe()
    environment = {**os.environ, "IMAGE_GUIDED_PTZ_HOME": str(tmp_path)}
    code = (
        "import core.ptz_map_build_child as c, time; c._end_with_parent(); "
        "time.sleep(60)"
    )
    child = subprocess.Popen([sys.executable, "-c", code], stdin=read, env=environment)
    os.close(read)
    time.sleep(1.0)
    assert child.poll() is None
    os.close(write)
    assert child.wait(10) != 0


# ------------------------------------------- the camera never keeps turning
@pytest.mark.parametrize("code", [1, 137, -9])
def test_stop_comes_first_when_the_command_dies(build, code):
    """Before a look, and while nobody else can have the camera."""
    build.plan(build.first, {"exit": abs(code), "sleep": 1.0}, build.last())
    build.builder.start()
    build.wait_for_calls(2)
    build.events.clear()
    if code < 0:
        build.builder._child.kill()
    assert build.end()["state"] == "done"
    assert build.events[0] == "stop"
    assert "stop without the camera" not in build.events


def test_stop_is_owed_until_the_camera_confirms_it(build, monkeypatch):
    """The camera is away when the command dies: nobody gets it, even after the
    setup has ended, and the next start of the app knows about it."""
    from core import ptz_stop_keeper

    confirmed = threading.Event()
    keeper = {"lost": False}

    def stop(_camera_id: int) -> threading.Event:
        keeper["lost"] = not confirmed.is_set()
        return confirmed

    monkeypatch.setattr("core.ptz_core.stop_until_confirmed", stop)
    monkeypatch.setattr(ptz_stop_keeper, "lost", lambda _id: keeper["lost"])
    monkeypatch.setattr(ptz_owner, "HANDOVER_TIMEOUT_SEC", 0.2)
    monkeypatch.setattr(ptz_map_build, "STOP_WAIT_SECONDS", 0.1)
    monkeypatch.setattr(ptz_map_build, "CAMERA_WAIT_SECONDS", 0.5)
    build.answer["declared"]["continuous_zoom"] = False
    build.plan({"exit": 1, "sleep": 0.5})
    build.builder.start()
    build.wait_for_command()
    build.offline = True
    assert build.end()["reason"] == "camera_away"
    note = build.folder.with_name("setup_moving")
    assert note.exists()
    with pytest.raises(ptz_owner.LeaseRefused), ptz_owner.motion(0):
        pass
    with pytest.raises(BuildRefused, match="camera_away"):
        build.builder.resume()
    keeper["lost"] = False
    confirmed.set()
    end = time.monotonic() + 5
    while note.exists() and time.monotonic() < end:
        time.sleep(0.02)
    assert not note.exists()
    with ptz_owner.motion(0):
        pass


def test_start_of_the_app_stops_a_camera_left_turning(build, monkeypatch):
    """Also when the setup itself is not going on; before anything else moves it."""
    build.run(build.first, {"exit": 70})
    build.folder.with_name("setup_moving").write_text("x")
    confirmed = threading.Event()

    def stop(_camera_id: int) -> threading.Event:
        threading.Timer(0.3, confirmed.set).start()
        return confirmed

    monkeypatch.setattr("core.ptz_core.stop_until_confirmed", stop)
    assert build.builder.resume_after_restart() is False
    assert confirmed.is_set()


@pytest.mark.parametrize("answers", [True, False])
def test_late_stop_cannot_cut_the_next_move(build, monkeypatch, answers):
    """The Stop of the last move is still owed when the setup wants to go on."""
    build.run(build.first, {"exit": 70})
    note = build.folder.with_name("setup_moving")
    note.write_text("the last move")
    confirmed = threading.Event()
    monkeypatch.setattr("core.ptz_core.stop_until_confirmed", lambda _id: confirmed)
    monkeypatch.setattr(ptz_map_build, "STOP_WAIT_SECONDS", 0.05)
    monkeypatch.setattr(ptz_map_build, "CAMERA_WAIT_SECONDS", 20 if answers else 0.1)
    if answers:
        threading.Timer(0.5, confirmed.set).start()
        build.builder._expect_moves()
        assert confirmed.is_set(), "the next move may begin only after the Stop"
        assert note.read_text() != "the last move"
    else:
        with pytest.raises(ptz_map_build._Ended):
            build.builder._expect_moves()
        assert note.read_text() == "the last move", "the Stop is still owed"


# ------------------------------------------------------------ storage is full
class Follower:
    def __init__(self) -> None:
        self.paused = False
        self.reasons: list[str] = []

    def pause_for_external(self, reason: str) -> bool:
        self.paused = True
        self.reasons.append(reason)
        return True

    def resume_from_external(self) -> bool:
        self.paused = False
        return True

    def get_status(self) -> dict[str, Any]:
        return {"external_pause_reason": "setup" if self.paused else ""}


def test_following_rests_during_the_setup(build):
    build.station.follower = follower = Follower()
    build.plan({"exit": 0, "sleep": 60})
    build.builder.start()
    build.wait_for_command()
    assert follower.paused
    build.builder.halt()
    build.end()
    assert not follower.paused and len(follower.reasons) == 1


def test_storage_that_fills_up_gives_the_camera_free(build, monkeypatch):
    build.station.follower = follower = Follower()
    build.plan(build.first, {"exit": 1, "sleep": 1.0})
    build.builder.start()
    build.wait_for_calls(2)
    real, usage = ptz_map_build._write_json, ptz_map_build.shutil.disk_usage

    def full(*_: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(ptz_map_build, "_write_json", full)
    monkeypatch.setattr(
        ptz_map_build.shutil, "disk_usage", lambda p: usage(p)._replace(free=0)
    )
    job = build.end()
    assert (job["state"], job["reason"]) == ("paused", "disk_full")
    assert not follower.paused
    with ptz_owner.motion(0):  # the arrows work again
        pass
    with pytest.raises(BuildRefused, match="disk_full"):
        build.builder.resume()
    monkeypatch.setattr(ptz_map_build, "_write_json", real)
    monkeypatch.setattr(ptz_map_build.shutil, "disk_usage", usage)
    assert build.go_on(build.last())["state"] == "done"


def test_pause_and_stop_work_with_a_full_disk(build, monkeypatch):
    """The wish cannot be written down, but the camera has to obey it."""
    build.plan({"exit": 0, "sleep": 60})
    build.builder.start()
    build.wait_for_command()

    def full(*_: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(ptz_map_build, "_write_json", full)
    build.builder.halt()
    job = build.end()
    # Why it ended could not be kept either; it can go on all the same.
    assert (job["state"], job["reason"]) == ("paused", "interrupted")
    assert build.stops


def test_no_part_begins_without_space(build, monkeypatch):
    usage = ptz_map_build.shutil.disk_usage
    build.plan({**build.first, "sleep": 1.0}, build.last())
    build.builder.start()
    build.wait_for_command()
    monkeypatch.setattr(
        ptz_map_build.shutil, "disk_usage", lambda p: usage(p)._replace(free=1000)
    )
    assert build.end()["reason"] == "disk_full"
    assert len(build.calls) == 1


def test_output_is_read_even_if_it_cannot_be_kept(tmp_path):
    """A full pipe would block the command in the middle of a move."""
    code = "for _ in range(4000): print('x' * 80, flush=True)"
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    ptz_map_build._keep_output(child, tmp_path / "missing" / "setup.log", [])
    assert child.wait(10) == 0


# ------------------------------------------------------------------ the start
@pytest.mark.parametrize("direction", [1.0, -1.0])
def test_setup_begins_zoomed_out(build, direction):
    camera = build.station.camera
    build.zoom_direction = direction
    camera.start_motion(camera.clock.now(), 0.0, 0.0, 1.0, 1.0)
    camera.clock.sleep(1.0)
    camera.stop_motion(None, camera.clock.now())
    camera.clock.sleep(1.0)
    assert camera.true_pose()[2] > 1.3
    assert build.run(build.first, build.last())["state"] == "done"
    assert camera.true_pose()[2] < 1.03
    # The picture the setup goes by was taken after that.
    zoomed = len(build.events) - build.events[::-1].index("zoom")
    assert "look" in build.events[zoomed:]


@pytest.mark.parametrize("wish", ["pause", "halt"])
def test_stop_in_the_first_check_ends_the_setup(build, wish):
    sample = build.builder._frame_provider
    build.builder._frame_provider = lambda: (time.sleep(0.5), sample())[1]
    build.plan()
    build.builder.start()
    getattr(build.builder, wish)()
    job = build.end()
    assert (job["state"], job["reason"]) == ("refused", "stopped_early")
    assert build.calls == []
    with pytest.raises(BuildRefused, match="nothing"):
        build.builder.resume()
    assert build.run(build.first, build.last())["state"] == "done"


def paused(build) -> None:
    build.plan(build.first, {"exit": 0, "sleep": 60})
    build.builder.start()
    build.wait_for_calls(2)
    build.builder.halt()
    assert build.end()["state"] == "paused"


def test_an_old_page_cannot_throw_a_paused_setup_away(build):
    paused(build)
    with pytest.raises(BuildRefused, match="unfinished"):
        build.builder.start()
    lease = ptz_owner.acquire(0, ptz_owner.Owner.SETUP, "The guided camera test")
    with pytest.raises(BuildRefused, match="busy"):
        build.builder.start(start_over=True)
    lease.release()
    assert build.job["state"] == "paused"
    assert (build.folder / "setup" / "setup_state.json").is_file()
    job = build.run(build.first, build.last(), start_over=True)
    assert job["state"] == "done"


# ---------------------------------------------------------- going on, restart
def test_parts_are_counted_anew_after_a_break(build, monkeypatch):
    monkeypatch.setattr(ptz_map_build, "MAX_CHUNKS", 3)
    assert build.run(build.first, *[{"exit": 3}] * 9)["reason"] == "too_long"
    assert build.go_on({"exit": 3}, build.last())["state"] == "done"


def test_a_pause_is_not_forgotten_when_the_app_ends(build):
    build.plan(build.first, {"exit": 0, "sleep": 60, "way_back": 30})
    build.builder.start()
    build.wait_for_calls(2)
    build.builder.pause()
    time.sleep(0.3)
    build.builder.shutdown()
    stops = build.stops
    assert build.builder.resume_after_restart() is False
    assert (build.job["state"], build.job["reason"]) == ("paused", "user")
    assert len(build.calls) == 2
    assert build.stops >= stops
    assert build.go_on(build.last())["state"] == "done"


def test_old_map_comes_back_if_the_new_one_cannot_be_opened(build, monkeypatch):
    build.run(build.first, build.last())
    map_ = build.station.map
    kept = build.folder.with_name("setup") / "kept.txt"
    kept.write_text("the old one")
    old, load = map_.status()["map"]["id"], map_._load

    def damaged(*args: Any) -> Any:
        if not kept.is_file():
            raise ValueError("damaged")
        return load(*args)

    monkeypatch.setattr(map_, "_load", damaged)
    job = build.run(build.first, build.last())
    assert (job["state"], job["reason"]) == ("failed", "map_unreadable")
    assert map_.status()["map"]["id"] == old
    assert kept.is_file()


def test_measured_zoom_leaves_everything_else_as_it_is_now(build):
    """It may have waited for daylight while places were saved."""
    build.run(build.first, build.last(5))
    setup = build.folder.with_name("setup")
    build.plan({"exit": 3}, {"exit": 0, "sleep": 60})
    build.builder.start(kind="zoom")
    build.wait_for_calls(4)
    build.builder.halt()
    build.end()
    (setup / "learned").mkdir()
    # The package sets a file it cannot read aside, so this is one it can.
    learned = {"enabled": True, "next": 1, "learned": [], "waiting": []}
    learned |= {"areas": {}, "usual": {}, "history": []}
    (setup / "learned" / "learned.json").write_text(json.dumps(learned))
    zoom = {"status": "done", "summary": {"complete": True, "valid_up_to": 4.0}}
    with (build.folder / "setup" / "calibration.yaml").open("a") as file:
        file.write("# measured again\n")
    job = build.go_on({"exit": 0, "stages": stages(zoom=zoom)})
    assert job["state"] == "done"
    kept = json.loads((setup / "learned" / "learned.json").read_text())
    assert kept == learned
    assert "# measured again" in (setup / "calibration.yaml").read_text()
    assert build.builder.zoom_of_map()["up_to"] == 4.0


def test_measured_zoom_is_not_put_into_another_map(build):
    build.run(build.first, build.last(5))
    setup = build.folder.with_name("setup")
    build.plan({"exit": 3}, {"exit": 0, "sleep": 60})
    build.builder.start(kind="zoom")
    build.wait_for_calls(4)
    build.builder.halt()
    build.end()
    path = setup / "map" / "map.json"
    path.write_text(path.read_text() + " ")
    kept = [setup / name for name in ("calibration.yaml", "setup_state.json")]
    before = [path.read_bytes() for path in kept]
    job = build.go_on({"exit": 0, "stages": stages()})
    assert (job["state"], job["reason"]) == ("failed", "map_changed")
    assert [path.read_bytes() for path in kept] == before
    with pytest.raises(BuildRefused, match="nothing"):
        build.builder.resume()


def test_camera_is_found_by_its_key_after_the_list_changed(build):
    storage = build.station.storage
    storage.add_camera(ip="192.0.2.11", name="Second")
    storage.ensure_ptz_map_key(1)
    second = storage.get_camera(1)["ptz_map_key"]
    build.builder._camera_provider = lambda: next(
        c for c in map(storage.get_camera, (1, 0)) if c and c["ptz_map_key"] == second
    )
    build.plan({**build.first, "sleep": 1.0}, {"exit": 0, "sleep": 60})
    build.builder.start()
    build.wait_for_command()
    storage.delete_camera(0)
    build.wait_for_calls(2)
    holder = ptz_owner.holder(0)
    assert holder is not None and holder.owner == ptz_owner.Owner.SETUP
    ptz_owner.prepare_stop(0)  # reaches the setup under the new number
    build.builder.join(30)
    assert build.job["reason"] == "stopped"


def test_removed_camera_ends_the_setup(build, monkeypatch):
    monkeypatch.setattr(ptz_map_build, "CAMERA_LIST_SECONDS", 0.2)
    build.plan({"exit": 0, "sleep": 60})
    build.builder.start()
    build.wait_for_command()
    folder = build.folder
    build.station.storage.delete_camera(0)
    build.builder.join(20)
    assert not build.builder.running
    stored = json.loads((folder / "job.json").read_text())
    assert (stored["state"], stored["reason"]) == ("failed", "camera_removed")


# ------------------------------------------------------- the rest of the app
def test_no_other_map_is_taken_over_during_a_setup(build):
    from core.ptz_map_setup import SetupError

    build.station.offer(build.setup)
    build.plan({"exit": 0, "sleep": 60})
    build.builder.start()
    build.wait_for_command()
    with pytest.raises(SetupError, match="building"):
        build.station.map.use_setup(0, "garden")
    build.builder.halt()
    build.end()


def test_two_commands_never_drive_one_camera(tmp_path, monkeypatch):
    from core import ptz_map_build_child

    first = ptz_map_build_child._wait_for_other(str(tmp_path))
    monkeypatch.setattr(ptz_map_build_child, "WAIT_FOR_OTHER_SEC", 1)
    with pytest.raises(SystemExit, match="another setup"):
        ptz_map_build_child._wait_for_other(str(tmp_path))
    first.close()
    ptz_map_build_child._wait_for_other(str(tmp_path)).close()


@pytest.mark.parametrize("goes_on", [False, True])
def test_start_and_end_of_the_app(monkeypatch, goes_on):
    """No way to the overview while a setup goes on. At the end following stops
    before the map: the setup gives the camera free, and nobody may move it then."""
    from types import SimpleNamespace

    from detectors.detection_manager import DetectionManager

    order: list[str] = []

    def does(name: str, answer: Any = None) -> Any:
        return lambda *_, **__: (order.append(name), answer)[1]

    class Anything:
        def __getattr__(self, name: str) -> Any:
            return lambda *_, **__: None

    manager = DetectionManager.__new__(DetectionManager)
    monkeypatch.setattr(
        DetectionManager, "__getattr__", lambda *_: Anything(), raising=False
    )
    manager.stop_event = threading.Event()
    manager.ptz_map = SimpleNamespace(
        builder=SimpleNamespace(resume_after_restart=does("setup", goes_on)),
        start=does("map"),
        stop=does("map ends"),
    )
    manager.auto_ptz_controller = SimpleNamespace(
        return_to_overview=does("overview"), stop=does("following ends")
    )
    monkeypatch.setattr(manager, "_refresh_hf_registries_async", lambda: None)
    manager.start()
    assert order == (["setup", "map"] if goes_on else ["setup", "map", "overview"])
    order.clear()
    manager.stop()
    assert order == ["following ends", "map ends"]


def test_time_of_a_setup_is_not_watch_time(build, monkeypatch):
    """The camera looks everywhere during a setup; no spot was watched for that."""
    station = build.station
    station.live = False
    station.offer(build.setup)
    station.map.use_setup(0, "garden")

    def watched() -> float:
        station.map._save_open_view()
        with station.connect() as conn:
            query = "SELECT SUM(detector_seconds) FROM ptz_view_intervals"
            return float(conn.execute(query).fetchone()[0] or 0.0)

    station.run(60)
    before = watched()
    assert before > 30
    with monkeypatch.context() as during:
        during.setattr(type(build.builder), "running", True)
        station.run(600)
        assert watched() == pytest.approx(before, abs=2)
    station.run(60)
    assert 20 < watched() - before < 70, "watching goes on after the setup"
