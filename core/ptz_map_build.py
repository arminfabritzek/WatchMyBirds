"""Makes the camera map: runs the package's setup command and watches over it.

The setup turns the camera for about an hour. It runs as a child process in
chunks of a quarter of an hour, so that light, camera and wishes of the user are
looked at in between, and it goes on after an interruption where it was. All it
writes lies in ``building/``; the map in use is only replaced by a finished one.

What the job is doing is kept in ``job.json``. How far the setup is comes from the
package's own ``setup_state.json``.
"""

from __future__ import annotations

import html
import importlib.util
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import cv2
import numpy as np

from core import ptz_owner, ptz_stop_keeper
from core.ptz_map_build_check import (
    CheckFailed,
    brightness,
    check_camera,
    check_stream,
    same_view,
    zoom_change,
)
from core.ptz_map_build_child import EXIT_NO_PACKAGE
from core.ptz_map_drive import Follower
from core.ptz_map_position import DARK_MEAN, FrameSample
from core.ptz_map_rig import HOME_ENV, CameraLink
from core.ptz_map_setup import SetupError, copy_setup, has_setup, map_id_of
from utils.path_manager import PathManager

logger = logging.getLogger(__name__)

LEASE_REASON = "Creating the camera map"
# The steps of the package with the seconds they took on a real camera (median of
# three complete setups of 38, 46 and 54 minutes).
STEP_SECONDS = {
    "bringup": 65,
    "calibrate": 320,
    "range": 320,
    "map": 980,
    "home": 35,
    "zoom": 800,
    "localization": 25,
    "selfcheck": 350,
    "return_home": 35,
}
# Long enough for the longest step that cannot be divided (500 s by the package's
# own estimate) together with the way back to the start view.
CHUNK_SECONDS = 900
# A step that began in time may overrun its chunk, and it is tried twice.
CHUNK_OVERRUN_SECONDS = 2400
# Five hours. A setup that needs more does not get anywhere.
MAX_CHUNKS = 20
CAMERA_WAIT_SECONDS = 900
CAMERA_RETRY_SECONDS = 20
MAX_LOST_CAMERA = 3
MAX_MISSED_STARTS = 3
STREAM_DELAY_SECONDS = 4.0
# After a restart the stream needs a while, too.
START_WAIT_SECONDS = 300
# The way back to the start view after Pause; it took up to 60 s on a real camera.
PAUSE_SECONDS = 180
KEEP_FREE_BYTES = 500 * 1024 * 1024
# What one part and the finished copy may still write; a real setup has 35 MB.
PART_FREE_BYTES = 150 * 1024 * 1024
STOP_WAIT_SECONDS = 2.0
CAMERA_LIST_SECONDS = 5.0  # how often the list of cameras is looked at
# Zooming out before the start: bursts of 1.5 s until the picture stays the same.
# From the far end of a 25x lens that is far more than enough.
ZOOM_LOOKS = 15
ZOOM_BURST = 3
ZOOM_MOVE_MS = 500  # the longest single move the arrows may send, too
ZOOM_SETTLE_SECONDS = 1.5
ZOOM_SAME = 0.02
VIEW_WIDTH = 960
MAX_LOG_BYTES = 2 * 1024 * 1024
# The package lets a camera pass that finds itself in 90 % of its own views.
SELF_LOCATED = 0.9

# What the child needs from our environment. Everything else, including logins of
# other services, stays out of it.
CHILD_ENVIRONMENT = (
    "HOME",
    "LANG",
    "LC_ALL",
    "LD_LIBRARY_PATH",
    "PATH",
    "TMPDIR",
    "TZ",
)


class BuildRefused(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class _Ended(Exception):
    """The job stops here for now: ``state`` and ``reason`` are shown."""

    def __init__(self, state: str, reason: str, step: str = "") -> None:
        super().__init__(reason)
        self.state, self.reason, self.step = state, reason, step


NO_CAMERA = ("paused", "camera_away")


# The parts measured by such a setup are of no use any more.
START_OVER_REASONS = ("map_unreliable", "directions", "map_changed", "camera_removed")
PAUSE_REASONS = {"pause": "user", "halt": "stopped"}


class _Shutdown(Exception):
    """The app ends; the job goes on after its next start."""


@dataclass
class Job:
    camera_id: int
    kind: str = "map"  # map | zoom: only the zoom measurement again
    # checking | running | paused | failed | refused | done
    state: str = "checking"
    reason: str = ""
    step: str = ""  # the step that failed
    started_at: float = 0.0
    changed_at: float = 0.0
    active_seconds: float = 0.0
    chunks: int = 0
    reversed_axes: list[str] = field(default_factory=list)
    movements_checked: bool = False
    has_zoom: bool = True
    # The camera may not be at its start view: a step was cut off.
    stranded: bool = False
    # Somebody else moved it since, so it cannot retrace its own way.
    moved: bool = False
    # A pause or stop that was not carried out yet when the app ended.
    wish: str = ""
    # The map whose zoom is measured again.
    base_map_id: str = ""
    result: dict[str, Any] = field(default_factory=dict)


def package_installed() -> bool:
    return importlib.util.find_spec("image_guided_ptz") is not None


def setup_command(arguments: list[str]) -> list[str]:
    return [sys.executable, "-m", "core.ptz_map_build_child", *arguments]


class MapBuilder:
    """One job at a time; every public method returns at once."""

    def __init__(
        self,
        *,
        camera_provider: Callable[[], dict[str, Any] | None],
        storage_provider: Callable[[], Any],
        paths_provider: Callable[[], PathManager],
        frame_provider: Callable[[], FrameSample | None],
        camera_link: Callable[[int, int], CameraLink],
        install: Callable[[str, Path], str],
        install_zoom: Callable[[str, str, Path], str],
        follower: Callable[[], Follower | None] = lambda: None,
        command: Callable[[list[str]], list[str]] = setup_command,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self._camera_provider = camera_provider
        self._storage_provider = storage_provider
        self._paths_provider = paths_provider
        self._frame_provider = frame_provider
        self._camera_link = camera_link
        self._install = install
        self._install_zoom = install_zoom
        self._follower = follower
        self._command = command
        self._wall = wall
        self._lock = threading.RLock()
        # Counted under the lock: a reader must be able to tell a request, which may
        # change everything, from another reader.
        self._requests = 0
        self._request_running = False
        self._thread: threading.Thread | None = None
        self._child: subprocess.Popen[bytes] | None = None
        self._job: Job | None = None
        self._folder: Path | None = None
        self._wish: str | None = None  # pause | halt | shutdown
        self._wished = threading.Event()
        self._waiting = ""  # what a running job waits for
        self._since = 0.0
        self._lease: ptz_owner.Lease | None = None
        self._zooming = False
        # Jobs whose file does not say yet that the camera was moved: a full disk.
        self._owed: set[Path] = set()

    # ------------------------------------------------------------- requests
    @contextmanager
    def _request(self) -> Iterator[None]:
        """Whatever may begin, continue or give up a setup. It can take seconds."""
        with self._lock:
            self._requests += 1
            self._request_running = True
            try:
                yield
            finally:
                self._request_running = False

    def start(
        self,
        *,
        kind: str = "map",
        night_allowed: bool = False,
        start_over: bool = False,
    ) -> None:
        """Begin from the camera's current view.

        An unfinished setup is only given up with ``start_over``: the request may
        come from a page that was opened before that setup existed.
        """
        with self._request():
            self._refuse_if_active()
            camera_id, folder = self._camera_folder()
            if kind == "zoom" and not self._can_measure_zoom(folder):
                raise BuildRefused("no_map")
            self._find_job()
            if (
                self._job is not None
                and self._job.state in ("paused", "failed")
                and not start_over
            ):
                raise BuildRefused("unfinished")
            job = Job(camera_id, kind=kind, started_at=self._wall())
            if kind == "zoom":
                job.base_map_id = map_id_of(folder.with_name("setup"))
            self._begin(job, folder, lambda: self._prepare(night_allowed), fresh=True)

    def resume(self) -> None:
        """Go on with the step that was interrupted or that failed."""
        with self._request():
            self._refuse_if_active()
            job = self._loaded(("paused", "failed"))
            if job.reason in ("map_unreliable", "map_changed"):
                raise BuildRefused("nothing")
            if job.reason == "selfcheck":
                self._repeat_selfcheck()
            job.chunks = 0
            self._begin(job, self._need_folder(), self._return_to_start)

    def use_current_view(self) -> None:
        """The view at the start cannot be the home view; take this one."""
        with self._request():
            self._refuse_if_active()
            job = self._loaded(("failed",))
            if job.reason != "home_unusable":
                raise BuildRefused("nothing")
            job.stranded = job.moved = False
            self._begin(job, self._need_folder(), self._set_home)

    def pause(self) -> None:
        """Bring the camera back to its start view, then give it free."""
        self._wish_for("pause")

    def halt(self) -> None:
        """Stop the camera where it is."""
        self._wish_for("halt")

    def discard(self) -> None:
        with self._request():
            self._refuse_if_active(package=False)
            folder = self._find_job()
            self._job = None
            if folder is not None:
                self._clear(folder)

    def resume_after_restart(self) -> bool:
        """Go on with a job the last run of the app left behind.

        Called before anything else may move the camera; True if there is one.
        """
        with self._request():
            try:
                self._stop_from_last_run()
            except Exception:  # noqa: BLE001 - the app must start in any case
                logger.exception("Camera map: the last moves could not be checked")
            try:
                self._find_job(as_stored=True)
                self._watch_moves()
                job = self._job
                if job is None or job.state not in ("checking", "running"):
                    return False
                if job.state == "checking":
                    # Nothing was done yet, and the view may have changed since.
                    self._save(state="refused", reason="restarted")
                    return False
                job.stranded = True
                if job.wish:
                    self._save(state="paused", reason=PAUSE_REASONS[job.wish], wish="")
                    return False
                self._begin(job, self._need_folder(), self._after_restart)
                return self.running
            except Exception:  # noqa: BLE001 - the app must start in any case
                logger.exception("Camera map: the unfinished setup cannot go on")
                return False

    def join(self, timeout: float | None = None) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def shutdown(self) -> None:
        with self._lock:
            self.save_owed_note()
            self._forget_moves()
            if not self.running:
                return
            self._wish = "shutdown"
            self._wished.set()
        self.join(timeout=6.0)

    # -------------------------------------------------------------- reading
    @property
    def running(self) -> bool:
        """The setup has the camera."""
        return self._thread is not None and self._thread.is_alive()

    def turning(self) -> bool:
        """The camera turns, or the last pictures still show it.

        Read from the package's journal, which notes every move before it is sent.
        """
        if not self.running or self._folder is None:
            return False
        if self._zooming:
            return True
        sessions = self._folder / "home" / "data" / "sessions"
        try:
            session = Path((sessions / "LATEST").read_text("utf-8").strip())
            with (session / "journal.jsonl").open("rb") as journal:
                journal.seek(0, os.SEEK_END)
                journal.seek(max(0, journal.tell() - 20_000))
                lines = journal.read().splitlines()
        except OSError:
            return False  # no move was sent yet
        for line in reversed(lines):
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if entry.get("event") == "pulse_intent":
                return True
            if entry.get("event") in ("pulse_done", "pulse_failed"):
                # A stop needs up to 2.5 s until the detector sees a still picture.
                return self._wall() - float(entry["wall"]) < 2.5
        return False

    def status(self) -> dict[str, Any]:
        camera = self._camera_provider()
        with self._current_job() as (job, folder):
            result: dict[str, Any] = {
                "available": package_installed(),
                "camera_id": camera["id"] if camera else None,
                "camera_name": str((camera or {}).get("name") or ""),
                "active": self.running,
                "job": None,
            }
            if job is None or folder is None:
                return result
            state = "running" if job.state == "checking" else job.state
            wish, waiting = self._wish, self._waiting
            if self.running and wish:
                state = {"pause": "pausing"}.get(wish, "stopping")
            active = job.active_seconds
            if self.running:
                active += time.monotonic() - self._since
        steps, left = _progress(_read_json(folder / "setup" / "setup_state.json"))
        if job.kind == "zoom":
            steps = [entry for entry in steps if entry["step"] == "zoom"]
            left = steps[0]["left"]
        total = sum(STEP_SECONDS[entry["step"]] for entry in steps)
        result["job"] = {
            "kind": job.kind,
            "state": state,
            "checking": job.state == "checking",
            "reason": job.reason,
            "step": job.step,
            "waiting": waiting,
            "steps": steps,
            "percent": round(100 * (1 - left / total)) if job.state != "done" else 100,
            "seconds_left": round(left),
            "active_seconds": round(active),
            "changed_at": job.changed_at,
            "has_zoom": job.has_zoom,
            # From then on the camera finds the way back to its start view itself.
            "finds_back": _finds_back(folder),
            "result": dict(job.result),
        }
        return result

    def zoom_of_map(self) -> dict[str, Any] | None:
        """How well the zoom of the map in use is measured, if its setup says so."""
        camera = self._camera_provider()
        key = str((camera or {}).get("ptz_map_key") or "")
        if not key:
            return None
        folder = self._paths_provider().get_ptz_map_build_dir(key)
        if not self._can_measure_zoom(folder):
            return None
        state = _read_json(folder.with_name("setup") / "setup_state.json") or {}
        stages = state.get("stages") or {}
        zoom = (stages.get("zoom") or {}).get("summary") or {}
        if "complete" not in zoom:
            return None
        checked = (stages.get("bringup") or {}).get("summary") or {}
        return {
            "complete": bool(zoom["complete"]),
            "up_to": float(zoom.get("valid_up_to") or 1.0),
            "has_zoom": bool((checked.get("zoom") or {}).get("moves", True)),
        }

    def start_picture(self) -> Path | None:
        """The view the camera has to have for the setup to go on."""
        with self._lock:
            folder = self._folder
        if folder is None:
            return None
        picture = self._reference(folder)
        return picture if picture.is_file() else None

    # ------------------------------------------------------------- the job
    def _refuse_if_active(self, *, package: bool = True) -> None:
        if self.running:
            raise BuildRefused("running")
        if package and not package_installed():
            raise BuildRefused("package_missing")

    def _camera_folder(self) -> tuple[int, Path]:
        camera = self._camera_provider()
        if camera is None:
            raise BuildRefused("no_camera")
        key = self._storage_provider().ensure_ptz_map_key(camera["id"])
        return int(camera["id"]), self._paths_provider().get_ptz_map_build_dir(key)

    def _find_job(self, *, as_stored: bool = False) -> Path | None:
        """Load the job of the current camera, if there is one."""
        job, folder = self._stored_job(as_stored=as_stored)
        self._job, self._folder = job, folder if job is not None else None
        return folder

    @contextmanager
    def _current_job(self) -> Iterator[tuple[Job | None, Path | None]]:
        """For readers, with the lock held: the running job, or the one that is
        stored for the camera in use now. The files are read before the lock is
        taken, for on a slow disk that takes a while."""
        while True:
            request = self._requests
            stored = None if self.running else self._stored_job()
            with self._lock:
                if not self.running:
                    if stored is None or request != self._requests:
                        continue  # it ended, or a request changed the files
                    job, folder = stored
                    self._job, self._folder = job, folder if job is not None else None
                yield self._job, self._folder
                return

    def _stored_job(self, *, as_stored: bool = False) -> tuple[Job | None, Path | None]:
        """What the files say, and the folder even if it holds no job. Changes
        nothing, so it needs no lock.

        A job that says "running" while nothing runs lost its last note, on a full
        disk for example, or belongs to a camera that was not in use at the start
        of the app. It is shown as paused, so that it can go on.
        """
        camera = self._camera_provider()
        key = str((camera or {}).get("ptz_map_key") or "")
        if not camera or not key:
            return None, None
        folder = self._paths_provider().get_ptz_map_build_dir(key)
        data = _read_json(folder / "job.json")
        if not data:
            return None, folder if folder.is_dir() else None
        known = {name: data[name] for name in Job.__dataclass_fields__ if name in data}
        # The number of a camera changes when another one is deleted.
        job = Job(**{**known, "camera_id": int(camera["id"])})
        job.moved = job.moved or folder in self._owed
        if not as_stored and job.state in ("checking", "running"):
            if job.state == "checking":
                job.state, job.reason = "refused", "restarted"
            else:
                try:
                    full = shutil.disk_usage(folder).free < PART_FREE_BYTES
                except FileNotFoundError:  # a request is just throwing it away
                    full = False
                job.state = "paused"
                job.reason = "disk_full" if full else "interrupted"
                job.stranded = True
        return job, folder

    def _loaded(self, states: tuple[str, ...]) -> Job:
        self._find_job()
        if self._job is None or self._job.state not in states:
            raise BuildRefused("nothing")
        return self._job

    def _need_folder(self) -> Path:
        assert self._folder is not None
        return self._folder

    def _need_job(self) -> Job:
        assert self._job is not None
        return self._job

    @staticmethod
    def _can_measure_zoom(build_folder: Path) -> bool:
        setup = build_folder.with_name("setup")
        return has_setup(setup) and (setup / "setup_state.json").is_file()

    @staticmethod
    def _clear(folder: Path) -> None:
        if folder.name == "building" and folder.is_dir():
            shutil.rmtree(folder)

    def _save(self, **changes: Any) -> None:
        with self._lock:
            job, folder = self._need_job(), self._need_folder()
            for name, value in changes.items():
                setattr(job, name, value)
            job.changed_at = self._wall()
            _write_json(folder / "job.json", asdict(job))
            self._owed.discard(folder)

    def _note(self, **changes: Any) -> None:
        """Like ``_save``, where nothing may depend on it any more."""
        try:
            self._save(**changes)
        except OSError as exc:
            logger.error("Camera map: job.json not written (%s)", type(exc).__name__)

    def _begin(
        self,
        job: Job,
        folder: Path,
        opening: Callable[[], None],
        *,
        fresh: bool = False,
    ) -> None:
        try:
            lease = ptz_owner.acquire(
                job.camera_id,
                ptz_owner.Owner.SETUP,
                LEASE_REASON,
                on_stop=self._halt_if_running,
            )
        except ptz_owner.LeaseRefused as exc:
            away = ptz_stop_keeper.lost(job.camera_id)
            raise BuildRefused("camera_away" if away else "busy") from exc
        self._lease = lease
        self._forget_moves()
        self._job, self._folder = job, folder
        self._wish = None
        self._wished.clear()
        self._waiting = ""
        self._since = time.monotonic()
        job.reason = job.step = job.wish = ""
        if job.state != "checking":
            job.state = "running"
        try:
            if fresh:
                self._clear(folder)
            folder.mkdir(parents=True, exist_ok=True)
            self._save()
        except BaseException as exc:
            lease.release()
            self._watch_moves()
            if isinstance(exc, OSError):
                raise BuildRefused("disk_full") from exc
            raise
        self._thread = threading.Thread(
            target=self._work, args=(opening,), name="ptz-map-build", daemon=True
        )
        self._thread.start()

    def _work(self, opening: Callable[[], None]) -> None:
        follower: Follower | None = None
        paused_here = False
        try:
            follower = self._follower()
            paused_here = self._pause_following(follower)
            opening()
            self._carry_out()
        except _Shutdown:
            logger.info("Camera map: setup goes on after the restart")
            active = self._need_job().active_seconds + self._active_now()
            self._note(active_seconds=active)
        except _Ended as end:
            self._end(end.state, end.reason, end.step)
        except Exception as exc:
            logger.exception("Camera map: setup ended")
            if isinstance(exc, OSError) and self._disk_is_full():
                self._end("paused", "disk_full")
            else:
                self._end("failed", "internal")
        finally:
            # Whatever went wrong above: the camera and following must be free again.
            try:
                if follower is not None and paused_here:
                    follower.resume_from_external()
            except Exception:
                logger.exception("Camera map: following could not go on")
            finally:
                self._watch_moves()  # first: the next move may follow at once
                self._give_back()

    def _end(self, state: str, reason: str, step: str = "") -> None:
        job = self._need_job()
        if job.state == "checking" and state != "refused":
            # Nothing was measured, so there is nothing to go on with.
            stopped = reason in PAUSE_REASONS.values()
            state, reason = "refused", "stopped_early" if stopped else reason
        logger.info("Camera map: setup %s (%s)", state, reason)
        active = job.active_seconds + self._active_now()
        self._note(
            state=state, reason=reason, step=step, wish="", active_seconds=active
        )

    def _give_back(self) -> None:
        lease = self._lease
        if lease is None:
            return
        camera_id = self._need_job().camera_id
        if not ptz_stop_keeper.lost(camera_id):
            lease.release()
            return
        # As after a map drive: nobody else gets a camera that may still turn.
        lease.begin_motion()
        lease.release()
        stopped = self._send_stop()

        def free() -> None:
            stopped.wait()
            # Again, because the Stop may have been confirmed before the release.
            ptz_owner.confirm_standstill(camera_id)

        threading.Thread(target=free, name="ptz-map-free", daemon=True).start()

    def _disk_is_full(self) -> bool:
        return shutil.disk_usage(self._need_folder()).free < PART_FREE_BYTES

    def _pause_following(self, follower: Follower | None) -> bool:
        if follower is None:
            return False
        for _ in range(20):
            try:
                return follower.pause_for_external(LEASE_REASON)
            except RuntimeError:  # the drive this job replaced is just ending
                self._wait(0.5)
        logger.warning("Camera map: following could not be paused")
        return False  # the lease keeps it from moving the camera

    def _active_now(self) -> float:
        return time.monotonic() - self._since

    # -------------------------------------------------- what the user wishes
    def _wish_for(self, wish: str) -> None:
        with self._lock:
            if not self.running:
                raise BuildRefused("nothing")
            # A pause can still become a stop, not the other way round.
            if self._wish in (None, "pause"):
                self._wish = wish
                self._wished.set()
                self._note(wish=wish)

    def _halt_if_running(self) -> None:
        """Somebody pressed a Stop button anywhere in the app."""
        try:
            self.halt()
        except BuildRefused:
            pass

    def _obey(self) -> None:
        if self._wish == "shutdown":
            raise _Shutdown
        if self._wish is not None:
            raise _Ended("paused", PAUSE_REASONS[self._wish])

    def _wait(self, seconds: float) -> None:
        self._wished.wait(seconds)
        self._obey()

    # ------------------------------------------------------------- openings
    def _prepare(self, night_allowed: bool) -> None:
        """Everything that can be known before the camera turns."""
        job, folder = self._need_job(), self._need_folder()
        try:
            if shutil.disk_usage(folder).free < KEEP_FREE_BYTES:
                raise CheckFailed("disk_full")
            self._need_login()
            picture = self._check(night_allowed)
        except CheckFailed as exc:
            raise _Ended("refused", exc.code) from exc
        self._obey()
        data = folder / "home" / "data"
        data.mkdir(parents=True)
        quality = [cv2.IMWRITE_JPEG_QUALITY, 95]
        if not cv2.imwrite(str(data / "start.jpg"), picture, quality):
            raise OSError("start.jpg could not be written")
        # The package compares the view with this one before it goes on. Without it
        # a map would silently be put together from two different start views.
        _write_json(data / "home.json", {"views": {"home": {"reference": "start.jpg"}}})
        self._write_rig()
        if job.kind == "zoom":
            copy_setup(folder.with_name("setup"), folder / "setup")
            job.movements_checked = True
            self._save(state="running")
            self._return_to_start()
        self._save(state="running")

    def _need_login(self) -> None:
        from core.ptz_core import connection_settings

        login = connection_settings(self._need_job().camera_id)
        if not (login["username"] and login["password"]):
            raise CheckFailed("no_login")

    def _check(self, night_allowed: bool) -> np.ndarray:
        for last_try in (False, True):
            check_stream(self._frame_provider(), night_allowed=night_allowed)
            try:
                return check_camera(
                    lambda: _ask_camera(self._need_job().camera_id),
                    self._zoom_out,
                    self._connect,
                    self._frame_provider,
                )
            except CheckFailed as exc:
                if last_try or exc.code != "other_view":
                    raise
            # The stream is behind; it may still show the move before the start.
            self._wait(STREAM_DELAY_SECONDS)
        raise AssertionError("unreachable")

    def _after_restart(self) -> None:
        self._waiting = "camera"
        end = time.monotonic() + START_WAIT_SECONDS
        while self._look() is None:
            if time.monotonic() > end:
                raise _Ended(*NO_CAMERA)
            self._wait(CAMERA_RETRY_SECONDS / 4)
        self._waiting = ""
        self._return_to_start()

    def _set_home(self) -> None:
        folder = self._need_folder()
        self._zoom_out()
        code = self._run_child(["set-home", "--data-dir", str(folder / "setup")], 600)
        if code != 0:
            raise _Ended("failed", "home_unusable")

    def _return_to_start(self) -> None:
        """Bring the camera to where the setup has to go on."""
        job, folder = self._need_job(), self._need_folder()
        picture = self._look()
        if picture is None:
            picture = self._wait_for_camera()
        self._need_light(picture)
        reference = self._reference(folder)
        if same_view(reference, picture):
            self._save(stranded=False, moved=False)
            return
        setup = folder / "setup"
        if _finds_back(folder):
            # With a map it finds home from anywhere.
            self._run_child(["places", "--data-dir", str(setup), "home"], 600)
        elif job.stranded and not job.moved:
            if (setup / "calibration.yaml").is_file():
                shutil.copy2(setup / "calibration.yaml", folder / "home" / "data")
            self._run_child(["return-home"], 600)
        else:
            # The user aimed it; the start view is always the widest one.
            self._zoom_out()
        picture = self._look()
        if picture is None or not same_view(reference, picture):
            raise _Ended("paused", "view_changed")
        self._save(stranded=False, moved=False)

    @staticmethod
    def _reference(folder: Path) -> Path:
        home = folder / "setup" / "views" / "home.jpg"
        return home if home.is_file() else folder / "home" / "data" / "start.jpg"

    # -------------------------------------------------------------- running
    def _carry_out(self) -> None:
        job, folder = self._need_job(), self._need_folder()
        lost = missed = 0
        while True:
            self._obey()
            self._follow_camera()
            if self._disk_is_full():
                raise _Ended("paused", "disk_full")
            if self._shown_on_live():
                sample = self._frame_provider()
                if sample is not None:
                    self._need_light(sample.frame)
            if job.chunks >= MAX_CHUNKS:
                raise _Ended("failed", "too_long")
            arguments = ["setup", "--data-dir", str(folder / "setup")]
            # The first step alone, to look at its result before the long ones.
            seconds = CHUNK_SECONDS if job.movements_checked else 1
            arguments += ["--max-seconds", str(seconds)]
            if job.kind == "zoom" and not job.result.get("asked"):
                arguments.append("--redo-zoom")
                job.result["asked"] = True
            self._keep_good_map()
            self._save(stranded=True, chunks=job.chunks + 1)
            code = self._run_child(arguments, seconds + CHUNK_OVERRUN_SECONDS)
            logger.info("Camera map: part %s ended with code %s", job.chunks, code)
            if code in (0, 5):
                self._finish(complete=code == 0)
                return
            if code == 3:
                lost = 0
                self._save(stranded=False)
                self._check_movements()
            elif code == 4:
                # The way back after the last part ended a little beside it.
                missed += 1
                if missed > MAX_MISSED_STARTS:
                    raise _Ended("paused", "view_changed")
                self._return_to_start()
            elif code == 2:
                raise _Ended("failed", self._weak_spot(), "selfcheck")
            elif code == EXIT_NO_PACKAGE:
                raise _Ended("failed", "package_missing")
            else:
                # Returns if the camera was away, or no step is to blame: a camera
                # that is busy for a moment ends the command while it connects.
                away = self._explain_failure()
                lost += 1
                if lost > MAX_LOST_CAMERA:
                    raise _Ended(*NO_CAMERA if away else ("failed", "interrupted"))
                self._wait(CAMERA_RETRY_SECONDS)
                self._return_to_start()

    def _check_movements(self) -> None:
        """After the first step: does the camera turn the way it is told?"""
        job, folder = self._need_job(), self._need_folder()
        if job.movements_checked:
            return
        found = self._movements()
        reversed_axes = [
            axis
            for axis in ("pan", "tilt", "zoom")
            if found.get(axis, {}).get("moves") and not found[axis].get("sign_ok")
        ]
        if not reversed_axes:
            zoom = found.get("zoom", {}).get("moves", True)
            self._save(movements_checked=True, has_zoom=zoom)
            return
        if job.reversed_axes:
            raise _Ended("failed", "directions")
        # Mounted upside down, usually. Told so, the package can work with it.
        logger.info("Camera map: reversed axes %s", ", ".join(reversed_axes))
        self._save(reversed_axes=reversed_axes)
        self._write_rig()
        shutil.rmtree(folder / "setup")

    def _movements(self) -> dict[str, Any]:
        report = self._need_folder() / "setup" / "stage_reports" / "bringup"
        return (_read_json(report / "bringup.json") or {}).get("summary") or {}

    def _weak_spot(self) -> str:
        """The setup ran to its end but did not pass its own test."""
        stages = _stages(self._need_folder())
        located = (stages.get("localization", {}).get("summary") or {}).get(
            "global_success_rate"
        )
        # Asking again gives the same answer here, but not for the test drives.
        return "map_unreliable" if (located or 0) < SELF_LOCATED else "selfcheck"

    def _repeat_selfcheck(self) -> None:
        """All steps are done, so the package would only repeat its verdict."""
        path = self._need_folder() / "setup" / "setup_state.json"
        state = _read_json(path) or {}
        for step in ("selfcheck", "return_home"):
            state.get("stages", {}).get(step, {})["status"] = "pending"
        _write_json(path, state)

    def _explain_failure(self) -> bool:
        """Ends the job if a step failed. True: the camera was away."""
        folder = self._need_folder()
        step = next(
            (s for s, d in _stages(folder).items() if d.get("status") == "failed"), ""
        )
        if self._disk_is_full():
            raise _Ended("paused", "disk_full")
        picture = self._look()
        if picture is None:
            self._wait_for_camera()
            return True
        self._need_light(picture)
        chosen = _read_json(
            folder / "home" / "reports" / "setup" / "setup" / "home_selection.json"
        )
        if step == "home" and chosen and not chosen.get("usable", True):
            raise _Ended("failed", "home_unusable", step)
        if step == "bringup":
            found = self._movements()
            still = [a for a in ("pan", "tilt") if found and not found[a]["moves"]]
            if still:
                raise _Ended("failed", "cannot_" + "_".join(still), step)
        if step:
            raise _Ended("failed", "step", step)
        return False

    def _need_light(self, picture: np.ndarray) -> None:
        if brightness(picture) < DARK_MEAN:
            raise _Ended("paused", "dark")

    def _wait_for_camera(self) -> np.ndarray:
        """A camera behind Wi-Fi is often back after a minute."""
        self._waiting = "camera"
        try:
            end = time.monotonic() + CAMERA_WAIT_SECONDS
            while time.monotonic() < end:
                self._wait(CAMERA_RETRY_SECONDS)
                picture = self._look()
                if picture is not None:
                    return picture
            raise _Ended(*NO_CAMERA)
        finally:
            self._waiting = ""

    def _connect(self) -> CameraLink:
        return self._camera_link(self._need_job().camera_id, 800)

    def _look(self) -> np.ndarray | None:
        try:
            link = self._connect()
            try:
                return link.frames.read().image
            finally:
                link.frames.close()
        except Exception as exc:  # noqa: BLE001 - every kind of absence counts
            logger.info("Camera map: no picture (%s)", type(exc).__name__)
            return None

    def _finish(self, *, complete: bool) -> None:
        job, folder = self._need_job(), self._need_folder()
        setup, key = folder / "setup", folder.parent.name
        zoom = _stages(folder).get("zoom", {}).get("summary") or {}
        try:
            if job.kind == "zoom":
                map_id = self._install_zoom(key, job.base_map_id, setup)
            else:
                # Drives have to use the directions the map was measured with.
                shutil.copy2(folder / "home" / "data" / "rig.json", setup / "rig.json")
                prepared = folder.with_name("setup_new_built")
                if prepared.is_dir():
                    shutil.rmtree(prepared)
                copy_setup(setup, prepared)
                map_id = self._install(key, prepared)
        except SetupError as exc:
            changed = exc.code == "map_changed"
            raise _Ended(
                "failed", "map_changed" if changed else "map_unreadable"
            ) from exc
        self._save(
            state="done",
            result={
                "map_id": map_id,
                "zoom_complete": complete,
                "zoom_up_to": zoom.get("valid_up_to"),
            },
            stranded=False,
            active_seconds=job.active_seconds + self._active_now(),
            wish="",
        )
        for part in ("setup", "home"):
            shutil.rmtree(folder / part, ignore_errors=True)

    # ------------------------------------------------------------ files
    def _write_rig(self) -> None:
        from core.ptz_core import connection_settings

        job, folder = self._need_job(), self._need_folder()
        old = {}
        if job.kind == "zoom":
            old = _read_json(folder.with_name("setup") / "rig.json") or {}
        profile = connection_settings(job.camera_id)["profile_index"]
        axes = {f"invert_{axis}": True for axis in job.reversed_axes}
        _write_json(
            folder / "home" / "data" / "rig.json",
            {**old, "ptz_profile_index": profile, **axes},
        )

    def _keep_good_map(self) -> None:
        """The package rewrites ``map.json`` in place; a power cut may empty it."""
        path = self._need_folder() / "setup" / "map" / "map.json"
        copy = path.with_name("map.json.good")
        if _read_json(path):
            shutil.copy2(path, copy)
        elif copy.is_file():
            logger.warning("Camera map: damaged map file replaced by its copy")
            shutil.copy2(copy, path)

    # ------------------------------------------------------- moves of others
    def _watch_moves(self) -> None:
        from core.ptz_core import add_motion_listener

        add_motion_listener(self.note_move)

    def _forget_moves(self) -> None:
        from core.ptz_core import remove_motion_listener

        remove_motion_listener(self.note_move)

    def note_move(self, camera_id: int, _zooms_in: bool = False) -> None:
        """Somebody else moves the camera, so an unfinished setup cannot retrace its
        own moves. Called for the arrows, presets and following by ``ptz_core`` and
        for drives on the map by their driver."""
        with self._lock:
            if self._lease is not None and not self._lease.revoked:
                return  # refused: the setup has the camera
            if self._job is None or self._job.camera_id != camera_id:
                self._find_job()  # another camera may be in use by now
            job = self._job
            if (
                job is None
                or job.camera_id != camera_id
                # "running": it could not go on, or its end could not be written.
                or job.state not in ("paused", "failed", "running")
                or job.moved
            ):
                return
            job.moved = True
            self._owed.add(self._need_folder())
            self.save_owed_note()
            if self._owed:
                logger.error("Camera map: a move is not noted yet, the disk is full")

    def save_owed_note(self) -> None:
        """Tried again until it is written: after a restart only the file counts."""
        with self._lock:
            for folder in list(self._owed):
                data = _read_json(folder / "job.json")
                if data is not None:
                    try:
                        _write_json(folder / "job.json", {**data, "moved": True})
                    except OSError:
                        continue
                self._owed.discard(folder)

    def needs_start_view(self) -> bool:
        """An unfinished setup can go on only from its start view and has no map yet
        to find it: whoever can wait should leave the camera where it is."""
        with self._current_job() as (job, folder):
            return (
                job is not None
                and folder is not None
                and job.state in ("paused", "failed")
                and job.reason not in START_OVER_REASONS
                and not _finds_back(folder)
            )

    def keeps_view(self) -> bool:
        """The setup has the camera, or an unfinished one wants it left alone: it is
        paused, or the camera still has to get back to the start view.

        Never waits, for it is asked with every picture. While a request is carried
        out, which can take seconds, the answer is yes. Who only reads does not count:
        every open Live page asks for the status again and again."""
        if self._has_or_gets_camera():
            return True
        job, folder = self._stored_job()
        if self._has_or_gets_camera():
            return True  # a request came while the files were read
        if job is None or folder is None or job.reason in START_OVER_REASONS:
            return False
        if job.state == "failed":
            return job.stranded or not _finds_back(folder)
        return job.state == "paused"

    def _has_or_gets_camera(self) -> bool:
        # In this order: a request ends after the setup it began is running.
        return self._request_running or self.running

    # ------------------------------------------------ the camera and its Stop
    def _camera_id(self) -> int | None:
        """The number of this job's camera now; it changes with the list of cameras.

        Looked for twice: the list is not readable while it is being written.
        """
        key, storage = self._need_folder().parent.name, self._storage_provider()
        for attempt in range(2):
            if attempt:
                time.sleep(0.5)
            for camera_id, camera in enumerate(_cameras(storage)):
                if camera.get("ptz_map_key") == key:
                    return camera_id
        return None

    def _follow_camera(self) -> None:
        job, camera_id = self._need_job(), self._camera_id()
        if camera_id is None:
            raise _Ended("failed", "camera_removed")
        if camera_id == job.camera_id:
            return
        logger.info("Camera map: the camera has a new number in the list")
        try:
            lease = ptz_owner.acquire(
                camera_id,
                ptz_owner.Owner.SETUP,
                LEASE_REASON,
                on_stop=self._halt_if_running,
            )
        except ptz_owner.LeaseRefused as exc:
            raise _Ended("paused", "interrupted") from exc
        previous, self._lease = self._lease, lease
        if previous is not None:
            previous.release()
        self._save(camera_id=camera_id)

    def _shown_on_live(self) -> bool:
        """The stream may show another camera by now."""
        key = str((self._camera_provider() or {}).get("ptz_map_key") or "")
        return key == self._need_folder().parent.name

    def _moving_note(self) -> Path:
        """Exists while a Stop is owed. Beside the job, which may be thrown away."""
        return self._need_folder().with_name("setup_moving")

    def _expect_moves(self) -> None:
        """From here on the camera may turn. Without the note nothing may move: the
        next start of the app would not know that it has to send a Stop."""
        self._stand_still()
        note = self._moving_note()
        with self._lock:
            note.write_text(uuid.uuid4().hex, encoding="utf-8")

    def _send_stop(self) -> threading.Event:
        """However the moves ended: repeated until the camera confirms it."""
        return self._stop_camera(self._need_job().camera_id, self._moving_note())

    def _stop_camera(self, camera_id: int, note: Path) -> threading.Event:
        from core.ptz_core import stop_until_confirmed

        text = _read_text(note)
        stopped = stop_until_confirmed(camera_id)

        def clear() -> None:
            stopped.wait()
            with self._lock:
                if _read_text(note) == text:  # not that of a later move
                    note.unlink(missing_ok=True)

        if text is not None:
            threading.Thread(target=clear, name="ptz-map-stopped", daemon=True).start()
        return stopped

    def _stand_still(self) -> None:
        """A Stop that comes late would cut the next move short."""
        lost = ptz_stop_keeper.lost(self._need_job().camera_id)
        if not lost and not self._moving_note().exists():
            return
        stopped = self._send_stop()
        if stopped.wait(STOP_WAIT_SECONDS):
            return
        self._waiting = "camera"
        try:
            end = time.monotonic() + CAMERA_WAIT_SECONDS
            while not stopped.is_set():
                if time.monotonic() > end:
                    raise _Ended(*NO_CAMERA)
                self._wait(0.5)
        finally:
            self._waiting = ""

    def _stop_from_last_run(self) -> None:
        """The app or the computer may have ended in the middle of a move."""
        paths = self._paths_provider()
        for camera_id, camera in enumerate(_cameras(self._storage_provider())):
            key = str(camera.get("ptz_map_key") or "")
            if key:
                note = paths.get_ptz_map_build_dir(key).with_name("setup_moving")
                if note.exists():
                    # Later it would cut the way to the overview view short.
                    self._stop_camera(camera_id, note).wait(STOP_WAIT_SECONDS)

    @contextmanager
    def _own_moves(self) -> Iterator[None]:
        assert self._lease is not None
        self._expect_moves()
        self._zooming = True
        try:
            with self._lease.acting():
                yield
        finally:
            self._send_stop().wait(STOP_WAIT_SECONDS)
            self._zooming = False

    def _zoom_out(self) -> None:
        """To the widest view: the map is made of wide pictures, and from a close-up
        the first test moves go far beyond the picture."""
        from core.ptz_core import continuous_move

        before = self._look()
        if before is None:
            return
        direction, turned = -1.0, False
        with self._own_moves():
            for look in range(ZOOM_LOOKS):
                # The first one is short: it may be the wrong direction.
                for _ in range(ZOOM_BURST if look else 1):
                    self._obey()
                    try:
                        continuous_move(
                            self._need_job().camera_id,
                            zoom=direction,
                            duration_ms=ZOOM_MOVE_MS,
                        )
                    except Exception as exc:  # noqa: BLE001 - not every camera zooms
                        logger.info("Camera map: no zoom (%s)", type(exc).__name__)
                        return
                self._wait(ZOOM_SETTLE_SECONDS)
                now = self._look()
                if now is None:
                    return
                change = zoom_change(before, now)
                before = now
                if change is None:
                    continue
                if abs(change - 1.0) < ZOOM_SAME:
                    if look:
                        return
                elif change > 1.0 and not turned:
                    direction, turned = 1.0, True  # this camera has it reversed

    # ------------------------------------------------------------ the child
    def _run_child(self, arguments: list[str], limit: float) -> int:
        """Run one command of the package; ends early if the user wishes so."""
        folder = self._need_folder()
        environment, secrets = self._environment()
        self._expect_moves()
        self._obey()
        child = subprocess.Popen(  # noqa: S603 - our own module, no shell
            self._command(arguments),
            cwd=folder,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self._child = child
        reader = threading.Thread(
            target=_keep_output,
            args=(child, folder / "setup.log", secrets),
            daemon=True,
        )
        reader.start()
        end = time.monotonic() + limit
        next_look = time.monotonic() + CAMERA_LIST_SECONDS
        try:
            while child.poll() is None:
                if self._wish is not None:
                    self._end_child(child)
                    self._obey()
                if time.monotonic() > end:
                    self._wish = self._wish or "halt"
                    self._end_child(child)
                    raise _Ended("failed", "too_long")
                if time.monotonic() > next_look:
                    next_look = time.monotonic() + CAMERA_LIST_SECONDS
                    self._follow_camera()
                self._wished.wait(0.2)
            # It may have ended by itself in the moment of the wish.
            self._obey()
            return child.returncode
        finally:
            if child.poll() is None:
                self._wish = self._wish or "halt"
                self._end_child(child)
            # Always, also after a good end: a child that was killed or lost the
            # connection leaves the camera turning, and nobody else knows.
            self._send_stop().wait(STOP_WAIT_SECONDS)
            if child.stdin is not None:
                child.stdin.close()
            reader.join(timeout=5.0)
            self._child = None

    def _end_child(self, child: subprocess.Popen[bytes]) -> None:
        """The first signal stops the camera and starts the way back to the start
        view, the second one stops that as well."""
        child.send_signal(signal.SIGTERM)
        end = time.monotonic() + PAUSE_SECONDS
        while self._wish == "pause" and time.monotonic() < end:
            if child.poll() is not None:
                return
            time.sleep(0.1)
        for _ in range(3):
            try:
                child.wait(timeout=0.7)
                break
            except subprocess.TimeoutExpired:
                child.send_signal(signal.SIGTERM)
        else:
            child.kill()
            child.wait()

    def _environment(self) -> tuple[dict[str, str], list[str]]:
        from camera.ptz_client import _resolve_onvif_wsdl_dir
        from core.ptz_core import connection_settings

        login = connection_settings(self._need_job().camera_id)
        package = importlib.util.find_spec("image_guided_ptz")
        if package is None or package.origin is None:
            raise _Ended("failed", "package_missing")
        ours = Path(__file__).resolve().parent.parent
        environment = {n: os.environ[n] for n in CHILD_ENVIRONMENT if n in os.environ}
        environment |= {
            "PYTHONPATH": f"{Path(package.origin).parent.parent}{os.pathsep}{ours}",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            HOME_ENV: str(self._need_folder() / "home"),
            "PTZ_HOST": login["ip"],
            "PTZ_ONVIF_PORT": str(login["port"]),
            "PTZ_USER": login["username"],
            "PTZ_PASSWORD": login["password"],
        }
        wsdl = _resolve_onvif_wsdl_dir()
        if wsdl:
            environment["ONVIF_WSDL_DIR"] = wsdl
        return environment, [login["password"], login["username"], login["ip"]]


def small_jpeg(frame: np.ndarray) -> bytes | None:
    """For the page, which loads one every second."""
    height, width = frame.shape[:2]
    if width > VIEW_WIDTH:
        size = (VIEW_WIDTH, round(height * VIEW_WIDTH / width))
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    done, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return data.tobytes() if done else None


def _ask_camera(camera_id: int) -> dict[str, Any]:
    from core.ptz_core import probe_capabilities

    return probe_capabilities(camera_id, force_refresh=True)


def _keep_output(
    child: subprocess.Popen[bytes], path: Path, secrets: list[str]
) -> None:
    """Into ``setup.log``, without the login. The package hides it as well."""
    forms = {
        form
        for secret in secrets
        if len(secret) >= 3
        for form in (secret, html.escape(secret), quote(secret, safe=""))
    }
    hidden = sorted(forms, key=len, reverse=True)
    assert child.stdout is not None
    for raw in child.stdout:  # to the end: a full pipe would block the command
        line = raw.decode("utf-8", "replace")
        for secret in hidden:
            line = line.replace(secret, "[hidden]")
        try:
            with path.open("a", encoding="utf-8") as log:
                if log.tell() < MAX_LOG_BYTES:
                    log.write(line)
        except OSError:
            continue  # the disk is full; the job itself finds that out


def _progress(state: dict[str, Any] | None) -> tuple[list[dict[str, Any]], float]:
    """The steps with their state, and the seconds that are probably left."""
    stages = (state or {}).get("stages") or {}
    steps, left = [], 0.0
    for step, usual in STEP_SECONDS.items():
        data = stages.get(step) or {}
        status = data.get("status") or "pending"
        rest = float(usual)
        if status == "done":
            rest = 0.0
        elif status != "pending":
            spent = float(data.get("seconds") or 0.0)
            if status == "running":
                spent += _seconds_since(data.get("started_utc"))
            # A step that takes longer than usual never looks finished.
            rest = max(usual * 0.1, usual - spent)
        steps.append({"step": step, "status": status, "left": rest})
        left += rest
    return steps, left


def _seconds_since(moment: Any) -> float:
    try:
        started = datetime.fromisoformat(str(moment)).timestamp()
    except ValueError:
        return 0.0
    return max(0.0, time.time() - started)


def _finds_back(folder: Path) -> bool:
    return (folder / "setup" / "views" / "home.jpg").is_file()


def _stages(folder: Path) -> dict[str, dict[str, Any]]:
    state = _read_json(folder / "setup" / "setup_state.json") or {}
    return state.get("stages") or {}


def _cameras(storage: Any) -> Iterator[dict[str, Any]]:
    camera_id = 0
    while (camera := storage.get_camera(camera_id)) is not None:
        yield camera
        camera_id += 1


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(temporary, path)
