"""Live camera map: which map is in use and where the camera looks on it.

Owns the background watcher and everything the page reads. Without a map it does
nothing but look for one every minute, so stations without one pay nothing.
"""

from __future__ import annotations

import logging
import re
import secrets
import shutil
import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2

from core import ptz_preset_brake
from core.ptz_map_alarms import FalseAlarmAreas
from core.ptz_map_build import MapBuilder
from core.ptz_map_drive import (
    PRESET_MARK,
    WIDE_ZOOM,
    DriveRefused,
    Follower,
    Grip,
    MapDriver,
)
from core.ptz_map_follow import MapFollow
from core.ptz_map_geometry import MapView, view_outline
from core.ptz_map_patrol import MIN_BRIGHTNESS, Patroller
from core.ptz_map_places import (
    CLICK_PLACE,
    MAX_NAME_LENGTH,
    PlaceNames,
    close_ups_supported,
    list_places,
)
from core.ptz_map_position import (
    DARK_MEAN,
    STALE_FRAME_SECONDS,
    FrameSample,
    Position,
    PositionTracker,
    View,
    small_grey,
)
from core.ptz_map_preset import REST_SEC, SlotMemory
from core.ptz_map_rig import (
    CameraLink,
    MapUnavailable,
    connect_camera,
    load_package,
    open_driving_controller,
    open_measuring_controller,
    scale_to_width,
)
from core.ptz_map_setup import (
    SetupError,
    copy_setup,
    copy_with_zoom,
    has_setup,
    inbox_folder,
    install_setup,
    list_inbox,
    map_id_of,
)
from core.ptz_map_waiting import (
    CURRENT_VIEW_NAME,
    WaitingChoice,
    locate_by_place,
    lost_its_colour,
)
from core.ptz_preset_brake import UNWATCHED_SEC
from utils.path_manager import PathManager

logger = logging.getLogger(__name__)

TICK_SECONDS = 1.0
MAP_CHECK_SECONDS = 60.0
INTERVAL_SAVE_SECONDS = 60.0
BEST_SPOTS = 5
# Only used if the place is put on the patrol later; the same as for a new place.
CURRENT_VIEW_STAY = 60.0
# A photo is saved seconds after it was taken; an hour later nothing is pending.
PENDING_MAX_SECONDS = 3600.0
# Usually the camera answers at once; if not, the watcher goes on.
LATE_STOP_WAIT_SEC = 0.5

# As ``use_setup`` names them; other copies are reused by whoever made them.
TAKE_OVER_COPY = re.compile(r"setup_new_[0-9a-f]{8}")

NO_POSITION: dict[str, Any] = {
    "ptz_pan": None,
    "ptz_tilt": None,
    "ptz_zoom": None,
    "ptz_position_at": None,
    "ptz_map_id": None,
    "ptz_position_state": None,
}


@dataclass(frozen=True)
class LoadedMap:
    camera_id: int
    camera_key: str
    map_id: str
    setup_dir: Path
    controller: Any  # measuring controller: it cannot move the camera
    view: MapView
    overview_path: Path
    tracker: PositionTracker
    driver: MapDriver
    patroller: Patroller
    alarms: FalseAlarmAreas
    waiting: WaitingChoice

    def waiting_place(self, places: list[dict[str, Any]] | None = None) -> str | None:
        """The chosen place, if it is still there and may be visited."""
        chosen = self.waiting.place
        if chosen is None:
            return None
        for place in self.places() if places is None else places:
            if place["id"] == chosen and not place["blocked"]:
                return chosen
        return None

    def places(self) -> list[dict[str, Any]]:
        return list_places(self.controller, self.view, self.setup_dir)

    def whereabouts(self) -> tuple[bool, str | None]:
        """Is the camera at Home, and at which place does it stand?"""
        poses = {
            place["slug"]: (
                float(place["pan"]),
                float(place["tilt"]),
                float(place["zoom"]),
            )
            for place in self.controller.list_places()
            if place["slug"] != CLICK_PLACE
        }
        try:
            home = self.controller.runner.home_view()
        except Exception:  # noqa: BLE001 - a drive will tell what is wrong
            return False, None
        return self.driver.whereabouts(poses, (*home.wide_pose, home.zoom))


def _iso(epoch: float | None) -> str | None:
    return None if epoch is None else datetime.fromtimestamp(epoch, UTC).isoformat()


class PtzMap:
    def __init__(
        self,
        *,
        frame_provider: Callable[[], FrameSample | None],
        detector_active: Callable[[], bool] = lambda: False,
        following: Callable[[], bool] = lambda: False,
        camera_provider: Callable[[], dict[str, Any] | None] | None = None,
        storage_provider: Callable[[], Any] | None = None,
        paths_provider: Callable[[], PathManager] | None = None,
        connect: Callable[[], AbstractContextManager[Any]] | None = None,
        follower: Callable[[], Follower | None] = lambda: None,
        camera_link: Callable[[int, int], CameraLink] = connect_camera,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self._frame_provider = frame_provider
        self._detector_active = detector_active
        self._following = following
        self._camera_provider = camera_provider or _default_camera
        self._storage_provider = storage_provider or _default_storage
        self._paths_provider = paths_provider or _default_paths
        self._connect = connect or _default_connect
        self._follower = follower
        self._camera_link = camera_link
        self._clock = clock
        self._wall = wall
        self._map: LoadedMap | None = None
        self._problem: str | None = None
        self._map_lock = threading.Lock()
        self._setup_lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._next_map_check = 0.0
        self._last_interval_save = 0.0
        self._open_view: View | None = None
        # The drive it belongs to (time of its marker) and whether the camera stands.
        self._late_stop: tuple[int, threading.Event] | None = None
        self.builder = MapBuilder(
            camera_provider=self._camera_provider,
            storage_provider=self._storage_provider,
            paths_provider=self._paths_provider,
            frame_provider=frame_provider,
            camera_link=camera_link,
            install=self._take_over,
            install_zoom=self._take_over_zoom,
            follower=follower,
        )
        self._map_awaited = False  # from the start until it was looked for
        self.follow = MapFollow(
            lambda: self._map,
            clock,
            setup_waits=self.builder.keeps_view,
            # The lock is held while a map is loaded or replaced.
            map_is_coming=lambda: self._map_awaited or self._map_lock.locked(),
            has_home=self._has_home,
            is_dark=self._is_dark,
            is_infrared=self._is_infrared,
        )

    # ----------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        from core.ptz_core import add_motion_listener

        if self._map is not None:
            self._map.driver.reopen()  # started again after stop()
        add_motion_listener(self.note_command)
        self._stop.clear()
        self._map_awaited = self._map is None
        self._remove_leftovers()
        self._stop_from_last_run()
        self._thread = threading.Thread(target=self._loop, name="ptz-map", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        from core.ptz_core import remove_motion_listener

        # Before the setup gives the camera free. A pass of the watcher that is under
        # way may last longer than the wait below; no drive starts from now on.
        self._stop.set()
        self._wake.set()
        self.builder.shutdown()
        remove_motion_listener(self.note_command)
        current = self._map
        if current is not None:
            current.driver.close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._save_open_view()

    def _loop(self) -> None:
        self._expire_pending(time.time())
        while not self._stop.is_set():
            try:
                self.run_once()
            except Exception:  # noqa: BLE001 - the watcher outlives any single failure
                logger.exception("Camera map update failed")
            self._wake.wait(TICK_SECONDS if self._map else MAP_CHECK_SECONDS)
            self._wake.clear()

    def run_once(self) -> None:
        """One pass of the watcher; tests call it instead of the thread."""
        self.builder.save_owed_note()
        now = self._clock()
        if self._map is None or now >= self._next_map_check:
            self._next_map_check = now + MAP_CHECK_SECONDS
            try:
                self.refresh_map()
            finally:
                self._map_awaited = False
            if self._map is not None:
                self._map.driver.prepare()
                self._sync_alarms(self._map)
        current = self._map
        if self.builder.running:
            # The setup moves the camera without telling where; what the old map
            # makes of these views is nobody's position.
            if current is not None:
                current.tracker.note_command()
            return
        if current is None:
            self.follow.tick()
            return
        if not current.driver.active:
            self._stop_after_crash(current)
        sample = self._frame_provider()
        current.tracker.tick(
            sample,
            detector_active=self._detector_active(),
            following=self._following(),
        )
        self._watch_preset_drive(current, sample)
        if now - self._last_interval_save >= INTERVAL_SAVE_SECONDS:
            self._last_interval_save = now
            self._save_open_view()
        self.follow.tick()
        current.patroller.tick()

    def _watch_preset_drive(
        self, current: LoadedMap, sample: FrameSample | None
    ) -> None:
        """A preset chosen by hand is on its way until the picture stands still."""
        if (
            sample is None
            or self._clock() - sample.received_monotonic > STALE_FRAME_SECONDS
        ):
            return
        ptz_preset_brake.note_watched(current.camera_id)
        current.tracker.when_standing(
            REST_SEC, lambda: ptz_preset_brake.over(current.camera_id, REST_SEC)
        )

    # ----------------------------------------------------------------- map
    def refresh_map(self) -> None:
        """Load, replace or drop the map after the camera or its setup changed."""
        camera = self._camera_provider()
        key = str((camera or {}).get("ptz_map_key") or "")
        setup_dir = self._paths_provider().get_ptz_map_setup_dir(key) if key else None
        with self._map_lock:
            if setup_dir is None or not has_setup(setup_dir):
                self._drop_map()
                self._problem = None
                return
            map_id = map_id_of(setup_dir)
            current = self._map
            if (
                current is not None
                and current.map_id == map_id
                and current.camera_key == key
                and current.camera_id == camera["id"]
            ):
                return
            self._drop_map()
            try:
                self._map = self._load(int(camera["id"]), key, map_id, setup_dir)
                self._problem = None
            except MapUnavailable as exc:
                self._report_problem("package_missing", exc)
            except Exception as exc:  # noqa: BLE001 - a damaged map leaves WMB running
                self._report_problem("map_unreadable", exc)

    def _report_problem(self, code: str, exc: Exception) -> None:
        if self._problem != code:
            logger.warning("Camera map not available: %s", code, exc_info=exc)
        self._problem = code

    def _load(
        self, camera_id: int, key: str, map_id: str, setup_dir: Path
    ) -> LoadedMap:
        api = load_package(self._paths_provider().get_ptz_map_work_dir())
        controller, measure = open_measuring_controller(api, setup_dir)
        overview_path, _, geometry = controller.overview()
        keyframe_map = controller.runner.m
        view = MapView(
            float(keyframe_map.focal_wide_px),
            int(keyframe_map.width),
            int(keyframe_map.height),
            geometry,
        )
        waiting = WaitingChoice(self._waiting_file(key), map_id)

        def waiting_place() -> str | None:
            # An unfinished setup needs the camera at its start view.
            loaded = self._map
            if waiting.place is None or loaded is None or self.builder.keeps_view():
                return None
            return loaded.waiting_place()

        def measure_here(
            frame: Any,
            near: tuple[float, float] | None = None,
            near_only: bool = False,
        ) -> dict[str, Any]:
            return self._seen_waiting(controller, view, waiting, frame) or measure(
                frame, near, near_only
            )

        tracker = PositionTracker(
            measure_here,
            clock=self._clock,
            on_view=lambda seen: self._store_view(map_id, seen),
        )

        def open_controller(grip: Grip) -> Any:
            from core.ptz_core import command_lock

            return open_driving_controller(
                api,
                setup_dir,
                grip,
                self._camera_link(camera_id, view.width),
                lambda: command_lock(camera_id),
                keyframe_map,
                camera_id,
            )

        driver = MapDriver(
            camera_id=camera_id,
            view=view,
            tracker=tracker,
            marker=self._drive_marker(key),
            open_controller=open_controller,
            follower=self._follower,
            clock=self._clock,
            on_move=self.builder.note_move,
            closing=self._stop.is_set,
            waiting_place=waiting_place,
            home_chosen=lambda: self._home_is_chosen(waiting),
            slots=SlotMemory(
                self._waiting_file(key).with_name("home_preset.json"), map_id
            ),
            is_night=lambda: self._is_dark() or self._is_infrared(),
        )
        return LoadedMap(
            camera_id=camera_id,
            camera_key=key,
            map_id=map_id,
            setup_dir=setup_dir,
            controller=controller,
            view=view,
            overview_path=Path(overview_path),
            tracker=tracker,
            driver=driver,
            waiting=waiting,
            alarms=FalseAlarmAreas(
                map_id=map_id, view=view, connect=self._connect, wall=self._wall
            ),
            patroller=Patroller(
                camera_id=camera_id,
                driver=driver,
                places=lambda: list_places(controller, view, setup_dir),
                settings_file=self._paths_provider().get_ptz_map_camera_dir(key)
                / "patrol.json",
                follower=self._follower,
                brightness=self._brightness,
                setup_needs_view=self.builder.needs_start_view,
                clock=self._clock,
                wall=self._wall,
            ),
        )

    def _waiting_file(self, key: str) -> Path:
        return self._paths_provider().get_ptz_map_camera_dir(key) / "waiting_place.json"

    def _home_is_chosen(self, waiting: WaitingChoice) -> bool:
        """A place that is gone or cannot be visited now counts as no choice."""
        if not waiting.made or self.builder.keeps_view():
            return False
        current = self._map
        if waiting.place is None or current is None:
            return waiting.place is None
        return current.waiting_place() is not None

    def _has_home(self, camera_id: int) -> bool:
        """The user chose a Home on the map: a place or the wide view."""
        current = self._map
        if current is not None:
            chosen = current.waiting.made and (
                current.waiting.place is None or current.waiting_place() is not None
            )
            return current.camera_id == camera_id and chosen
        camera = self._camera_provider() or {}
        key = str(camera.get("ptz_map_key") or "")
        if not key or int(camera["id"]) != camera_id:
            return False
        path = self._waiting_file(key)
        setup_dir = self._paths_provider().get_ptz_map_setup_dir(key)
        if not path.is_file() or not has_setup(setup_dir):
            return False
        return WaitingChoice(path, map_id_of(setup_dir)).made

    def _is_dark(self) -> bool:
        light = self._brightness()
        return light is not None and light < MIN_BRIGHTNESS

    def _is_infrared(self) -> bool:
        """The picture kept of Home has colour, and now there is none."""
        current, sample = self._map, self._frame_provider()
        if current is None or sample is None or not current.waiting.made:
            return False
        try:
            if current.waiting.place is None:
                kept = current.controller.runner.home_view().reference
            elif (place := current.waiting_place()) is not None:
                kept = current.controller.get_place(place)["reference"]
            else:
                return False
        except (KeyError, OSError, ValueError):  # deleted just now, or damaged
            return False
        saved = cv2.imread(str(Path(current.controller.data_dir) / kept))
        return saved is not None and lost_its_colour(saved, sample.frame)

    def _brightness(self) -> float | None:
        sample = self._frame_provider()
        return None if sample is None else float(small_grey(sample.frame).mean())

    def _drive_marker(self, key: str) -> Path:
        return self._paths_provider().get_ptz_map_camera_dir(key) / "driving"

    def _stop_from_last_run(self) -> None:
        """Ask for the Stop at once: whoever moves the camera next sends it first,
        and none comes later to cut that move short."""
        try:
            camera = self._camera_provider()
            key = str((camera or {}).get("ptz_map_key") or "")
            if key:
                self._request_late_stop(int(camera["id"]), self._drive_marker(key))
        except Exception:  # noqa: BLE001 - repeated once the map is loaded
            logger.exception("Camera map could not check the last drive")

    def _request_late_stop(
        self, camera_id: int, marker: Path
    ) -> threading.Event | None:
        from core.ptz_core import stop_until_confirmed

        try:
            drive = marker.stat().st_mtime_ns
            by_preset = marker.read_text("utf-8") == PRESET_MARK
        except FileNotFoundError:
            return None
        if self._late_stop is None or self._late_stop[0] != drive:
            if by_preset and 0 <= time.time() - drive / 1e9 < UNWATCHED_SEC:
                ptz_preset_brake.begun(camera_id)
            self._late_stop = drive, stop_until_confirmed(camera_id)
        return self._late_stop[1]

    def _stop_after_crash(self, current: LoadedMap) -> None:
        """A marker without a drive: the app ended while the camera was moving, or
        the camera has not confirmed the last Stop yet."""
        marker = self._drive_marker(current.camera_key)
        stands = self._request_late_stop(current.camera_id, marker)
        if stands is None:
            return
        if not stands.wait(LATE_STOP_WAIT_SEC) or current.driver.active:
            return  # repeated in the background; looked at again on the next pass
        self._late_stop = None
        marker.unlink(missing_ok=True)
        logger.warning("Camera stopped: a drive had ended without a confirmed stop")

    def _drop_map(self) -> None:
        if self._map is not None:
            self._map.driver.close()
        self._save_open_view()
        self._map = None
        self._open_view = None

    # ------------------------------------------------------------- reading
    def status(self) -> dict[str, Any]:
        current = self._map
        if current is None:
            return {"available": False, "problem": self._problem}
        position = current.tracker.position()
        if current.driver.active and not current.driver.following_bird:
            calculated = current.driver.calculated_pose()
            if calculated is not None:
                position = replace(position, pose=calculated)
        if self.builder.running:
            position = Position("unknown", "setup")
        geometry = current.view.overview
        pose = position.pose
        places = current.places()
        place = current.waiting_place(places)
        chosen = current.waiting.made and (
            current.waiting.place is None or place is not None
        )
        # First, or a drive that ends meanwhile would look like none, at no place.
        drive = current.driver.status()
        at_home, at_place = (
            (False, None) if self.builder.running else current.whereabouts()
        )
        return {
            "available": True,
            "problem": None,
            "camera_id": current.camera_id,
            "map": {
                "id": current.map_id,
                "width": int(geometry.width),
                "height": int(geometry.height),
            },
            "position": {
                "state": position.state,
                "reason": position.reason,
                "seen_at": _iso(position.seen_at),
                "pan": pose[0] if pose else None,
                "tilt": pose[1] if pose else None,
                "zoom": pose[2] if pose else None,
                "outline": view_outline(current.view, pose) if pose else None,
            },
            "at_home": at_home,
            "at_place": at_place,
            "drive": drive,
            # A bird may take the camera at any moment: the page has to look often
            # enough to offer Stop in time.
            "follows_birds": self.follow.allowed(),
            "places": places,
            "waiting_place": place,
            "home_chosen": chosen,
            "presets_of_earlier_homes": current.driver.presets_of_earlier_homes(place)
            if chosen
            else None,
            "patrol": current.patroller.status(places),
            "close_ups": close_ups_supported(),
            "false_alarms": current.alarms.counts,
        }

    # ------------------------------------------------------------- driving
    def drive_to(self, map_id: str, x: float, y: float) -> str:
        """Start a drive to a point of the map picture (fractions); returns its id."""
        current = self._drivable()
        if current.map_id != map_id:
            raise DriveRefused("map_changed")
        if not self._is_covered(current, x, y):
            raise DriveRefused("outside")
        return current.driver.go_to(x, y)

    def zoom_to(self, map_id: str, area: tuple[float, float, float, float]) -> str:
        """Start a drive that zooms in on a rectangle drawn on the map picture."""
        current = self._drivable()
        if current.map_id != map_id:
            raise DriveRefused("map_changed")
        return current.driver.zoom_to(self._covered_area(current, area))

    def drive_home(self) -> str:
        return self._drivable().driver.go_home()

    def save_place(
        self,
        map_id: str,
        name: str,
        schedule: dict[str, Any],
        area: tuple[float, float, float, float] | None = None,
    ) -> str:
        """Keep the current view, or drive to a drawn rectangle and keep that."""
        current = self._drivable()
        if current.map_id != map_id:
            raise DriveRefused("map_changed")
        name = " ".join(name.split())
        package_name = PlaceNames.package_name(name) if name else ""
        if not name or len(name) > MAX_NAME_LENGTH:
            raise DriveRefused("bad_name")
        try:
            current.controller.get_place(package_name)
        except KeyError:
            pass
        else:
            raise DriveRefused("name_taken")
        if area is None:
            return current.driver.save_view(name, schedule)
        return current.driver.save_area(
            name, self._covered_area(current, area), schedule
        )

    def visit_place(self, place_id: str) -> str:
        current, place = self._place(place_id)
        if place["blocked"]:
            raise DriveRefused(place["blocked"])
        return current.driver.visit(place["id"], (place["x"], place["y"]))

    def update_place(self, place_id: str, schedule: dict[str, Any]) -> None:
        current, place = self._place(place_id)
        self._refuse_while_saving(current)
        current.controller.update_place(place["id"], **schedule)

    def remove_place(self, place_id: str) -> None:
        current, place = self._place(place_id)
        self._refuse_while_saving(current)
        removed = current.controller.remove_place(place["id"])
        if current.waiting.place == place["id"]:
            current.waiting.clear()
        PlaceNames(current.setup_dir).forget(removed["name"])

    def choose_waiting_place(self, map_id: str, place_id: str | None) -> None:
        """Where Home is from the next way home on; None: the wide view of the map."""
        current = self._drivable()
        if current.map_id != map_id:
            raise DriveRefused("map_changed")
        if place_id is not None:
            current, place = self._place(place_id)
            if place["blocked"]:
                raise DriveRefused(place["blocked"])
        current.waiting.choose(place_id)
        current.driver.chosen_anew()

    def wait_at_current_view(self, map_id: str) -> str:
        """Keep the current view as a place and choose it as Home."""
        current = self._drivable()
        if current.map_id != map_id:
            raise DriveRefused("map_changed")
        schedule = {"interval_min": None, "window": None, "dwell_s": CURRENT_VIEW_STAY}
        try:
            older = current.controller.get_place(CURRENT_VIEW_NAME)
        except KeyError:
            pass
        else:
            seconds = older["interval_s"]
            schedule = {
                "interval_min": None if seconds is None else seconds / 60,
                "window": older["window"],
                "dwell_s": older["dwell_s"],
            }

        place_before, made_before = current.waiting.place, current.waiting.made

        def undo() -> None:
            if current.waiting.place == place_before:
                return
            if made_before:
                current.waiting.choose(place_before)
            else:
                current.waiting.clear()

        def choose(place_id: str) -> bool:
            current.waiting.choose(place_id)
            current.driver.chosen_anew()
            return current.waiting_place() is not None

        return current.driver.save_waiting_view(
            CURRENT_VIEW_NAME, schedule, on_waiting=choose, on_undo=undo
        )

    @staticmethod
    def _seen_waiting(
        controller: Any, view: MapView, waiting: WaitingChoice, frame: Any
    ) -> dict[str, Any] | None:
        """Where the camera looks, if it is at a waiting place that is a close-up."""
        place = waiting.place
        try:
            if place is None or controller.get_place(place)["zoom"] <= WIDE_ZOOM:
                return None
            return locate_by_place(
                controller, view, place, scale_to_width(frame, view.width)
            )
        except KeyError:  # deleted
            return None
        except Exception:  # noqa: BLE001 - the map may still find the view
            logger.warning("The waiting place could not be compared", exc_info=True)
            return None

    def set_patrol(self, enabled: bool) -> None:
        self._drivable().patroller.set_enabled(enabled)

    def _place(self, place_id: str) -> tuple[LoadedMap, dict[str, Any]]:
        current = self._drivable()
        for place in current.places():
            if place["id"] == place_id:
                return current, place
        raise DriveRefused("no_place")

    @staticmethod
    def _refuse_while_saving(current: LoadedMap) -> None:
        """The package rewrites its list of places when a new one is ready."""
        drive = current.driver.status()
        if drive and drive["active"] and drive["kind"] in ("save", "spot"):
            raise DriveRefused("busy")

    def measuring_controller(self) -> tuple[Any, Path] | None:
        """The package's controller of the map in use, which cannot move the camera,
        and the folder of that map."""
        current = self._map
        return None if current is None else (current.controller, current.setup_dir)

    def stop_drive(self) -> None:
        """Same as the Stop of the arrows: ends whatever moves the camera."""
        from core.ptz_core import stop

        stop(self._drivable().camera_id)

    def _drivable(self) -> LoadedMap:
        current = self._map
        if current is None:
            raise DriveRefused("no_map")
        return current

    def _covered_area(
        self, current: LoadedMap, area: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        x0, x1 = sorted((area[0], area[2]))
        y0, y1 = sorted((area[1], area[3]))
        if not self._is_covered(current, (x0 + x1) / 2, (y0 + y1) / 2):
            raise DriveRefused("outside")
        return x0, y0, x1, y1

    @staticmethod
    def _is_covered(current: LoadedMap, x: float, y: float) -> bool:
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return False
        _, covered_by, _ = current.controller.overview()
        height, width = covered_by.shape
        column = min(int(x * width), width - 1)
        row = min(int(y * height), height - 1)
        return bool(covered_by[row, column] >= 0)

    def overview_image(self) -> Path | None:
        """The map picture, proven to lie inside this camera's setup."""
        current = self._map
        if current is None:
            return None
        paths = self._paths_provider()
        return paths.contained_path(current.overview_path, current.setup_dir)

    def note_command(self, camera_id: int, zooms_in: bool = False) -> None:
        """Called for every move WatchMyBirds sends to a camera."""
        current = self._map
        if current is not None and current.camera_id == camera_id:
            current.tracker.note_command(zooms_in=zooms_in)

    def turning_camera(self) -> bool:
        """A drive or the patrol turns the camera. Following is not meant: it
        turns because there is a bird."""
        current = self._map
        if self.builder.running:
            return self.builder.turning()
        return current is not None and current.driver.turning

    def photo_fields(self, captured_at: float) -> dict[str, Any]:
        """Position columns for a photo taken at ``captured_at`` (wall clock)."""
        current = self._map
        if current is None or self.builder.running:
            # Views during a setup are chosen by it, so they count for no place.
            return dict(NO_POSITION)
        state, position = current.tracker.position_at(captured_at)
        pan, tilt, zoom = (position.pose if position else None) or (None, None, None)
        return {
            "ptz_pan": pan,
            "ptz_tilt": tilt,
            "ptz_zoom": zoom,
            "ptz_position_at": _iso(position.seen_at) if position else None,
            "ptz_map_id": current.map_id,
            "ptz_position_state": state,
        }

    # ---------------------------------------------------------- statistics
    def bird_map(self, days: int | None, species: str | None) -> dict[str, Any] | None:
        """Birds and watch time per spot of the map in use; None without a map."""
        from core.ptz_map_stats import MIN_WATCH_HOURS, Spot, bird_map
        from utils.db.ptz_views import fetch_view_intervals

        current = self._map
        if current is None:
            return None
        since = self._since(days)
        birds = self._map_birds(current.map_id, since)
        with self._connect() as conn:
            intervals = fetch_view_intervals(conn, current.map_id, since)
        result = bird_map(
            current.view, intervals, birds, since=since, species=species or None
        )
        grid = result.grid

        def rate(spot: Spot) -> float | None:
            return spot.rate if spot.hours >= MIN_WATCH_HOURS else None

        def numbers(spot: Spot) -> dict[str, Any]:
            return {
                "visits": spot.visits,
                "minutes": len(spot.minutes),
                "hours": spot.hours,
                "rate": rate(spot),
                "species": spot.species.most_common(3),
            }

        def best(value: Callable[[Spot], float | None]) -> list[dict[str, Any]]:
            return [
                {
                    "column": b.column,
                    "row": b.row,
                    "columns": b.columns,
                    "rows": b.rows,
                    **numbers(b),
                }
                for b in result.best(value, BEST_SPOTS)
            ]

        # Beyond a full turn the picture repeats; so do the numbers there.
        shown = {
            (column, row): spot
            for column in range(grid.columns)
            for row in range(grid.rows)
            if (spot := result.spots.get(grid.original(current.view, (column, row))))
        }
        photos = {bird["filename"]: bird["ptz_position_state"] for bird in birds}
        states = list(photos.values())
        return {
            "map_id": current.map_id,
            "columns": grid.columns,
            "rows": grid.rows,
            "min_hours": MIN_WATCH_HOURS,
            "since": max(intervals[0]["started_at"], _iso(since) or "")
            if intervals
            else None,
            "spots": [
                {"column": column, "row": row, **numbers(spot)}
                for (column, row), spot in shown.items()
            ],
            "best": {"rate": best(rate), "visits": best(lambda spot: spot.visits)},
            "short_looks": result.short_looks,
            "species": result.species.most_common(),
            "photos": {
                "total": len(states),
                "estimated": states.count("estimated"),
                "without": len(states)
                - states.count("known")
                - states.count("estimated"),
            },
        }

    def birds_at(
        self,
        map_id: str,
        spot: tuple[int, int],
        days: int | None,
        species: str | None,
        size: tuple[int, int] = (1, 1),
    ) -> list[int] | None:
        """Detections photographed in one spot, newest first; None if the map is
        no longer in use."""
        from core.ptz_map_stats import birds_at

        current = self._map
        if current is None or current.map_id != map_id:
            return None
        birds = self._map_birds(map_id, self._since(days))
        if species:
            birds = [bird for bird in birds if bird["species_key"] == species]
        return birds_at(current.view, birds, spot, size)

    # ------------------------------------------------------- false alarms
    @property
    def alarms(self) -> FalseAlarmAreas | None:
        current = self._map
        return None if current is None else current.alarms

    def is_false_alarm_area(
        self, captured_at: float, box: tuple[float, float, float, float]
    ) -> bool:
        """Whether a new detection lies in an area the owner has agreed to.

        Reads memory only. Without a measured position the answer is no: a view
        that is still being located is treated like any other.
        """
        current = self._map
        if current is None or not current.alarms.any_active:
            return False
        state, position = current.tracker.position_at(captured_at)
        if state != "known" or position is None or position.pose is None:
            return False
        return current.alarms.covers(position.pose, box)

    def _sync_alarms(self, current: LoadedMap) -> None:
        try:
            current.alarms.sync()
        except Exception:  # noqa: BLE001 - the live position matters more
            logger.warning("False-alarm areas could not be updated", exc_info=True)

    def _since(self, days: int | None) -> float | None:
        return None if days is None else self._wall() - days * 86400.0

    def _map_birds(self, map_id: str, since: float | None) -> list[dict[str, Any]]:
        from utils.db.browse import begin_browse
        from utils.db.ptz_views import fetch_map_birds

        with self._connect() as conn:
            begin_browse(conn)
            return fetch_map_birds(conn, map_id, since)

    # ------------------------------------------------------------- storing
    def _store_view(self, map_id: str, view: View) -> None:
        self._open_view = None if view.ended_at is not None else view
        try:
            self._write_view(map_id, view)
        except Exception:  # noqa: BLE001 - statistics never stop the live position
            logger.warning("Camera position could not be stored", exc_info=True)

    def _save_open_view(self) -> None:
        current, view = self._map, self._open_view
        if current is not None and view is not None:
            self._store_view(current.map_id, view)

    def _write_view(self, map_id: str, view: View) -> None:
        from utils.db.ptz_views import resolve_pending_photos, save_view_interval

        position = view.position
        state = position.state if position else "unknown"
        pose = position.pose if position else None
        ended = (
            view.ended_at
            if view.ended_at is not None
            else view.started_at + (self._clock() - view.started_mono)
        )
        with self._connect() as conn:
            save_view_interval(
                conn,
                map_id=map_id,
                started=view.started_at,
                ended=ended,
                pose=pose,
                state=state,
                detector_seconds=view.detector_seconds,
                following=view.following,
            )
            # While the view lasts, a failed attempt is repeated: only a result
            # or the end of the view settles its photos.
            if state != "unknown" or view.ended_at is not None:
                resolve_pending_photos(
                    conn,
                    map_id=map_id,
                    started=view.started_at,
                    ended=ended,
                    pose=pose,
                    state=state,
                    measured_at=position.seen_at if position else None,
                )

    def _expire_pending(self, now: float) -> None:
        from utils.db.ptz_views import expire_pending_photos

        try:
            with self._connect() as conn:
                expire_pending_photos(conn, before=now - PENDING_MAX_SECONDS)
        except Exception:  # noqa: BLE001 - housekeeping only
            logger.warning("Pending photo positions not cleaned up", exc_info=True)

    # --------------------------------------------------------------- setup
    def setup_overview(self) -> dict[str, Any]:
        """For Settings: the map in use and the folders waiting in the inbox."""
        current = self._map
        camera = self._camera_provider()
        waiting = list_inbox(self._paths_provider())
        for entry in waiting:
            entry["in_use"] = bool(current and entry.get("map_id") == current.map_id)
        return {
            "camera_id": camera["id"] if camera else None,
            "camera_name": str((camera or {}).get("name") or ""),
            "in_use": None
            if current is None
            else {
                "map_id": current.map_id,
                "keyframes": len(current.controller.runner.m.keyframes),
            },
            "problem": self._problem,
            "waiting": waiting,
        }

    def use_setup(self, camera_id: int, name: str) -> None:
        """Take a folder from the inbox over, if the camera's view is on its map.

        The inbox folder is only read. The camera does not move.
        """
        if self.builder.running:
            raise SetupError("building")
        if not self._setup_lock.acquire(blocking=False):
            raise SetupError("busy")
        try:
            paths = self._paths_provider()
            source = inbox_folder(paths, name)
            key = self._storage_provider().ensure_ptz_map_key(camera_id)
            prepared = (
                paths.get_ptz_map_camera_dir(key) / f"setup_new_{secrets.token_hex(4)}"
            )
            try:
                copy_setup(source, prepared)
                self._check_view(prepared)
                self._take_over(key, prepared)
            finally:
                if prepared.is_dir():
                    shutil.rmtree(prepared, ignore_errors=True)
        finally:
            self._setup_lock.release()

    def _remove_leftovers(self) -> None:
        """Copies of a take-over during which the app died. Only in the folders of
        our cameras: in the inbox a folder of the user may have such a name."""
        if not self._setup_lock.acquire(blocking=False):
            return  # one is just being made
        try:
            for key in self._storage_provider().ptz_map_keys():
                folder = self._paths_provider().get_ptz_map_camera_dir(key)
                for copy in folder.glob("setup_new_*"):
                    if (
                        TAKE_OVER_COPY.fullmatch(copy.name)
                        and copy.is_dir()
                        and not copy.is_symlink()
                    ):
                        shutil.rmtree(copy, ignore_errors=True)
        except Exception:  # noqa: BLE001 - housekeeping only
            logger.warning("Old copies of a map not cleaned up", exc_info=True)
        finally:
            self._setup_lock.release()

    def _take_over(self, key: str, prepared: Path) -> str:
        """Use a checked setup folder from now on; returns its map id."""
        return self._replace_setup(key, lambda _current: prepared)

    def _take_over_zoom(self, key: str, map_id: str, built: Path) -> str:
        """Use the zoom measured in ``built`` with the map in use, whose places may
        have changed since that measurement began."""

        def prepare(current: Path) -> Path:
            if not has_setup(current) or map_id_of(current) != map_id:
                raise SetupError("map_changed")
            return copy_with_zoom(current, built)

        return self._replace_setup(key, prepare)

    def _replace_setup(self, key: str, prepare: Callable[[Path], Path]) -> str:
        setup_dir = self._paths_provider().get_ptz_map_setup_dir(key)
        try:
            with self._map_lock:
                self._drop_map()
                prepared = prepare(setup_dir)
                map_id = map_id_of(prepared)
                known = set(setup_dir.parent.glob("setup_replaced_*"))
                install_setup(prepared, setup_dir)
                previous = set(setup_dir.parent.glob("setup_replaced_*")) - known
        finally:
            self.refresh_map()
            self._wake.set()
        # During an hour of setup another camera may have been chosen for Live. The
        # map is then loaded when this one is chosen again.
        camera = self._camera_provider() or {}
        if self._map is None and camera.get("ptz_map_key") == key:
            problem = self._problem or "map_unreadable"
            if previous:
                with self._map_lock:
                    shutil.rmtree(setup_dir)
                    previous.pop().rename(setup_dir)
                self.refresh_map()
            raise SetupError(problem)
        return map_id

    def _check_view(self, setup_dir: Path) -> None:
        sample = self._frame_provider()
        if sample is None:
            raise SetupError("no_frame")
        if float(small_grey(sample.frame).mean()) < DARK_MEAN:
            raise SetupError("dark")
        try:
            api = load_package(self._paths_provider().get_ptz_map_work_dir())
            _, measure = open_measuring_controller(api, setup_dir)
        except MapUnavailable as exc:
            raise SetupError("package_missing") from exc
        except Exception as exc:
            raise SetupError("unreadable") from exc
        found = measure(sample.frame)
        if not found.get("success"):
            raise SetupError("view_not_found")
        if not found.get("trusted"):
            raise SetupError("zoomed_in")


def _default_camera() -> dict[str, Any] | None:
    from core.ptz_core import find_any_ptz_camera

    return find_any_ptz_camera()


def _default_storage() -> Any:
    from utils.camera_storage import get_camera_storage

    return get_camera_storage()


def _default_paths() -> PathManager:
    from utils.path_manager import get_path_manager

    return get_path_manager()


def _default_connect() -> AbstractContextManager[Any]:
    from utils.db.connection import closing_connection

    return closing_connection()
