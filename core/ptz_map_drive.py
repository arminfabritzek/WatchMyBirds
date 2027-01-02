"""Drives on the camera map: one job at a time, always behind a lease.

The package plans and checks every move. It reaches the camera only through the
leased client below, so taking the lease away stops it: the running pulse ends,
its stop is sent, and every further start is refused, also the zoom-out the
package would do after a cancel.
"""

from __future__ import annotations

import inspect
import logging
import math
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from camera.ptz_client import camera_refused
from core import ptz_owner, ptz_preset_brake, ptz_stop_keeper
from core.ptz_map_geometry import (
    MapView,
    angle_between,
    box_directions,
    drive_zoom,
    lens_zoom,
    points_in_view,
)
from core.ptz_map_places import CLICK_PLACE, PlaceNames, close_ups_supported
from core.ptz_map_position import Position, PositionTracker
from core.ptz_map_preset import WIDE_HOME, HomeTarget, PresetDrive, SlotMemory
from core.ptz_map_waiting import KeptPlace, Pose, fits_zoom, seen_from_place

if TYPE_CHECKING:
    from core.ptz_map_follow import FollowTuning, Sighting

logger = logging.getLogger(__name__)

PAUSE_REASON = "Camera map"
# The package's own rule for "this is the same direction".
ARRIVED_WITHIN_DEG = 2.0
# A click only has to show the spot. 3 degrees are 5 to 8 % of the width of common
# wide lenses (40 to 60 degrees), and being stricter costs up to a minute of small
# steps that a cheap camera cannot make any smaller.
CLICK_WITHIN_DEG = 3.0
# A pause after a pulse this long means the package is looking, not moving on.
CHECKING_AFTER_SEC = 3.0
# After a stop the picture comes to rest within 0.7 s and reaches the detector
# up to a second later.
TURNING_TAIL_SEC = 1.5
# In a minute the camera has come as close to a bird as it will: 30 to 40 s
# from the widest view to the closest one in the simulator. A slow camera still corrects
# its aim after that, so a real bird often leaves during a move.
STAYED_SEC = 60.0
# A move that begins later than this after the last box does not go towards the bird: the
# package turns within two seconds of a box, and looks for a lost one further out after three.
TOWARDS_SEC = 3.0
GIVEN_UP = "target_given_up"  # the package's event before the way home
# How long a drive waits for a lost Stop before it reports the camera as silent;
# the Stop itself is repeated for as long as it takes.
STOP_WAIT_SEC = 5.0
# The fast drive starts at the widest view; up to this zoom the view counts as wide.
WIDE_ZOOM = 1.1
# Two looks this far apart that agree this well: the camera stands still there.
START_GAP_SECONDS = 0.5
START_LOOKS = 4
START_AGREE_DEG = 0.5
# Cameras coast for up to about a second. Looks after that see a still camera, and
# two of them may differ by the noise of a poor view (0.9 to 1.8 degrees seen).
START_COASTING_LOOKS = 2
# A match this far from the expected position is not taken from a search nearby.
# A stopped drive is off by up to one pulse (about 14 degrees at 2 s) at worst.
START_NEAR_DEG = 15.0


# In the marker file while a preset may be leading: after a crash a Stop alone may not
# end that drive.
PRESET_MARK = "preset"


class DriveRefused(RuntimeError):
    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(detail or code)
        self.code = code
        self.detail = detail


def has_fast_drive(controller: Any) -> bool:
    """Package 0.2.1 has neither the fast drive nor the search near a position."""
    return hasattr(controller, "go_to_pose")


def measure_now(controller: Any, **hint: Any) -> dict[str, Any]:
    """One look with the camera at rest. ``zoom`` is that of the lens, ``drive_zoom``
    the one that chooses between the fast and the careful drive."""
    found = controller.current_pose(measure=True, **hint).get("measured") or {}
    if found.get("success") and found.get("zoom"):
        keyframes = controller.runner.m.keyframes
        found = {
            **found,
            "zoom": lens_zoom(found, keyframes),
            "drive_zoom": drive_zoom(found, keyframes),
        }
    return found


class Follower(Protocol):
    def pause_for_external(self, reason: str) -> bool: ...

    def resume_from_external(self) -> bool: ...

    def notify_manual_drive(self) -> None: ...


class Grip:
    """The job that currently uses the driving controller."""

    def __init__(
        self,
        clock: Callable[[], float],
        on_start: Callable[[bool], None] = lambda _zooms_in: None,
        interruption: Callable[[], type[BaseException]] = lambda: KeyboardInterrupt,
        on_stop: Callable[[], None] = lambda: None,
        before_first_move: Callable[[], None] = lambda: None,
    ) -> None:
        self._clock = clock
        self._before_first_move = before_first_move
        self._on_start = on_start
        self._interruption = interruption
        self._on_stop = on_stop
        self.lease: ptz_owner.Lease | None = None
        self.moves = 0
        self.last_stop = -math.inf

    def take(self, lease: ptz_owner.Lease) -> None:
        self.lease, self.moves = lease, 0

    def current(self) -> ptz_owner.Lease:
        """The job's lease; ends the job if the camera is gone."""
        if self.lease is None or self.lease.revoked:
            raise self._interruption()("the camera was taken over")
        return self.lease

    def announce(self) -> None:
        """Before a move counts as begun: whoever takes the camera away waits for
        its end, and must not hold what the listener needs meanwhile."""
        if not self.moves:
            self._before_first_move()

    def note_start(self, zooms_in: bool = False) -> None:
        self.moves += 1
        self._on_start(zooms_in)

    def phase(self) -> str:
        if not self.moves:
            return "finding"
        lease = self.lease
        if lease is not None and lease.moving:
            return "moving"
        resting = self._clock() - self.last_stop
        return "moving" if resting < CHECKING_AFTER_SEC else "checking"

    def turning(self) -> bool:
        """The camera turns for the map now, or the last frames still show it."""
        lease = self.lease
        if lease is not None and lease.moving:
            return True
        return self._clock() - self.last_stop < TURNING_TAIL_SEC

    def note_stop(self) -> None:
        self.note_rest()
        self._on_stop()

    def note_rest(self) -> None:
        self.last_stop = self._clock()


class LeasedClient:
    """The package's camera connection, usable only while the job has the camera."""

    def __init__(
        self,
        inner: Any,
        grip: Grip,
        request_lock: Callable[[], AbstractContextManager[Any]],
        zoom_inverted: bool = False,
        *,
        camera_id: int = 0,
        presets: Any | None = None,
        pause: Callable[[float], None] = time.sleep,
    ) -> None:
        self._camera_id = camera_id
        self._presets = presets
        self._pause = pause
        self._inner = inner
        self._grip = grip
        self._request_lock = request_lock
        self._zooms_in = -1.0 if zoom_inverted else 1.0

    def start_continuous(self, **velocity: Any) -> None:
        lease = self._grip.current()
        self._grip.announce()
        lease.begin_motion()
        self._grip.note_start(velocity.get("zoom", 0.0) * self._zooms_in > 0)
        with self._request_lock():
            # A Stop may have come while this request waited for its turn.
            lease.check()
            self._inner.start_continuous(**velocity)

    def stop(self, *, pan_tilt: bool = True, zoom: bool = True) -> None:
        lease = self._grip.lease
        with self._request_lock():
            if lease is not None and lease.revoked and not lease.moving:
                return  # the camera may already carry out somebody else's move
            ptz_preset_brake.stop(
                self._camera_id,
                lambda: self._inner.stop(pan_tilt=pan_tilt, zoom=zoom),
                self._pulse_zoom,
            )
        if lease is not None:
            lease.end_motion()
        self._grip.note_stop()

    def _pulse_zoom(self) -> None:
        zoom = ptz_preset_brake.PULSE_ZOOM * self._zooms_in
        self._inner.start_continuous(pan=0.0, tilt=0.0, zoom=zoom)
        self._pause(ptz_preset_brake.PULSE_MS / 1000)

    # ---------------------------------------------------------------- presets
    @property
    def has_presets(self) -> bool:
        return self._presets is not None

    def reserved_presets(self) -> list[str]:
        return [] if self._presets is None else list(self._presets.reserved())

    def preset_slots(self) -> tuple[int, list[str]]:
        """How many presets the camera says it has, and those it lists."""
        assert self._presets is not None
        with self._request_lock():
            maximum = int(self._presets.maximum())
            return maximum, list(self._presets.tokens()) if maximum else []

    def goto_preset(self, token: str, limit_sec: float) -> bool:
        """Start a drive to a preset; False if the camera refuses. The move counts as
        going on until ``preset_over`` or a Stop."""
        assert self._presets is not None
        lease = self._grip.current()
        self._grip.announce()
        lease.begin_motion()
        self._grip.note_start(True)  # it may end at any zoom
        try:
            with self._request_lock():
                lease.check()
                # Still remembered when the limit has passed and Stop is sent.
                late = limit_sec + ptz_preset_brake.UNWATCHED_SEC
                ptz_preset_brake.begun(self._camera_id, late)
                self._presets.goto(token)
        except Exception as exc:
            if camera_refused(exc) and not lease.revoked:
                self.preset_over()
                return False
            raise  # it may be on its way: whoever ends the job stops it
        return True

    def preset_over(self) -> None:
        """The picture stands still."""
        lease = self._grip.current()
        ptz_preset_brake.over(self._camera_id)
        lease.end_motion()
        self._grip.note_rest()

    def save_preset(self, name: str, token: str) -> str | None:
        """Store the current view there; None if the camera refuses."""
        assert self._presets is not None
        lease = self._grip.current()
        try:
            with self._request_lock():
                lease.check()
                return self._presets.save(name, token)
        except Exception as exc:
            if camera_refused(exc):
                return None
            raise

    def emergency_stop(self) -> bool:
        try:
            self.stop()
        except Exception:  # noqa: BLE001 - best effort by contract
            logger.warning("Camera map: emergency stop failed")
            return False
        return True


class LeasedClock:
    """Sleeps end early when the lease is revoked."""

    def __init__(self, grip: Grip, base: Any | None = None) -> None:
        self._grip = grip
        self._base = base

    def now(self) -> float:
        return time.monotonic() if self._base is None else self._base.now()

    def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            return
        lease = self._grip.lease
        if self._base is not None:
            if lease is None or not lease.revoked:
                self._base.sleep(seconds)
        elif lease is None or seconds <= 0.1:
            time.sleep(seconds)  # pauses between two attempts to stop stay real
        else:
            lease.wait(seconds)


class LeasedFrames:
    """Pictures for the package; none for a job that lost the camera."""

    def __init__(self, inner: Any, grip: Grip) -> None:
        self._inner = inner
        self._grip = grip
        self.name = inner.name

    def read(self) -> Any:
        self._grip.current()
        return self._inner.read()

    def close(self) -> None:
        self._inner.close()


@dataclass
class Drive:
    kind: str  # spot | home | return | visit | save | patrol | follow
    lease: ptz_owner.Lease
    started: float
    target: tuple[float, float] | None = None  # fractions of the map picture
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    outcome: str | None = None
    finished: float | None = None
    on_end: Callable[[str], None] | None = None
    # The last part of a way home, on to the waiting place: going | there | missed |
    # changed (there, but the user chose another one meanwhile).
    waiting: str | None = None
    rested: bool = False  # the camera had stood for a while when the job began
    # The preset's part of a way home; tried once per job.
    preset: PresetDrive | None = None
    preset_tried: bool = False
    arrived: Pose | None = None  # at Home by the preset
    arrived_place: str | None = None  # Home then; None: the wide view
    place: str | None = None  # the place it goes to, if that is what it is for
    ended_at: Pose | None = None  # as far as that is confirmed
    should_be_at: Pose | None = None  # by calculation, if it is not
    moves: int | None = None  # sent until its end


def package_tells_the_end() -> bool:
    """Does it send an event when it gives a bird up, before the way home?"""
    from image_guided_ptz import api

    return GIVEN_UP in getattr(api, "FOLLOW_EVENTS", ())


@dataclass
class Bird:
    """The bird the package follows, as far as this side knows it."""

    lost_timeout_sec: float
    target_size: float
    last_seen: float
    since: float
    directions: list[tuple[float, float]]  # where it was at first, and at last
    last_box: float = -math.inf
    turned_at: float | None = None  # last move towards it
    sent_home: bool = False  # not lost, but ended from this side
    taken: bool = False  # the package accepts boxes: it runs and has not ended
    left_at: float | None = None  # home again, and on to the waiting place
    tells: bool = False  # the package says when it gives the bird up (since 0.4.0)
    given_up: bool = False


@dataclass
class Rest:
    """Where the last way to the waiting place ended."""

    place: str
    pose: Pose
    reached: bool  # else at the home view
    moves: int | None = None  # sent until then


# Gets the controller and the position before the drive.
Action = Callable[[Any, Position], tuple[str, Pose | None]]


class MapDriver:
    """Runs drives for one loaded map in background threads, one after another."""

    def __init__(
        self,
        *,
        camera_id: int,
        view: MapView,
        tracker: PositionTracker,
        marker: Path,
        open_controller: Callable[[Grip], Any],
        follower: Callable[[], Follower | None],
        clock: Callable[[], float],
        on_move: Callable[[int], None] = lambda _camera_id: None,
        closing: Callable[[], bool] = lambda: False,
        waiting_place: Callable[[], str | None] = lambda: None,
        home_chosen: Callable[[], bool] = lambda: False,
        slots: SlotMemory | None = None,
        is_night: Callable[[], bool] = lambda: False,
    ) -> None:
        self._camera_id = camera_id
        self._home_chosen = home_chosen
        self._slots = slots
        self._is_night = is_night
        self._waiting_place = waiting_place
        self._rest: Rest | None = None
        self._on_move = on_move
        self._closing = closing
        self._view = view
        self._tracker = tracker
        self._marker = marker
        self._open_controller = open_controller
        self._follower = follower
        self._clock = clock
        self._grip = Grip(
            clock,
            self._note_start,
            self._interruption,
            lambda: ptz_stop_keeper.confirmed(camera_id),
            self._tell_first_move,
        )
        self._controller: Any | None = None
        self._open_lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._closed = False
        self._pause_lock = threading.Lock()
        self._pause_held = False
        self._known_before: dict[str, Any] | None = None
        # Where a drive ended by calculation although no picture confirmed it, and
        # the number of moves until then.
        self._unconfirmed: tuple[tuple[float, float], int] | None = None
        self._left_at: tuple[float, float] | None = None  # the same for this drive
        self._zoomed_in = False  # when this drive began
        self._drive: Drive | None = None
        self._running: Drive | None = None  # the one that has the controller
        self._thread: threading.Thread | None = None
        self._bird: Bird | None = None
        self._bird_lock = threading.Lock()

    # ------------------------------------------------------------- requests
    def go_to(self, x: float, y: float) -> str:
        geometry = self._view.overview
        px, py = x * geometry.width, y * geometry.height
        target = tuple(float(v) for v in geometry.pose(px, py))
        rect = (px - 1.5, py - 1.5, px + 1.5, py + 1.5)

        def reached(pose: Pose) -> tuple[str, Pose]:
            # Typical at the rim of the picture: the lens cannot turn that far.
            near = angle_between(pose[:2], target) <= CLICK_WITHIN_DEG
            return ("arrived" if near else "short"), pose

        def action(controller: Any, before: Position) -> tuple[str, Any]:
            start = self._start_pose(controller, before)
            if start is not None:
                result = controller.go_to_pose(
                    *target, start=start, tolerance_deg=CLICK_WITHIN_DEG
                )
                if result["pose"] is not None:
                    pose = (*map(float, result["pose"]), 1.0)
                    outcome = reached(pose)
                    if outcome[0] == "arrived" or result["beyond_stop"]:
                        return outcome
                    self._tracker.note_estimate(pose)
                elif result.get("reason") == "not located" and not self._found(
                    controller
                ):
                    # The careful drive cannot start from such a view either; it
                    # took another 74 s to say so on a NAS.
                    return "unconfirmed", None
                # The careful drive looks for an end stop after every move, so it
                # may go on where the map's own views end.
                logger.info(
                    "Camera map: careful drive, %s", result.get("reason", "map border")
                )
            report = controller.add_place_from_overview(
                CLICK_PLACE, rect, zoom=1.0, overwrite=True, interval_min=None
            )
            if not (report.get("wide_localization") or {}).get("success"):
                # It aligned on the picture there, but where that is was not
                # confirmed: the watcher measures it from the stream.
                return "arrived", None
            place = report["place"]
            return reached((float(place["pan"]), float(place["tilt"]), 1.0))

        return self._start("spot", action, target=(x, y))

    def zoom_to(self, area: tuple[float, float, float, float]) -> str:
        """Drive to a drawn rectangle and zoom in until it fits, or as far as the zoom
        was measured. The camera stays there as after a click."""
        x0, y0, x1, y1 = area
        middle = (x0 + x1) / 2, (y0 + y1) / 2
        if not close_ups_supported() or self._view.fitting_zoom(area) <= WIDE_ZOOM:
            return self.go_to(*middle)
        rect = self._overview_rect(area)

        def action(controller: Any, before: Position) -> tuple[str, Any]:
            from image_guided_ptz.stages.places import PlaceError

            self._hint(controller, before)
            try:
                report = controller.add_place_from_overview(
                    CLICK_PLACE, rect, zoom=None, overwrite=True, interval_min=None
                )
            except PlaceError as exc:
                if "not saved" not in str(exc):
                    raise
                logger.info("Camera map: no close-up, %s", exc)
                return "not_zoomed", None  # nobody asked to save anything
            if not (report.get("wide_localization") or {}).get("success"):
                return "arrived", None  # as after a click
            return "arrived", self._place_pose(controller, CLICK_PLACE)

        return self._start("spot", action, target=middle)

    def _overview_rect(
        self, area: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        geometry = self._view.overview
        x0, y0, x1, y1 = area
        return (
            x0 * geometry.width,
            y0 * geometry.height,
            x1 * geometry.width,
            y1 * geometry.height,
        )

    def go_home(self) -> str:
        return self._start("home", self._drive_to_rest)

    def _drive_home(self, controller: Any, before: Position) -> tuple[str, Any]:
        start = self._start_pose(controller, before)
        result = controller.go_home(**({"start": start} if start else {}))
        if not result.get("ok"):
            return "home_missed", None
        return "home", self._last_pose(controller)

    def _drive_to_rest(self, controller: Any, before: Position) -> tuple[str, Any]:
        """Home, and from there on to the waiting place if the user chose one."""
        waiting = self._waiting_pose(controller)
        known = before.pose if before.state == "known" else None
        home = controller.runner.home_view()
        wide = known is not None and self._same_view(
            known, (*home.wide_pose, home.zoom)
        )
        if waiting is not None and known and self._is_at(known, waiting[1]):
            assert self._running is not None
            self._running.waiting = "there"
            return "home", known
        if waiting is not None or not wide:
            arrived = self._go_by_preset(controller, known)
            if arrived is not None:
                return self._go_on_waiting(controller, "home", arrived)
            before = self._after_preset(controller, before)
            wide = wide and before.pose == known
        if waiting is not None and wide:
            self._hint(controller, before)
            return self._go_on_waiting(controller, "home", known)
        return self._go_on_waiting(controller, *self._drive_home(controller, before))

    # ---------------------------------------------------------- Home by a preset
    def _home_target(self, controller: Any) -> HomeTarget | None:
        waiting = self._waiting_pose(controller)
        if waiting is None:
            home = controller.runner.home_view()
            pose = (*map(float, home.wide_pose), float(home.zoom))
            return HomeTarget.of(WIDE_HOME, pose, Path(home.reference))
        place = controller.get_place(waiting[0])
        if place.get("focus"):
            return None  # only the package sets the lens for a place
        picture = Path(controller.data_dir) / place["reference"]
        return HomeTarget.of(waiting[0], waiting[1], picture)

    def presets_of_earlier_homes(self, place: str | None) -> list[int] | None:
        """Not None: our presets for earlier Homes leave none for this place as Home."""
        name = WIDE_HOME if place is None else place
        return None if self._slots is None else self._slots.of_earlier_homes(name)

    def _go_by_preset(self, controller: Any, start: Pose | None) -> Pose | None:
        """Home by the camera's own preset; None: by the map, as without one."""
        drive = self._running
        if drive is None or drive.preset_tried or self._slots is None:
            return None
        client = controller.rig.driver.client
        if not self._home_chosen():
            return None
        if not getattr(client, "has_presets", False):
            self._slots.offers_slots = False
            return None
        drive.preset_tried = True
        if self._is_night():
            return None  # no picture proves anything now
        moves = self._grip.moves
        try:
            home = self._home_target(controller)
            if home is None:
                return None
            place = self._waiting_place()
            drive.target = self._view.to_fraction(*home.pose[:2])
            drive.preset = PresetDrive(
                controller,
                self._view,
                self._slots,
                home,
                start,
                self._is_at,
                lambda: self._find_twice(controller),
                settled=drive.rested and self._grip.moves == 0,
            )
            self._marker.write_text(PRESET_MARK)
            arrived = drive.preset.go()
        except (ptz_owner.LeaseRevoked, KeyboardInterrupt):
            raise
        except Exception as exc:  # noqa: BLE001 - the map leads home as well
            logger.warning("Home preset failed (%s)", type(exc).__name__, exc_info=exc)
            arrived, drive.preset = None, None
            if drive.lease.moving:
                client.stop()
        finally:
            if drive.lease.revoked and drive.lease.moving:
                self._end_revoked(client)
        self._marker.write_text("")
        if arrived is None:
            drive.target = None
            if self._grip.moves > moves and self._left_its_start(drive):
                controller.runner.last_pose = None
            return None
        controller.expect_pose(*arrived)
        drive.arrived, drive.arrived_place = arrived, place
        return arrived

    @staticmethod
    def _find_twice(controller: Any) -> Pose | None:
        """Where the camera looks, by two looks at the whole map that agree. The package
        trusts no single look at a close-up."""
        poses: list[Pose] = []
        for _ in range(2):
            if poses:
                controller.rig.clock.sleep(START_GAP_SECONDS)
            seen = measure_now(controller)
            if not seen.get("success"):
                return None
            zoom = float(seen.get("zoom") or 1.0)
            poses.append((float(seen["pan"]), float(seen["tilt"]), zoom))
        close = angle_between(poses[0][:2], poses[1][:2]) <= START_AGREE_DEG
        return poses[1] if close else None

    @staticmethod
    def _left_its_start(drive: Drive) -> bool:
        """A preset may have moved the camera; without a report nobody can tell."""
        return drive.preset is None or drive.preset.moved

    @staticmethod
    def _end_revoked(client: LeasedClient) -> None:
        """Whoever took the camera waits until the preset drive is ended. A lost Stop
        is repeated at the end of the job."""
        try:
            client.stop()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Home preset: stop lost (%s)", type(exc).__name__)

    def _after_preset(self, controller: Any, before: Position) -> Position:
        """Where the way by the map starts after a preset did not end at Home."""
        drive = self._running
        if drive is None or self._grip.moves == 0 or not self._left_its_start(drive):
            return before
        self._left_at = None
        pose = None if drive.preset is None else drive.preset.pose
        if pose is None:
            return Position("unknown", "moving")
        self._hint(controller, seen := Position("known", "", pose, time.time()))
        return seen

    def _keep_preset(
        self, controller: Any, outcome: str, pose: Pose | None
    ) -> tuple[str, Pose | None]:
        """The map brought the camera Home: test and save the preset, if that is due."""
        drive = self._running
        if drive is None or drive.preset is None or pose is None:
            return outcome, pose
        if self._waiting_place() is not None and drive.waiting != "there":
            return outcome, pose
        preset, drive.preset = drive.preset, None
        client = controller.rig.driver.client
        self._marker.write_text(PRESET_MARK)
        try:
            at_home = preset.keep()
        except (ptz_owner.LeaseRevoked, KeyboardInterrupt):
            raise
        except Exception as exc:  # noqa: BLE001 - the camera is Home without it
            logger.warning("Home preset not saved (%s)", type(exc).__name__)
            at_home = not drive.lease.moving
            if not at_home:
                client.stop()
        finally:
            if drive.lease.revoked and drive.lease.moving:
                self._end_revoked(client)
        self._marker.write_text("")
        if at_home:
            return outcome, pose
        # Somebody's preset, stored where the drive began. Back once more.
        controller.runner.last_pose = None
        unknown = Position("unknown", "moving")
        _, home = self._drive_home(controller, unknown)
        if home is None:
            return "home_missed", None
        return self._on_to_place(controller, outcome, home)

    def _lead_ways_home(self, controller: Any) -> None:
        """After a bird and after a patrol the package drives home by itself. Here the
        preset gets the first try there as well."""
        runner = controller.runner
        if not callable(getattr(runner, "go_home", None)):
            logger.warning("Home preset: this package leads home another way")
            return

        def led(by_map: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
            def go(*args: Any, **options: Any) -> dict[str, Any]:
                drive = self._running
                if drive is not None and drive.kind in ("follow", "patrol"):
                    moves = self._grip.moves
                    at = args[1] if len(args) > 1 else None
                    start = None if at is None else (*map(float, at), 1.0)[:3]
                    if self._go_by_preset(controller, start) is not None:
                        return {"ok": True, "by_preset": True}
                    if self._grip.moves > moves and self._left_its_start(drive):
                        # Where it began is no start any more.
                        cancel = options.get("cancel_event")
                        return home_by_map(*args[:1], cancel_event=cancel)
                return by_map(*args, **options)

            return go

        home_by_map = runner.go_home
        runner.go_home = led(runner.go_home)
        if callable(getattr(runner, "go_home_from", None)):  # since 0.4.0
            runner.go_home_from = led(runner.go_home_from)

    def _waiting_pose(self, controller: Any) -> tuple[str, Pose] | None:
        place = self._waiting_place()
        if place is None:
            return None
        try:
            return place, self._place_pose(controller, place)
        except KeyError:  # deleted just now
            return None

    @staticmethod
    def _same_view(a: Pose, b: Pose, within_deg: float = ARRIVED_WITHIN_DEG) -> bool:
        return (
            angle_between(a[:2], b[:2]) <= within_deg
            and max(a[2], b[2]) <= min(a[2], b[2]) * WIDE_ZOOM
        )

    def _is_at(self, pose: Pose, place: Pose) -> bool:
        """An eighth of the picture off is still there: the package itself accepts up to
        a quarter. In a close-up that is a smaller angle."""
        eighth = self._view.width / 8 / (self._view.focal_wide_px * place[2])
        return self._same_view(
            pose, place, min(ARRIVED_WITHIN_DEG, math.degrees(math.atan(eighth)))
        )

    def _go_on_waiting(
        self, controller: Any, outcome: str, pose: Pose | None
    ) -> tuple[str, Pose | None]:
        """From the wide view on to Home, unless a preset led there at once."""
        drive = self._running
        if drive is not None and drive.arrived is not None:
            place = drive.arrived_place
            if self._waiting_place() != place:
                drive.waiting = "changed"
            elif place is not None:
                self._rest = Rest(place, drive.arrived, reached=True)
                drive.waiting = "there"
            return outcome, drive.arrived
        return self._keep_preset(
            controller, *self._on_to_place(controller, outcome, pose)
        )

    def _on_to_place(
        self, controller: Any, outcome: str, pose: Pose | None
    ) -> tuple[str, Pose | None]:
        """The second part of a way home, in the same job: nobody gets the camera in
        between. If the place is not reached, the camera returns to the home view, once."""
        drive = self._running
        waiting = self._waiting_pose(controller)
        if drive is None or waiting is None or pose is None:
            return outcome, pose
        place, target = waiting
        drive.lease.check()
        if self._bird is not None and drive.kind == "follow":
            self._bird.left_at = self._clock()
        drive.target = self._view.to_fraction(*target[:2])
        drive.waiting = "going"
        start: dict[str, Any] = {}
        if target[2] <= WIDE_ZOOM and pose[2] <= WIDE_ZOOM:
            if "start" in inspect.signature(controller.go_to).parameters:
                start = {"start": pose[:2]}
        try:
            result = controller.go_to(place, **start)
        except ptz_owner.LeaseRevoked:
            raise
        except Exception as exc:  # noqa: BLE001 - dark, wind, camera: home says which
            result = {"error": f"{type(exc).__name__}: {exc}"}
        # The package reports a lost lease as a failed visit.
        drive.lease.check()
        reached = None
        if not result.get("error"):
            reached = seen_from_place(self._view, target, result.get("final") or {})
        if reached is not None and fits_zoom(target, reached):
            now_chosen = self._waiting_pose(controller)
            if now_chosen is None or now_chosen[0] != place:
                drive.waiting = "changed"
                return outcome, reached
            self._rest = Rest(place, reached, reached=True)
            drive.waiting = "there"
            return outcome, reached
        logger.warning(
            "Camera map: waiting place not reached (%s)",
            result.get("error")
            or ("not in the picture" if reached is None else "the zoom does not fit"),
        )
        drive.target = None
        if not controller.go_home().get("ok"):
            return "home_missed", None
        home = self._last_pose(controller)
        if home is not None:
            self._rest = Rest(place, home, reached=False)
        drive.waiting = "missed"
        return outcome, home

    def waits(self, *, or_missed: bool = False) -> bool | None:
        """The camera rests at the waiting place, or as near as it got; None without
        one. ``or_missed``: or it is still at home after that place was not reached."""
        controller = self._controller
        place = self._waiting_place()
        if place is None:
            return None
        if self.active or (pose := self._known_pose()) is None:
            return False
        rest = self._rest
        if rest is not None and (rest.reached or or_missed):
            unmoved = rest.place == place and rest.moves == self._tracker.commands
            if unmoved and self._same_view(pose, rest.pose):
                return True
        waiting = None if controller is None else self._waiting_pose(controller)
        return waiting is not None and self._is_at(pose, waiting[1])

    def chosen_anew(self) -> None:
        """The user chose another place. A choice moves nothing: a camera that rests at
        home stays there until something moves it or the user presses Home."""
        self._rest = None
        place, pose, controller = (
            self._waiting_place(),
            self._known_pose(),
            self._controller,
        )
        if place is None or pose is None or controller is None or self.active:
            return
        home = controller.runner.home_view()
        if self._same_view(pose, (*home.wide_pose, home.zoom)):
            self._rest = Rest(place, pose, False, self._tracker.commands)

    @property
    def zoomed_in_waiting(self) -> bool:
        """At the waiting place with a view that is not the widest."""
        pose = self._known_pose() if self._waiting_place() is not None else None
        return pose is not None and pose[2] > WIDE_ZOOM

    def return_home(
        self,
        still_wanted: Callable[[], bool],
        on_end: Callable[[str, bool], None],
        *,
        by_user: bool,
    ) -> str:
        """The way home nobody pressed Home for. It gives way to a patrol, which ends
        there as well, unless the user asked for the overview."""

        def action(controller: Any, before: Position) -> tuple[str, Any]:
            if not still_wanted():
                raise ptz_owner.LeaseRevoked("the way home is not wanted any more")
            return self._drive_to_rest(controller, before)

        return self._start(
            "return",
            action,
            owner=ptz_owner.Owner.USER if by_user else ptz_owner.Owner.FOLLOW,
            reason="The way home",
            on_end=lambda outcome: on_end(outcome, self._grip.moves > 0),
            yields_to_patrol=not by_user,
        )

    def stands_at(self, pose: Pose) -> bool:
        """It was measured there, and the picture has not moved since."""
        known = self._known_pose()
        return known is not None and not self.active and self._same_view(known, pose)

    @property
    def located(self) -> bool:
        return self._known_pose() is not None

    def look_again(self) -> None:
        self._tracker.look_again()

    @property
    def being_located(self) -> bool:
        """The camera comes to rest, or its position is just being measured."""
        position = self._tracker.position()
        unsettled = ("moving", "waiting", "no_frames")
        return position.state != "known" and position.reason in unsettled

    @staticmethod
    def _found(controller: Any) -> bool:
        """One look on the whole map (up to 15 s on a NAS)."""
        return bool(measure_now(controller)["success"])

    @staticmethod
    def _hint(controller: Any, before: Position) -> None:
        """Let the package look around the last position before the whole map."""
        if before.pose is not None and has_fast_drive(controller):
            controller.expect_pose(*before.pose)

    def _visit_start(
        self, controller: Any, before: Position
    ) -> tuple[float, float] | None:
        """The same for visits, which are fast since package 0.3.0.dev4."""
        if "start" not in inspect.signature(controller.go_to).parameters:
            self._hint(controller, before)
            return None
        return self._start_pose(controller, before)

    def _start_pose(
        self, controller: Any, before: Position
    ) -> tuple[float, float] | None:
        """Where the camera stands, if the fast drive may start there."""
        if not has_fast_drive(controller):
            return None
        if self._left_at is not None and before.state != "known":
            return self._left_at  # looking again would not find it either
        near = None
        self._hint(controller, before)
        if before.pose is not None:
            pan, tilt, zoom = before.pose
            near = (pan, tilt)
            if (before.drive_zoom or zoom) > WIDE_ZOOM:
                return None  # the careful drive zooms out first
            if before.state == "known":
                return near
        previous, searched_all = None, False
        for look in range(START_LOOKS):
            seen = self._look_near(controller, near)
            if seen is None:
                # It takes up to 15 s on a NAS: once per drive, and never for a
                # close-up, which seldom matches a map made of wide views.
                if searched_all or self._zoomed_in:
                    return None
                searched_all = True
                seen = measure_now(controller)
                if not seen["trusted"]:
                    return None
            if float(seen.get("drive_zoom") or 1.0) > WIDE_ZOOM:
                return None
            near = (float(seen["pan"]), float(seen["tilt"]))
            coasting = look < START_COASTING_LOOKS
            agree = START_AGREE_DEG if coasting else ARRIVED_WITHIN_DEG
            if previous and angle_between(previous, near) <= agree:
                return near
            previous = near  # still coasting after the last move, perhaps
            controller.rig.clock.sleep(START_GAP_SECONDS)
        return None

    @staticmethod
    def _look_near(
        controller: Any, near: tuple[float, float] | None
    ) -> dict[str, Any] | None:
        """One look around ``near``, also at a zoomed-in view. A weak match is fine
        here: two looks must agree."""
        if near is None:
            return None
        seen = measure_now(controller, near=near, near_only=True)
        if not seen["success"]:
            return None
        found = (float(seen["pan"]), float(seen["tilt"]))
        return seen if angle_between(near, found) <= START_NEAR_DEG else None

    def calculated_pose(self) -> Pose | None:
        """Where the camera should be by calculation, during a drive and after one
        that did not end at a confirmed position. Located on the way, it stays there
        while the package still aligns the picture."""
        controller = self._controller
        if controller is None or not has_fast_drive(controller):
            return None
        progress = controller.drive_progress()
        if progress is not None:
            return float(progress["pan"]), float(progress["tilt"]), 1.0
        known = controller.current_pose().get("last_known")
        if known is None or known is self._known_before:
            return None  # from an earlier drive, not from this one
        return self._last_pose(controller)

    def prepare(self) -> None:
        """Connect before the first click, so that it moves the camera at once.
        Nothing is sent to the motor."""
        if self._controller is not None or self.active:
            return
        try:
            self._ready_controller()
        except Exception as exc:  # noqa: BLE001 - the drive tries again and reports it
            logger.info("Camera map: not connected yet (%s)", type(exc).__name__)

    def _ready_controller(self) -> Any:
        with self._open_lock:
            if self._controller is None:
                self._controller = self._open_controller(self._grip)
                self._lead_ways_home(self._controller)
            return self._controller

    def visit(self, place: str, target: tuple[float, float]) -> str:
        def action(controller: Any, before: Position) -> tuple[str, Any]:
            start = None
            if self._place_pose(controller, place)[2] <= WIDE_ZOOM:
                start = self._visit_start(controller, before)
            else:
                self._hint(controller, before)  # a close-up keeps the careful way
            result = controller.go_to(place, **({"start": start} if start else {}))
            if result.get("error"):
                missed = "start view" in str(result["error"])
                return "no_start" if missed else "not_found", None
            pose = self._place_pose(controller, place)
            return ("arrived" if result.get("in_frame") else "short"), pose

        return self._start("visit", action, target=target, place=place)

    def save_view(
        self,
        name: str,
        schedule: dict[str, Any],
    ) -> str:
        """Keep what the camera shows now as a place."""

        def action(controller: Any, before: Position) -> tuple[str, Any]:
            self._hint(controller, before)
            report = controller.add_place_here(
                PlaceNames.package_name(name), **schedule
            )
            return self._saved(controller, name, report)

        return self._start("save", action)

    def save_waiting_view(
        self,
        name: str,
        schedule: dict[str, Any],
        on_waiting: Callable[[str], bool],
        on_undo: Callable[[], None],
    ) -> str:
        """The same for the waiting place, in place of an older one of that name.
        ``on_waiting`` gets the id and says whether the camera may wait there. After a
        Stop everything is as before: ``on_undo`` takes the choice back."""

        def save(controller: Any, drive: Drive) -> tuple[str, Any]:
            report = controller.add_place_here(name, overwrite=True, **schedule)
            # The package saves the place even if the camera was taken from it on its
            # way back to the view.
            drive.lease.check()
            outcome, pose = self._saved(controller, name, report)
            may_wait = on_waiting(report["slug"])
            if not (report.get("return") or {}).get("ok"):
                # It zoomed out and in again, but not to the same view: up to 9 % off
                # in the simulator. A visit gets closer.
                if not may_wait:
                    return outcome, None
                return self._go_on_waiting(controller, outcome, pose)
            if may_wait:
                drive.waiting = "there"
            return outcome, pose

        def action(controller: Any, before: Position) -> tuple[str, Any]:
            drive = self._running
            assert drive is not None
            self._hint(controller, before)
            older = KeptPlace(controller, name)
            try:
                result = save(controller, drive)
                drive.lease.check()
                return result
            except BaseException:
                older.restore()
                on_undo()
                raise

        return self._start("save", action)

    def save_area(
        self,
        name: str,
        area: tuple[float, float, float, float],
        schedule: dict[str, Any],
    ) -> str:
        """Drive to a drawn rectangle and keep it as a place, as close as it fits."""
        x0, y0, x1, y1 = area
        rect = self._overview_rect(area)

        def action(controller: Any, before: Position) -> tuple[str, Any]:
            self._hint(controller, before)
            report = controller.add_place_from_overview(
                PlaceNames.package_name(name),
                rect,
                zoom=None if close_ups_supported() else 1.0,
                **schedule,
            )
            return self._saved(controller, name, report)

        return self._start("save", action, target=((x0 + x1) / 2, (y0 + y1) / 2))

    def patrol(
        self,
        places: list[str],
        *,
        on_visit: Callable[[bool], None],
        on_end: Callable[[str], None],
    ) -> str:
        """One round: visit what is due, then drive home."""

        def action(controller: Any, before: Position) -> tuple[str, Any]:
            def visited(event: dict[str, Any]) -> None:
                reached = bool(event.get("in_frame")) and not event.get("error")
                on_visit(reached)
                pose = self._place_pose(controller, event["slug"]) if reached else None
                # Photos taken during the stay know where the camera looks.
                self._tracker.end_drive(
                    pose, seen_at=time.time(), estimate=self.calculated_pose()
                )

            start = self._visit_start(controller, before)
            controller.add_listener(visited)
            try:
                run = controller.run_patrol(
                    only=places,
                    stop_when_idle=True,
                    **({"start": start} if start else {}),
                )
            finally:
                controller.remove_listener(visited)
            outcome = self._patrol_outcome(str(run.get("reason") or ""))
            if run.get("position") != "home":
                return outcome, None
            pose = self._last_pose(controller)
            if outcome not in ("patrol_done", "patrol_failed"):
                return outcome, pose  # too dark: no close-up is found now
            return self._go_on_waiting(controller, outcome, pose)

        return self._start(
            "patrol",
            action,
            owner=ptz_owner.Owner.PATROL,
            reason="The patrol",
            on_end=on_end,
        )

    def stop_patrol(self) -> None:
        self._abandon("patrol")

    def _abandon(self, kind: str) -> None:
        """End a running job of that kind; the camera stops where it is."""
        drive = self._drive
        if drive is not None and drive.kind == kind and drive.outcome is None:
            drive.lease.release()
            self._on_camera_taken()

    @property
    def turning(self) -> bool:
        """The camera turns for the map. While it follows a bird it does not: there
        is a bird in the picture, except on the way home."""
        drive = self._drive
        if drive is not None and drive.kind == "follow" and not self._going_home:
            return False
        return self._grip.turning()

    @property
    def patrolling(self) -> bool:
        return self._runs("patrol")

    def _runs(self, kind: str) -> bool:
        drive = self._drive
        return drive is not None and drive.kind == kind and drive.outcome is None

    # --------------------------------------------------------------- a bird
    def follow_bird(
        self,
        first: Sighting,
        tuning: FollowTuning,
        on_end: Callable[[str, bool], None],
        still_wanted: Callable[[], bool] = lambda: True,
    ) -> str:
        """Let the package keep a bird in the picture until it is lost, then home."""
        direction = self.direction_of(first)

        def action(controller: Any, before: Position) -> tuple[str, Any]:
            # Before the lease was taken nothing stopped this start: a Stop or the
            # guided test in between found no job to end.
            if not still_wanted():
                raise ptz_owner.LeaseRevoked("following is not wanted any more")
            self._expect_start(controller, before)
            settings = controller.follow_config
            settings.dead_zone = tuning.dead_zone
            settings.zoom_dead_zone_ln = tuning.zoom_dead_zone_ln
            settings.lost_timeout_s = tuning.lost_timeout_sec
            now = self._clock()
            bird = Bird(
                tuning.lost_timeout_sec,
                tuning.target_size,
                now,
                now,
                [] if direction is None else [direction],
                tells=package_tells_the_end(),
            )
            ended = threading.Event()
            result: dict[str, Any] = {}

            def note_end(event: dict[str, Any]) -> None:
                # In the package's thread: a box after this would start it again.
                with self._bird_lock:
                    bird.taken = False
                result.update(event)
                ended.set()

            def note_given_up(_event: dict[str, Any]) -> None:
                bird.given_up = True

            controller.add_listener(note_end, events=("target_lost", "follow_ended"))
            controller.add_listener(note_given_up, events=(GIVEN_UP,))
            try:
                with self._bird_lock:
                    self._bird = bird
                    bird.taken = True
                    controller.follow(first.box, first.frame_shape, tuning.target_size)
                ended.wait()
            finally:
                controller.stop_following(wait=True)
                controller.remove_listener(note_end)
                controller.remove_listener(note_given_up)
            return self._follow_outcome(controller, result)

        self._bird = None
        return self._start(
            "follow",
            action,
            owner=ptz_owner.Owner.FOLLOW,
            reason="Following a bird",
            on_end=lambda outcome: on_end(outcome, self._grip.moves > 0),
        )

    def _expect_start(self, controller: Any, before: Position) -> None:
        """Tell the package its zoom, but only a certain one: it sizes its moves by
        it. Without one it looks on the whole map and then zooms out first."""
        # Its own last position may be older than a move with the arrows.
        controller.runner.last_pose = None
        if before.pose is None or before.state == "unknown":
            return
        measured = before.state == "known" or before.reason == "zoomed"
        wide = before.pose[2] <= WIDE_ZOOM and not self._tracker.zoomed_in
        if measured or wide:
            controller.expect_pose(*before.pose)

    def _follow_outcome(
        self, controller: Any, result: dict[str, Any]
    ) -> tuple[str, Pose | None]:
        reason = result.get("reason")
        if reason == "interrupted":
            return "stopped", None
        if reason == "safety":
            dark = "too dark" in str(result.get("error"))
            return ("dark" if dark else "unsteady"), None
        if not (result.get("home") or {}).get("ok"):
            return "home_missed", None
        if reason == "error":
            logger.warning("Following on the map: %s", result.get("error"))
            ended = "home_after_error"
        else:
            ended = "home"
        return self._go_on_waiting(controller, ended, self._last_pose(controller))

    @property
    def following_bird(self) -> bool:
        # A job that lost the camera only winds down; whoever took it decides now.
        drive = self._drive
        return self._runs("follow") and drive is not None and not drive.lease.revoked

    @property
    def returning_from_bird(self) -> bool:
        return self.following_bird and self._going_home

    @property
    def _going_home(self) -> bool:
        """The package gave the bird up, or was told to. An older one does not say so;
        it does it this long after the last box it used."""
        bird = self._bird
        if bird is None:
            return False
        if bird.sent_home or bird.left_at is not None:
            return True
        if bird.tells:
            return bird.given_up
        return self._clock() - bird.last_seen >= bird.lost_timeout_sec

    @property
    def followed_sec(self) -> float:
        bird = self._bird
        if bird is None:
            return 0.0
        ended = self._clock() if bird.left_at is None else bird.left_at
        return ended - bird.since

    @property
    def sent_home(self) -> bool:
        return self._bird is None or self._bird.sent_home

    @property
    def bird_stayed(self) -> bool:
        """It was seen after the last move towards it, or for a long time. What only
        looks like a bird from afar is gone as soon as the camera comes closer."""
        bird = self._bird
        if bird is None:
            return False
        if bird.last_box - bird.since >= STAYED_SEC:
            return True
        return bird.turned_at is not None and bird.last_box > bird.turned_at

    def _known_pose(self) -> Pose | None:
        position = self._tracker.position()
        return position.pose if position.state == "known" else None

    def direction_of(self, sighting: Sighting) -> tuple[float, float] | None:
        pose = self._known_pose()
        if pose is None and self.patrolling and not self._tracker.zoomed_in:
            # A bird often shows up before the patrol has confirmed its place. The
            # calculation is mostly within 3 degrees by then, and up to 5 while the
            # camera comes to rest.
            pose = self.calculated_pose()
        if pose is None:
            return None
        height, width = sighting.frame_shape[:2]
        x0, y0, x1, y1 = sighting.box
        box = (x0 / width, y0 / height, (x1 - x0) / width, (y1 - y0) / height)
        return box_directions(self._view, [pose], [box])[0]

    def bird_directions(self) -> list[tuple[float, float]]:
        """Where the bird was at first and at last, as far as that was known."""
        return [] if self._bird is None else list(self._bird.directions)

    def shows(self, directions: list[tuple[float, float]]) -> bool:
        """The camera rests, maybe at a place of the patrol, and has one of these
        directions in its picture."""
        pose = self._known_pose()
        if pose is None or self._grip.turning():
            return False
        if self.active and not self.patrolling:
            return False
        pan, tilt = np.asarray(directions, dtype=float).T
        return bool(points_in_view(self._view, pose, pan, tilt).any())

    def taken_at_rest(self, sighting: Sighting) -> bool:
        """Else it shows the bird where it no longer is, or a smear that looks like
        one. It is asked after the analysis, when the camera may stand again."""
        lease = self._grip.lease
        rested_at = self._grip.last_stop + TURNING_TAIL_SEC
        moving = lease is not None and lease.moving
        return not moving and sighting.received_monotonic >= rested_at

    def see_bird(self, sighting: Sighting) -> None:
        if not self.taken_at_rest(sighting):
            return
        with self._bird_lock:
            bird, controller = self._bird, self._controller
            if bird is None or not bird.taken or controller is None:
                return
            if self._going_home:
                return  # not used any more; the next bird starts anew at home
            controller.follow(sighting.box, sighting.frame_shape, bird.target_size)
            bird.last_seen = bird.last_box = self._clock()
            direction = self.direction_of(sighting)
            if direction is not None:
                bird.directions = [*bird.directions[:1], direction]

    def nearest_to_bird(self, sightings: list[Sighting]) -> int | None:
        """Which box of one frame is nearest to where the followed bird was last. Only the
        package knows how far the camera turned since. None: it cannot say."""
        with self._bird_lock:
            bird, controller = self._bird, self._controller
            if bird is None or not bird.taken or controller is None or not sightings:
                return None
            nearest = getattr(controller, "nearest_box", None)
            if nearest is None:  # an older package
                return None
            return nearest([s.box for s in sightings], sightings[0].frame_shape)

    def see_no_bird(self) -> None:
        with self._bird_lock:
            if self._bird is not None and self._bird.taken and self._controller:
                self._controller.no_target()

    def stop_following(self) -> None:
        with self._bird_lock:
            if self._bird is not None and self._bird.taken and self._controller:
                self._bird.sent_home = True  # it drives home from here on
                self._controller.stop_following(wait=False)

    def drop_bird(self) -> None:
        self._abandon("follow")

    def drop_return(self) -> None:
        self._abandon("return")

    @staticmethod
    def _patrol_outcome(reason: str) -> str:
        if reason == "nothing due":
            return "patrol_done"
        if "too dark" in reason:
            return "dark"
        if reason.startswith("safety"):
            return "unsteady"
        return "patrol_failed" if "failed visits" in reason else "stopped"

    @staticmethod
    def _place_pose(controller: Any, place: str) -> tuple[float, float, float]:
        found = controller.get_place(place)
        return float(found["pan"]), float(found["tilt"]), float(found["zoom"])

    @staticmethod
    def _last_pose(controller: Any) -> tuple[float, float, float] | None:
        known = controller.current_pose().get("last_known") or {}
        if known.get("pan") is None:
            return None
        zoom = float(known.get("zoom") or 1.0)
        return float(known["pan"]), float(known["tilt"]), zoom

    def _saved(
        self, controller: Any, name: str, report: dict[str, Any]
    ) -> tuple[str, Any]:
        PlaceNames(controller.data_dir).remember(name)
        return "saved", self._place_pose(controller, report["slug"])

    def _patrol_step(self) -> dict[str, Any]:
        """What the running patrol does: visiting, dwelling or going home."""
        status = self._controller.status if self._controller is not None else {}
        return {"step": status.get("state"), "place": status.get("place")}

    def _follow_step(self, drive: Drive) -> dict[str, Any]:
        """After a Stop the job still winds down for a moment, without moving."""
        step = "following"
        if drive.lease.revoked:
            step = "stopping"
        elif drive.kind == "return" or self._going_home:
            step = "returning"
        return {"step": step}

    def _interruption(self) -> type[BaseException]:
        """How a job learns that the camera is gone.

        During a visit it must look like Ctrl-C: the package counts any other
        error as a failed visit. On the way home, which the package also starts
        after a Ctrl-C, an ordinary error leaves the patrol before it notes the
        interrupted visit as done, so the place stays due.
        """
        controller = self._controller
        going_home = (
            controller is not None and controller.status.get("state") == "going_home"
        )
        return ptz_owner.LeaseRevoked if going_home else KeyboardInterrupt

    def _tell_first_move(self) -> None:
        try:
            self._on_move(self._camera_id)
        except Exception:  # noqa: BLE001 - a listener must never block a drive
            logger.exception("Camera map: a drive could not be reported")

    def _note_start(self, zooms_in: bool = False) -> None:
        if self.following_bird and not self._going_home:
            bird, now = self._bird, self._clock()
            # A move towards a bird follows its box within a pulse or two. The way
            # home begins about when _going_home turns true, sometimes just before.
            if bird is not None and now - bird.last_seen < TOWARDS_SEC:
                bird.turned_at = now
            # As with the usual following, the watcher locates the view whenever
            # the camera rests; how far it is zoomed in is not certain.
            self._tracker.note_command(zooms_in=True)
            return
        if not self._tracker.driving:
            self._tracker.begin_drive()
        if zooms_in:
            # The calculation knows no zoom. Whoever takes the camera now must not
            # start as if it had its widest view.
            self._tracker.note_command(zooms_in=True)

    def status(self) -> dict[str, Any] | None:
        drive = self._drive
        if drive is None:
            return None
        steps: dict[str, Any] = {}
        if drive.outcome is None and drive.kind == "patrol":
            steps = self._patrol_step()
        elif drive.outcome is None and drive.kind in ("follow", "return"):
            steps = self._follow_step(drive)
        if drive.outcome is None and drive.waiting == "going":
            if not drive.lease.revoked:
                steps = {"step": "to_waiting_place"}
        end = drive.finished if drive.finished is not None else self._clock()
        return {
            "id": drive.id,
            "kind": drive.kind,
            "active": drive.outcome is None,
            "target": drive.target,
            "phase": self._grip.phase() if drive.outcome is None else None,
            "outcome": drive.outcome,
            "waiting": drive.waiting,
            "seconds": round(max(0.0, end - drive.started), 1),
            **steps,
            **self._heading(drive, steps),
            "still_there": self._still_there(drive),
        }

    @staticmethod
    def _heading(drive: Drive, steps: dict[str, Any]) -> dict[str, Any]:
        """Where a running drive goes, if that is Home or a place."""
        step = steps.get("step")
        going = drive.outcome is None and not drive.lease.revoked
        home = drive.kind in ("home", "return") or step in (
            "returning",
            "going_home",
            "to_waiting_place",
        )
        place = steps.get("place") if step == "visiting" else drive.place
        return {
            "to_home": going and home,
            "to_place": place if going and not home else None,
        }

    def _still_there(self, drive: Drive) -> bool:
        """The camera has not left the view this drive ended at, as far as that is
        known. Another program may have turned it: only the picture tells."""
        if drive.outcome is None or drive.moves != self._tracker.commands:
            return False
        pose = self._known_pose()
        if drive.ended_at is not None:
            return pose is not None and self._is_at(pose, drive.ended_at)
        if pose is None or drive.should_be_at is None:
            return True
        return self._is_at(pose, drive.should_be_at)

    def whereabouts(
        self, places: dict[str, Pose], home: Pose
    ) -> tuple[bool, str | None]:
        """Is the camera at Home, and at which place? From where it is known to look
        now, not from the last drive. ``home``: the wide view of the map."""
        pose = self._known_pose()
        drive = self._drive
        if pose is None:
            return False, None
        if drive is not None and drive.outcome is None:
            # On its round the camera stays at the places for a while.
            if drive.kind != "patrol" or self._patrol_step()["step"] != "dwelling":
                return False, None
        chosen = self._waiting_place()
        rest = self._rest
        unmoved = drive is not None and drive.moves == self._tracker.commands
        near = {
            name: angle_between(pose[:2], place[:2])
            for name, place in places.items()
            if self._is_at(pose, place)
        }
        if drive is not None and unmoved and drive.outcome == "short":
            near.pop(str(drive.place), None)  # its picture did not show the place
        here = None
        if drive is not None and unmoved and drive.outcome == "arrived":
            here = drive.place if drive.place in near else None
        if here is None and rest is not None and rest.reached and rest.place in places:
            # The package accepts more than ``_is_at``.
            if rest.moves == self._tracker.commands and self._is_at(pose, rest.pose):
                here = rest.place
        if here is None and chosen is None and self._same_view(pose, home):
            return True, None
        if here is None and chosen in near:
            here = chosen
        if here is None and near:
            here = min(near, key=near.__getitem__)
        return here is not None and here == chosen, here

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def wait(self, timeout: float | None = None) -> bool:
        with self._start_lock:  # a thread that is just being started cannot be joined
            thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return not self.active

    def close(self, timeout: float = 10.0) -> None:
        """End a running drive; the camera stops where it is. No new one starts."""
        with self._start_lock:
            self._closed = True
        drive = self._drive
        if drive is not None and drive.outcome is None:
            drive.lease.release()
            self._on_camera_taken()
        if self.wait(timeout):
            self._drop_controller()

    def reopen(self) -> None:
        self._closed = False

    # ------------------------------------------------------------------ job
    def _start(
        self,
        kind: str,
        action: Action,
        *,
        target: tuple[float, float] | None = None,
        place: str | None = None,
        owner: ptz_owner.Owner = ptz_owner.Owner.USER,
        reason: str = "A drive on the camera map",
        on_end: Callable[[str], None] | None = None,
        yields_to_patrol: bool = False,
    ) -> str:
        with self._start_lock:
            if self._closed:
                raise DriveRefused("replaced", "The camera map is closed")
            if yields_to_patrol and self.patrolling:
                raise DriveRefused("busy", "The patrol has the camera")
            try:
                lease = ptz_owner.acquire(
                    self._camera_id,
                    owner,
                    reason,
                    on_revoke=self._on_camera_taken,
                )
            except ptz_owner.LeaseRefused as exc:
                raise DriveRefused("busy", str(exc)) from exc
            except ptz_owner.LeaseRevoked as exc:
                raise DriveRefused("replaced") from exc
            try:
                # Following may interrupt a patrol, so it keeps watching then.
                if owner == ptz_owner.Owner.USER:
                    self._pause_following()
            except RuntimeError as exc:
                lease.release()
                raise DriveRefused("busy", str(exc)) from exc
            drive = Drive(
                kind, lease, self._clock(), target=target, place=place, on_end=on_end
            )
            previous, self._drive = self._thread, drive
            # Asked after the drive can be seen by ``close``: whichever comes first,
            # the end of the app or this drive, nothing starts behind it.
            if self._closing():
                lease.release()
                drive.outcome, drive.finished = "stopped", self._clock()
                self._resume_following()
                raise DriveRefused("busy")
            self._thread = threading.Thread(
                target=self._run,
                args=(drive, action, previous),
                name="ptz-map-drive",
                daemon=True,
            )
            self._thread.start()
            return drive.id

    def _on_camera_taken(self) -> None:
        self._resume_following()
        controller = self._controller
        if controller is not None:
            controller.stop_patrol(immediate=True, wait=False)

    def _run(
        self, drive: Drive, action: Action, previous: threading.Thread | None
    ) -> None:
        lease = drive.lease
        outcome, pose = "failed", None
        if previous is not None:
            previous.join()  # the replaced drive cannot move any more, only finish
        self._grip.take(lease)
        self._running = drive
        before = self._tracker.position()
        if before.pose is None:
            before = replace(before, pose=self._tracker.last_pose())
        self._zoomed_in = self._tracker.zoomed_in
        left, self._unconfirmed = self._unconfirmed, None
        still_there = left is not None and left[1] == self._tracker.commands
        self._left_at = left[0] if left is not None and still_there else None
        drive.rested = self._tracker.rests
        if drive.kind != "follow":
            self._tracker.begin_drive()
        try:
            lease.check()
            self._marker.parent.mkdir(parents=True, exist_ok=True)
            self._marker.touch()
            controller = self._ready_controller()
            # A preset may still be on its way; the package needs a still start.
            controller.rig.driver.stop()
            self._known_before = controller.current_pose().get("last_known")
            outcome, pose = action(controller, before)
        except BaseException as exc:  # noqa: BLE001 - the package cancels with
            # KeyboardInterrupt and could end with SystemExit; a thread has
            # nobody else to handle them.
            outcome = self._outcome_of(exc)
            if outcome in ("failed", "camera_error"):
                logger.warning("Camera map drive ended: %s", outcome, exc_info=exc)
                self._drop_controller()
            else:
                logger.info("Camera map drive ended: %s (%s)", outcome, exc)
        finally:
            if lease.revoked:
                outcome, pose = "stopped", None
            stopped = self._confirm_stop(lease)
            calculated = self.calculated_pose()
            self._tracker.end_drive(pose, seen_at=time.time(), estimate=calculated)
            if self._rest is not None and self._rest.moves is None:
                self._rest.moves = self._tracker.commands
            drive.ended_at, drive.moves = pose, self._tracker.commands
            if outcome == "unconfirmed" and calculated is not None:
                drive.should_be_at = calculated
                self._unconfirmed = calculated[:2], self._tracker.commands
            lease.release()
            if lease.owner == ptz_owner.Owner.USER:
                self._resume_following()
                if drive.kind != "return":  # its end is reported below
                    self._give_the_user_time()
            if stopped:
                self._marker.unlink(missing_ok=True)
            outcome = outcome if stopped else "camera_error"
            if drive.on_end is not None:
                drive.on_end(outcome)
            drive.finished = self._clock()
            drive.outcome = outcome

    def _confirm_stop(self, lease: ptz_owner.Lease) -> bool:
        """The driver already tried; a silent camera gets Stop until it answers."""
        if not lease.moving:
            return True
        from core.ptz_core import stop_until_confirmed

        lease.release()  # nobody else can move the camera before it stands
        if stop_until_confirmed(self._camera_id).wait(STOP_WAIT_SEC):
            return True
        logger.error("Camera map: the camera did not confirm its stop")
        return False

    @staticmethod
    def _outcome_of(exc: BaseException) -> str:
        from image_guided_ptz.session import SafetyAbort
        from image_guided_ptz.settle import NotSettled
        from image_guided_ptz.stages.places import PlaceError

        if isinstance(exc, ptz_owner.LeaseRevoked | KeyboardInterrupt):
            return "stopped"
        if isinstance(exc, ValueError) and "rectangle" in str(exc):
            return "outside"
        if isinstance(exc, PlaceError):
            if "start view" in str(exc) or "does not localize" in str(exc):
                return "no_start"
            return "not_saved" if "not saved" in str(exc) else "low_detail"
        if isinstance(exc, SafetyAbort):
            return "dark" if "too dark" in str(exc) else "unsteady"
        if isinstance(exc, NotSettled):
            return "unsteady"
        return "camera_error" if isinstance(exc, Exception) else "failed"

    def _drop_controller(self) -> None:
        controller, self._controller = self._controller, None
        if controller is not None:
            try:
                controller.rig.frames.close()
            except Exception:  # noqa: BLE001 - only frees a connection
                logger.debug("Camera map connection close failed", exc_info=True)

    # ------------------------------------------------------------ following
    def _pause_following(self) -> None:
        follower = self._follower()
        if follower is not None:
            follower.pause_for_external(PAUSE_REASON)
            with self._pause_lock:
                self._pause_held = True

    def _resume_following(self) -> None:
        with self._pause_lock:
            held, self._pause_held = self._pause_held, False
        follower = self._follower()
        if held and follower is not None:
            follower.resume_from_external()

    def _give_the_user_time(self) -> None:
        """Following waits after a drive as it does after the arrows."""
        follower = self._follower()
        if follower is not None:
            try:
                follower.notify_manual_drive()
            except Exception:  # noqa: BLE001 - following is optional here
                logger.warning("Following was not told about the drive", exc_info=True)
