"""Where the camera looks right now, from its picture alone.

About once per second the newest frame is compared with the one before. That is
cheap and sends nothing to the camera. Only when the picture has come to rest is
it located on the map, once per view.
"""

from __future__ import annotations

import logging
import math
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np

from core.ptz_map_geometry import angle_between

logger = logging.getLogger(__name__)

# A view counts as at rest after this long without a visible change. Cheap
# cameras coast and refocus for about a second after a stop.
STILL_SECONDS = 2.0
# Two located frames must agree this well; the package's own rule for a move.
AGREE_DEG = 2.0
# The two frames are taken at least this far apart, so one bad frame cannot
# confirm itself.
FRAME_GAP_SECONDS = 1.0
# Without a position nearby, locating searches the whole map and costs seconds of
# CPU on small computers.
MEASURE_INTERVAL_SECONDS = 30.0
MEASURE_INTERVAL_MAX_SECONDS = 900.0
# Matching fails below a mean brightness of about 40 (package README).
DARK_MEAN = 40.0
# A shift of the whole picture above this share of its width is camera motion.
# 1.2 % is about 0.7 degrees on a 60 degree lens, well inside AGREE_DEG.
SHIFT_SHARE = 0.012
# After a command the picture may not have changed yet (stream delay).
COMMAND_QUIET_SECONDS = 1.5
# Light and shadows wander during the day; the comparison picture follows.
REFERENCE_REFRESH_SECONDS = 300.0
STALE_FRAME_SECONDS = 5.0
COMPARE_WIDTH = 320
MAX_VIEWS = 200
# Keeps the end of one part of a view and the start of the next apart.
SPLIT_GAP_SECONDS = 0.001


@dataclass(frozen=True)
class FrameSample:
    frame: np.ndarray
    frame_id: int
    received_at: float  # wall clock
    received_monotonic: float


@dataclass(frozen=True)
class Position:
    """``state`` is known, estimated or unknown; ``reason`` says why not known."""

    state: str = "unknown"
    reason: str = "waiting"
    pose: tuple[float, float, float] | None = None
    seen_at: float | None = None
    # By this zoom a drive from here chooses its way; None: by that of the pose. It
    # belongs to one look, so it goes when the camera moves.
    drive_zoom: float | None = None


@dataclass
class View:
    """One stretch of time in which the picture stood still."""

    started_at: float
    started_mono: float
    reference: np.ndarray
    reference_mono: float
    first: FrameSample
    position: Position | None = None  # None until located or given up
    ended_at: float | None = None
    attempts: int = 0
    next_measure_mono: float = 0.0
    detector_seconds: float = 0.0
    following: bool = False
    commands: int = 0  # commands sent before it began
    drifted: bool = False


def small_grey(frame: np.ndarray) -> np.ndarray:
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    height = max(8, round(grey.shape[0] * COMPARE_WIDTH / grey.shape[1]))
    return cv2.resize(grey, (COMPARE_WIDTH, height), interpolation=cv2.INTER_AREA)


def compare_pictures(before: np.ndarray, now: np.ndarray) -> str:
    """``still``, ``moved`` or ``unclear``, with the package's guard thresholds."""
    from image_guided_ptz import guard

    if before.shape != now.shape:
        raise ValueError(f"pictures of {before.shape} and {now.shape} do not compare")
    if min(float(before.mean()), float(now.mean())) < DARK_MEAN:
        return "unclear"
    result = guard.dense_compare(before, now)
    if not result["textured"]:
        return "unclear"
    shift = math.hypot(result["dx"], result["dy"]) / before.shape[1]
    if result["ncc0"] < guard.NCC_CHANGED:
        return "moved"
    if result["response"] >= guard.DENSE_RESPONSE_MIN and shift > SHIFT_SHARE:
        return "moved"
    return "still" if result["ncc0"] >= guard.NCC_SAME else "unclear"


class PositionTracker:
    """State machine behind the map card; one thread calls :meth:`tick`."""

    def __init__(
        self,
        measure: Callable[..., dict[str, Any]],
        *,
        clock: Callable[[], float],
        on_view: Callable[[View], None] | None = None,
        compare: Callable[[np.ndarray, np.ndarray], str] = compare_pictures,
    ) -> None:
        self._measure = measure
        self._clock = clock
        self._on_view = on_view or (lambda _view: None)
        self._compare = compare
        self._lock = threading.RLock()
        self._position = Position()
        self._views: deque[View] = deque(maxlen=MAX_VIEWS)
        self._view: View | None = None
        self._previous: np.ndarray | None = None
        self._last_frame_id: int | None = None
        self._still_since: FrameSample | None = None
        self._still_mono = 0.0
        self._last_measure_mono = -math.inf
        self._last_command_mono = -math.inf
        self._commands = 0
        self._last_tick_mono: float | None = None
        self._driving = False
        self._arrived: Position | None = None
        self._drive_ended_mono = -math.inf
        self._last_pose: tuple[float, float, float] | None = None
        self._zoomed_in = False

    # ------------------------------------------------------------- reading
    def position(self) -> Position:
        with self._lock:
            return self._position

    def look_again(self) -> None:
        """There is light again: the pauses between two looks grew over the night."""
        with self._lock:
            view = self._view
            if view is not None and self._position.state == "unknown":
                view.attempts, view.next_measure_mono = 0, self._clock()

    def last_pose(self) -> tuple[float, float, float] | None:
        """Where the camera was last seen or calculated, also after a look found
        nothing. Only a hint where to look first."""
        with self._lock:
            return self._position.pose or self._last_pose

    def position_at(self, captured_at: float) -> tuple[str, Position | None]:
        """Position valid when a photo was taken: ``(state, position)``.

        ``pending`` means the view is still being located.
        """
        with self._lock:
            for view in reversed(self._views):
                if captured_at < view.started_at:
                    continue
                if view.ended_at is not None and captured_at > view.ended_at:
                    break
                if view.position is not None and view.position.state != "unknown":
                    return view.position.state, view.position
                return ("pending" if view.ended_at is None else "unknown"), None
            # The picture is coming to rest: its view opens in a moment and
            # starts at the first still frame.
            settling = self._still_since
            if (
                self._view is None
                and settling is not None
                and captured_at >= settling.received_at
            ):
                return "pending", None
            return "unknown", None

    @property
    def rests(self) -> bool:
        """The camera has stood still for longer than the picture may be late."""
        with self._lock:
            return self._view is not None

    def when_standing(self, seconds: float, action: Callable[[], None]) -> None:
        """Call ``action`` if the camera has stood for so long. A move that is reported
        meanwhile waits until it is done."""
        with self._lock:
            view = self._view
            if view is not None and self._clock() - view.started_mono >= seconds:
                action()

    # ------------------------------------------------------------- driving
    def note_command(self, *, zooms_in: bool = False) -> None:
        """A move was sent: the old position is only an estimate from now on."""
        with self._lock:
            self._zoomed_in = self._zoomed_in or zooms_in
            self._commands += 1
            self._last_command_mono = self._clock()
            self._leave_view("moving")

    @property
    def zoomed_in(self) -> bool:
        """Zoomed in by a command here, and no position was confirmed since."""
        with self._lock:
            return self._zoomed_in

    @property
    def commands(self) -> int:
        """Moves sent so far; unchanged means nobody here moved the camera."""
        with self._lock:
            return self._commands

    @property
    def driving(self) -> bool:
        with self._lock:
            return self._driving

    def begin_drive(self) -> None:
        """The package drives; it locates itself, so nothing is measured here."""
        with self._lock:
            self._driving = True
            self.note_command()

    def note_estimate(self, pose: tuple[float, float, float]) -> None:
        """Where a drive that is still going on has got to."""
        with self._lock:
            if self._driving:
                self._position = replace(self._position, pose=pose)

    def end_drive(
        self,
        pose: tuple[float, float, float] | None,
        *,
        seen_at: float,
        estimate: tuple[float, float, float] | None = None,
    ) -> None:
        """``pose`` is the package's confirmed end position, if it reached one;
        else ``estimate`` is where the camera should be by calculation."""
        with self._lock:
            self._driving = False
            self._last_command_mono = self._drive_ended_mono = self._clock()
            self._still_since = self._previous = None
            self._arrived = None
            if pose is not None:
                self._zoomed_in = False
                self._arrived = self._position = Position("known", "", pose, seen_at)
            elif estimate is not None:
                self._position = replace(self._position, pose=estimate)

    # ------------------------------------------------------------- watching
    def tick(
        self,
        sample: FrameSample | None,
        *,
        detector_active: bool = False,
        following: bool = False,
    ) -> None:
        now = self._clock()
        with self._lock:
            elapsed = (
                0.0 if self._last_tick_mono is None else now - self._last_tick_mono
            )
            self._last_tick_mono = now
            if self._driving:
                return
            if (
                sample is None
                or sample.frame_id == self._last_frame_id
                or now - sample.received_monotonic > STALE_FRAME_SECONDS
            ):
                if self._view is None and self._position.pose is None:
                    self._position = Position(reason="no_frames")
                return
            self._last_frame_id = sample.frame_id
            picture = small_grey(sample.frame)
            previous, self._previous = self._previous, picture
            if self._view is not None:
                self._watch_view(self._view, sample, previous, picture, now)
            view = self._view
            if view is None:
                self._wait_for_rest(sample, previous, picture, now)
                if self._view is not None:
                    self._view.following = following
                return
            if view.following != following:
                view = self._note_following(view, sample, now, following)
            # Birds are not detected in the dark. Counting the night would make the
            # view the camera rests at look poor beside those visited by day.
            if detector_active and float(picture.mean()) >= DARK_MEAN:
                # A long pause between two ticks is not proven watch time.
                view.detector_seconds += min(elapsed, STALE_FRAME_SECONDS)
            due = (
                view.position is None or view.position.state == "unknown"
            ) and now >= max(
                view.next_measure_mono,
                self._last_measure_mono + MEASURE_INTERVAL_SECONDS,
            )
            ready = (
                sample.received_monotonic - view.first.received_monotonic
                >= FRAME_GAP_SECONDS
            )
        if due and ready:
            self._locate(view, sample, picture)

    def _change(self, before: np.ndarray, now: np.ndarray) -> str:
        """Another shape is another stream, so nothing is known of the view."""
        return "moved" if before.shape != now.shape else self._compare(before, now)

    def _watch_view(
        self,
        view: View,
        sample: FrameSample,
        previous: np.ndarray | None,
        picture: np.ndarray,
        now: float,
    ) -> None:
        step = self._change(previous, picture) if previous is not None else "unclear"
        drift = self._change(view.reference, picture)
        if step == "moved" or (drift == "moved" and view.drifted):
            self._leave_view("moving", ended_at=sample.received_at)
            return
        # One odd frame against the reference may be a bird in front of the lens.
        view.drifted = drift == "moved"
        if drift == "still" and now - view.reference_mono > REFERENCE_REFRESH_SECONDS:
            view.reference, view.reference_mono = picture, now

    def _note_following(
        self, view: View, sample: FrameSample, now: float, following: bool
    ) -> View:
        """Following often begins while the camera still stands at its overview:
        the hours before must not count as following."""
        if view.position is None or view.position.state == "unknown":
            # Not located yet, so its photos still wait for this one view.
            view.following = True
            return view
        view.ended_at = sample.received_at
        self._on_view(view)
        self._view = replace(
            view,
            started_at=sample.received_at + SPLIT_GAP_SECONDS,
            started_mono=now,
            ended_at=None,
            detector_seconds=0.0,
            following=following,
        )
        self._views.append(self._view)
        self._on_view(self._view)
        return self._view

    def _wait_for_rest(
        self,
        sample: FrameSample,
        previous: np.ndarray | None,
        picture: np.ndarray,
        now: float,
    ) -> None:
        moving = previous is None or self._change(previous, picture) == "moved"
        if moving and now - self._drive_ended_mono > STALE_FRAME_SECONDS:
            # Later than any stream delay: somebody else moved the camera.
            self._arrived = None
            if self._position.state == "known":
                self._position = replace(
                    self._position, state="estimated", reason="moving"
                )
        if moving or now - self._last_command_mono < COMMAND_QUIET_SECONDS:
            self._still_since = None
            return
        if self._still_since is None:
            self._still_since, self._still_mono = sample, now
            return
        if now - self._still_mono < STILL_SECONDS:
            return
        view = View(
            started_at=self._still_since.received_at,
            started_mono=self._still_mono,
            reference=picture,
            reference_mono=now,
            first=self._still_since,
            commands=self._commands,
        )
        self._still_since = None
        arrived, self._arrived = self._arrived, None
        last = self._views[-1] if self._views else None
        if arrived is not None:
            view.position = arrived
        elif (
            last is not None
            and last.commands == self._commands
            and last.position is not None
            and last.position.state == "known"
            and self._change(last.reference, picture) == "still"
        ):
            # Something passed in front of the lens; the camera never moved.
            view.position = last.position
        self._view = view
        self._views.append(view)
        if view.position is not None:
            self._position = view.position
            self._on_view(view)
        elif self._position.reason == "moving":
            self._position = replace(self._position, reason="waiting")

    def _leave_view(self, reason: str, *, ended_at: float | None = None) -> None:
        view, self._view = self._view, None
        self._still_since = None
        self._arrived = None
        pose = self._position.pose
        self._position = Position(
            "estimated" if pose is not None else "unknown",
            reason,
            pose,
            self._position.seen_at,
        )
        if view is not None:
            last_seen = view.started_at + (self._clock() - view.started_mono)
            view.ended_at = ended_at if ended_at is not None else last_seen
            self._on_view(view)

    def _locate(self, view: View, sample: FrameSample, picture: np.ndarray) -> None:
        """Runs without the lock: locating takes seconds, the page keeps reading."""
        if float(picture.mean()) < DARK_MEAN:
            result = Position(reason="dark")
        else:
            pose = self.last_pose()
            result = self._locate_pair(
                view.first.frame, sample.frame, pose[:2] if pose else None
            )
        with self._lock:
            now = self._clock()
            self._last_measure_mono = now
            if self._view is not view:
                return  # the camera moved meanwhile: the result is about the past
            view.attempts += 1
            view.next_measure_mono = now + min(
                MEASURE_INTERVAL_SECONDS * 2 ** (view.attempts - 1),
                MEASURE_INTERVAL_MAX_SECONDS,
            )
            if result.state != "unknown":
                result = replace(result, seen_at=sample.received_at)
            view.position = result
            view.first = sample
            self._last_pose = self._position.pose or self._last_pose
            if result.state != "unknown":
                self._zoomed_in = False  # the position says how far
            self._position = result
            self._on_view(view)

    def _locate_pair(
        self,
        first: np.ndarray,
        second: np.ndarray,
        near: tuple[float, float] | None,
    ) -> Position:
        """Looks near the last position first; the picture decides."""
        found = []
        for frame in (first, second):
            try:
                # The second frame only confirms the first: searching the whole map
                # again would double the time (15 s per search on a NAS).
                measured = self._measure(frame, near, bool(found))
            except Exception:  # noqa: BLE001 - one bad frame must not end the watcher
                logger.warning("Camera position could not be measured", exc_info=True)
                return Position(reason="error")
            if not measured.get("success"):
                return Position(reason="no_match")
            found.append(measured)
            near = (float(measured["pan"]), float(measured["tilt"]))
        a, b = found
        if angle_between((a["pan"], a["tilt"]), (b["pan"], b["tilt"])) > AGREE_DEG:
            return Position(reason="disagree")
        pose = (float(b["pan"]), float(b["tilt"]), float(b.get("zoom") or 1.0))
        if not (a.get("trusted") and b.get("trusted")):
            return Position("estimated", "zoomed", pose, drive_zoom=b.get("drive_zoom"))
        return Position("known", "", pose, drive_zoom=b.get("drive_zoom"))
