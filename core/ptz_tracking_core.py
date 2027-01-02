"""
Auto PTZ tracking state machine.

The controller consumes lightweight detection signals and queues PTZ commands
for a background worker so object detection never waits on ONVIF I/O.
"""

import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from core import ptz_core, ptz_owner
from detectors.od_classes import is_bird_od_class
from logging_config import get_logger

if TYPE_CHECKING:
    from core.ptz_map_follow import MapFollow

logger = get_logger(__name__)

# Goto-retry policy for cheap ONVIF PTZ cameras.
#
# Observed in the field: a cheap camera will sometimes reject
# GotoPreset with a generic "Preset token does not exist" SOAP fault
# even though GetPresets lists the same token — typically when a
# previous goto is still mid-flight, when the camera is busy with an
# internal task, or as a transient SOAP/network blip. A short retry
# converts most of those into eventual success without flooding the
# camera. Only goto commands are retried; move/stop are time-critical
# (they reflect operator joystick state) and must not be replayed.
_GOTO_RETRY_ATTEMPTS = 2  # additional attempts after the first → 3 total
_GOTO_RETRY_BACKOFF_SEC = 0.8

# Follow-mode reacquisition policy. The controller extrapolates a short,
# coherent target trajectory after the detector loses the bird. A bounded
# number of short corrections and one zoom-out widen the chance of seeing it
# again before the normal lost-timeout returns the camera to overview.
_TARGET_MOTION_HISTORY_SIZE = 5
_TARGET_MOTION_MAX_GAP_SEC = 2.5
_TARGET_REASSOCIATION_MAX_DISTANCE = 0.45
_LOST_SEARCH_WINDOW_SEC = 8.0
_LOST_SEARCH_PREDICT_AHEAD_SEC = 0.6
_LOST_SEARCH_MAX_BURSTS = 4
_LOST_SEARCH_MIN_INTERVAL_SEC = 0.35
_LOST_SEARCH_DEADBAND = 0.04
_LOST_SEARCH_MIN_COMMAND_SPEED = 0.08

PtzState = Literal[
    "idle", "overview", "settling", "tracking", "lost_grace", "returning"
]


@dataclass(frozen=True)
class PtzCommand:
    action: Literal["goto", "move", "stop"]
    camera_id: int
    preset_token: str = ""
    pan: float = 0.0
    tilt: float = 0.0
    zoom: float = 0.0
    duration_ms: int = 250
    use_manual_tuning: bool = True
    # Speculative state committed under _lock at enqueue time so the
    # cooldown gate sees the in-flight target. If the worker later
    # reports the goto failed, the rollback uses these fields to undo
    # the commit — but only if _last_preset still matches (CAS check),
    # so a newer enqueue is never clobbered by a stale failure.
    rollback_preset: str = ""
    rollback_zone: str = ""
    # A user's "return to overview" click runs on the same worker as following.
    owner: ptz_owner.Owner = ptz_owner.Owner.FOLLOW


class AutoPtzController:
    """Detection-driven continuous-movement PTZ controller."""

    def __init__(
        self,
        *,
        camera_provider: Callable[[], dict[str, Any] | None] | None = None,
        command_runner: Callable[[PtzCommand], None] | None = None,
        clock: Callable[[], float] | None = None,
        worker_enabled: bool = True,
    ) -> None:
        self._camera_provider = camera_provider or ptz_core.find_auto_ptz_camera
        self._command_runner = command_runner or self._run_command
        self._clock = clock or time.monotonic
        self._worker_enabled = worker_enabled
        self._queue: queue.Queue[PtzCommand] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._state: PtzState = "idle"
        self._last_seen_mono = 0.0
        self._last_command_mono = 0.0
        self._last_error = ""
        self._last_zone = ""
        self._last_preset = ""
        self._last_target_center: tuple[float, float] | None = None
        self._target_motion_samples: deque[tuple[float, float, float]] = deque(
            maxlen=_TARGET_MOTION_HISTORY_SIZE
        )
        self._lost_search_started_mono = 0.0
        self._lost_search_last_command_mono = 0.0
        self._lost_search_bursts = 0
        self._lost_search_stop_sent = False
        self._lost_search_zoom_out_sent = False
        self._lost_search_velocity: tuple[float, float] | None = None
        self._predicted_target_center: tuple[float, float] | None = None
        self._last_follow_direction: tuple[float, float] | None = None
        self._last_tracking_move_until = 0.0
        # Normalised (x, y, w, h) bbox of the current target, surfaced in
        # status() for the live tracking overlay. Set alongside
        # _last_target_center; held through lost_grace; cleared on the
        # transition to returning / overview / idle (see _set_idle and the
        # returning transitions). Presentation-only — no control logic.
        self._last_target_bbox: tuple[float, float, float, float] | None = None
        self._manual_view_until: float = 0.0  # 0 = no manual-view override active
        # Lost-detection cooldown: when a frame has no Bird above the
        # confidence threshold, we set this deadline and reject new
        # detection-driven moves until it elapses. Lets the cam actually
        # complete its return-to-overview goto before the next stray
        # high-confidence false-positive yanks it back into tracking.
        # 0.0 = no cooldown active.
        self._lost_cooldown_until: float = 0.0
        # External pause (e.g., the in-UI empirical probe wizard) takes
        # exclusive control of the camera. While set, handle_detections /
        # handle_no_detection become no-ops so the controller cannot
        # fight the wizard's commands. Empty string = not paused.
        self._external_pause_reason: str = ""
        # Follow-mode zoom-in budget: total seconds of zoom-in burst
        # accumulated since the last overview goto. Bounds the lens at
        # its near-focus limit on cams without absolute zoom feedback.
        # Reset to 0 by every return_to_overview / lost-timeout goto.
        self._zoom_in_budget_used_sec: float = 0.0
        # Set when the operator took manual control (joystick or non-
        # overview preset goto) so we have no idea where the lens
        # currently sits. Follow-mode refuses to zoom in until an
        # overview goto re-establishes a known wide-angle baseline.
        # Safer than guessing; clears on overview goto.
        self._zoom_in_locked_until_overview: bool = False
        # Following with the camera map, used only with the setting
        # ``follow_with_map``; without a map everything here works as ever.
        self._map_follow: MapFollow | None = None
        # The way home was due while an unfinished map setup needed the camera where
        # it is. The state is "idle" until then: not at the overview, but nothing
        # that holds back the patrol.
        self._home_owed = False
        # Counts the ways home with the map; whatever replaces one counts as well, so
        # that the end of an old one changes nothing.
        self._home_run = 0

        self._worker: threading.Thread | None = None
        if worker_enabled:
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="auto-ptz-worker",
                daemon=True,
            )
            self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=1.0)

    def handle_detections(
        self,
        *,
        frame_shape: tuple[int, ...],
        detections: list[dict[str, Any]],
        min_confidence: float = 0.0,
        received_monotonic: float | None = None,
    ) -> None:
        """Process a frame's detections and optionally move the camera.

        ``min_confidence`` filters out weak detections **before** anything
        else happens — phantom Bird boxes (leaves, shadows, low-confidence
        false positives between the detection floor and the save threshold)
        used to keep the cam endlessly chasing nothing because the tracker
        saw any class=bird, conf>floor entry as a target. Calling code
        passes the effective save-threshold so the tracker reacts to the
        same detections the gallery would persist.

        When all detections are below ``min_confidence`` the call falls
        through to ``handle_no_detection``: the cam halts the in-flight
        burst (follow-mode) and counts down to the overview return.
        """
        # External pause has the highest priority: when the in-UI empirical
        # probe wizard (or any future external owner) has the camera,
        # detection-driven moves must NOT fire. We do not even update
        # state here — paused means strictly invisible to the operator's
        # current task.
        with self._lock:
            if self._external_pause_reason:
                return

        # Lost-detection cooldown: handle_no_detection set a deadline
        # so the cam can actually reach the overview preset before the
        # next stray high-confidence false-positive yanks it back into
        # tracking. While the cooldown is active, ignore detections
        # entirely — no state mutation, no _last_seen_mono refresh.
        # The countdown to overview keeps ticking off the original
        # last_seen value, exactly as the operator's UI shows.
        now = self._clock()
        with self._lock:
            if self._lost_cooldown_until > 0 and now < self._lost_cooldown_until:
                return
            if self._lost_cooldown_until > 0 and now >= self._lost_cooldown_until:
                # Cooldown elapsed — clear it so future no-detect cycles
                # can re-arm fresh ones.
                self._lost_cooldown_until = 0.0

        camera = self._camera_provider()
        if not camera:
            self._set_idle("No enabled PTZ camera matches the active stream")
            return

        config = ptz_core.normalize_ptz_config(camera.get("ptz"))
        if not config.get("enabled"):
            self._set_idle("Auto PTZ disabled")
            return

        # While the camera is still flying to a freshly-issued preset,
        # the detector keeps seeing mid-flight frames that paint the
        # bird into arbitrary zones. Acting on them would chain-fire
        # counter-gotos. Refresh the lost-grace anchor so the bird is
        # not declared lost during the settle window, but otherwise
        # ignore the frame — the settle worker will flip us back to
        # "tracking" once wait_until_idle resolves.
        with self._lock:
            if self._state == "settling" and self._last_zone != "manual":
                self._last_seen_mono = self._clock()
                return

        # Phantom-detection guard: filter out weak detections BEFORE
        # picking a target. Leaves/shadows/low-confidence false positives
        # between the detection floor and the save threshold used to
        # keep the cam chasing nothing because the tracker treated any
        # bird-class detection as a target regardless of confidence.
        # The caller (detection_manager) passes the same effective
        # save-threshold the gallery uses so the cam reacts to exactly
        # the detections the operator would have persisted anyway.
        bird_dets = [
            d
            for d in detections
            if is_bird_od_class(str(d.get("class_name") or "bird"))
        ]
        bird_confidences = [float(d.get("confidence") or 0.0) for d in bird_dets]
        if bird_confidences:
            # Log every frame's bird confidences so we can correlate the
            # PTZ moves below with the actual detection strengths. Helps
            # debug "cam keeps moving even though no bird is visible"
            # reports: usually a false-positive at conf >= min_confidence.
            logger.info(
                "Auto PTZ frame conf=[%s] min=%.2f n_bird=%d",
                ", ".join(f"{c:.2f}" for c in sorted(bird_confidences, reverse=True)),
                min_confidence,
                len(bird_dets),
            )
        if min_confidence > 0.0:
            detections = [
                d
                for d in detections
                if float(d.get("confidence") or 0.0) >= min_confidence
            ]
            if not detections:
                self.handle_no_detection()
                return

        if self._map_follow is not None and config["follow_with_map"]:
            detections = self._without_ignored(
                frame_shape, detections, received_monotonic
            )
        target = self._select_target(frame_shape=frame_shape, detections=detections)
        if not target:
            # There was something, so nobody saw an empty spot.
            self.handle_no_detection(searched=False)
            return

        if self._followed_with_map(
            config=config,
            camera=camera,
            target=target,
            frame_shape=frame_shape,
            received_monotonic=received_monotonic,
        ):
            return

        self._record_target_observation(
            now=self._clock(), center=(target[0], target[1])
        )

        # Continuous pan/tilt + zoom keep
        # the bbox in the centre at the target size. No "zone" concept,
        # no acquire/settling state machine — every accepted detection
        # frame is a steering input gated only by deadband + cooldown.
        self._handle_detections_follow(
            config=config,
            camera=camera,
            target=target,
            frame_shape=frame_shape,
            detections=detections,
        )

    # ------------------------------------------------------------------
    # Following with the camera map (core/ptz_map_follow.py)
    # ------------------------------------------------------------------

    def use_map(self, map_follow: "MapFollow") -> None:
        self._map_follow = map_follow
        map_follow.on_end = self._map_follow_ended
        map_follow.allowed = self._map_follow_allowed

    def _map_follow_allowed(self) -> bool:
        if self.is_paused()[0]:
            return False
        camera = self._camera_provider()
        config = ptz_core.normalize_ptz_config((camera or {}).get("ptz"))
        return bool(config["enabled"] and config["follow_with_map"])

    def _without_ignored(
        self,
        frame_shape: tuple[int, ...],
        detections: list[dict[str, Any]],
        received_monotonic: float | None,
    ) -> list[dict[str, Any]]:
        """Drop empty boxes, and those at a spot that was followed for too long. While a
        bird is followed only the box nearest to its last one is left: the best score
        would jump between two birds that sit side by side."""
        from core.ptz_map_follow import Sighting

        map_follow = self._map_follow
        assert map_follow is not None
        received = self._clock() if received_monotonic is None else received_monotonic
        height, width = frame_shape[:2]
        usable: list[tuple[dict[str, Any], Sighting]] = []
        for detection in detections:
            try:
                x0, y0, x1, y1 = (float(detection[k]) for k in ("x1", "y1", "x2", "y2"))
            except (KeyError, TypeError, ValueError):
                continue
            box = (max(0.0, x0), max(0.0, y0), min(width, x1), min(height, y1))
            # The package refuses such a box.
            finite = all(map(math.isfinite, (x0, y0, x1, y1)))
            if not (finite and box[0] < box[2] and box[1] < box[3]):
                continue
            usable.append((detection, Sighting(box, frame_shape, received)))
        worth = map_follow.worth_following([sighting for _, sighting in usable])
        kept = [pair for pair, keep in zip(usable, worth, strict=True) if keep]
        birds = [
            pair
            for pair in kept
            if is_bird_od_class(str(pair[0].get("class_name") or "bird"))
        ]
        if len(birds) > 1:
            nearest = map_follow.nearest([sighting for _, sighting in birds])
            if nearest is not None:
                return [birds[nearest][0]]
        return [detection for detection, _ in kept]

    def _followed_with_map(
        self,
        *,
        config: dict[str, Any],
        camera: dict[str, Any],
        target: tuple[float, float, float, tuple[float, float, float, float]],
        frame_shape: tuple[int, ...],
        received_monotonic: float | None,
    ) -> bool:
        """Hand the bird to the camera map; False: follow it the usual way."""
        map_follow = self._map_follow
        if map_follow is None:
            return False
        if not config["follow_with_map"]:
            if not map_follow.running:
                return False
            map_follow.stop()  # switched off just now; it still drives home
            return True
        from core.ptz_map_follow import Sighting

        center_x, center_y, _confidence, bbox = target
        height, width = frame_shape[:2]
        x, y, box_width, box_height = bbox
        now = self._clock()
        state = map_follow.bird_seen(
            int(camera["id"]),
            Sighting(
                box=(
                    x * width,
                    y * height,
                    (x + box_width) * width,
                    (y + box_height) * height,
                ),
                frame_shape=frame_shape,
                received_monotonic=now
                if received_monotonic is None
                else received_monotonic,
            ),
            config,
        )
        if state is None:
            return False
        if state == "waiting":
            return True
        with self._lock:
            self._last_error = ""
            self._last_zone = "follow"
            self._last_preset = ""
            self._manual_view_until = 0.0
            if state == "returning":
                self._state = "returning"
                self._last_target_bbox = None
            else:
                self._state = "tracking"
                self._last_seen_mono = now
                self._last_target_center = (center_x, center_y)
                self._last_target_bbox = bbox
        return True

    def _map_follow_misses_bird(self) -> bool:
        """A frame without a bird while the camera map follows one."""
        map_follow = self._map_follow
        if map_follow is None:
            return False
        if not map_follow.running:
            return False
        map_follow.nothing_seen()
        returning = map_follow.returning
        with self._lock:
            if returning:
                self._state = "returning"
                self._last_target_bbox = None
            elif self._state == "tracking":
                self._state = "lost_grace"
        return True

    def _map_follow_ended(self, outcome: str, moved: bool) -> None:
        """Runs in the thread of the drive, after it gave the camera back."""
        at_home = outcome in ("home", "home_after_error")
        camera = self._camera_provider()
        config = ptz_core.normalize_ptz_config((camera or {}).get("ptz"))
        now = self._clock()
        with self._lock:
            if at_home:
                self._state = self._last_zone = "overview"
                self._last_target_bbox = None
                self._zoom_in_budget_used_sec = 0.0
                self._zoom_in_locked_until_overview = False
            # Else whoever took the camera over has set its own state already.
            elif self._last_zone == "follow":
                # Nobody brings the camera home now, so it returns to the overview
                # like after the arrows: some time after the last look at it.
                self._state = "lost_grace"
                self._last_zone = ""
                self._last_target_bbox = None
                self._last_seen_mono = now
                if outcome == "stopped":
                    self._manual_view_until = now + float(config["manual_view_sec"])
                if moved:
                    self._zoom_in_locked_until_overview = True
        if moved and not at_home and outcome != "stopped":
            # The map did not bring the camera home. If it tried, only the camera's
            # own preset is left.
            missed = outcome == "home_missed"
            self.return_to_overview(by_map=not missed or self._night_holds(camera))

    def _night_holds(self, camera: dict[str, Any] | None) -> bool:
        """The way home failed for want of light and is taken in the morning."""
        map_follow = self._map_follow
        return (
            map_follow is not None
            and camera is not None
            and map_follow.waits_for_light(int(camera["id"]))
        )

    @property
    def waits_for_light(self) -> bool:
        """A return is due and waits for the morning."""
        return self._map_follow is not None and self._map_follow.return_postponed

    def _is_switched_on(self) -> bool:
        camera = self._camera_provider()
        config = ptz_core.normalize_ptz_config((camera or {}).get("ptz"))
        return camera is not None and bool(config.get("enabled"))

    def _map_leads_home(self, config: dict[str, Any], camera_id: int) -> bool:
        """With the switch on the camera returns to the home view of the map: from
        there a bird is followed at once, and the preset may look anywhere."""
        map_follow = self._map_follow
        if map_follow is None or not self._returns_by_map(config, camera_id):
            return False
        return map_follow.can_go_home(camera_id)

    def _returns_by_map(self, config: dict[str, Any], camera_id: int) -> bool:
        """Also with the switch off, if the user chose a Home on the map."""
        map_follow = self._map_follow
        return map_follow is not None and (
            config["follow_with_map"] or map_follow.has_home(camera_id)
        )

    def _has_home(self, camera: dict[str, Any]) -> bool:
        map_follow = self._map_follow
        return map_follow is not None and map_follow.has_home(int(camera["id"]))

    def _go_home_by_map(self, camera_id: int, *, by_user: bool = False) -> None:
        map_follow = self._map_follow
        assert map_follow is not None
        with self._lock:
            self._home_run += 1
            run = self._home_run
            self._state = "returning"
            self._home_owed = False
            self._manual_view_until = 0.0
            self._last_preset = ""
            self._last_zone = "overview"
            self._last_target_bbox = None
            self._target_motion_samples.clear()
            self._reset_lost_search_locked()
        # The start of the app asks for a return also while Auto PTZ is off.
        was_on = self._is_switched_on()

        def wanted() -> bool:
            nonlocal was_on
            if run != self._home_run:
                return False
            if not map_follow.return_postponed:
                return True
            # Switched off since then: nothing may move in the morning.
            is_on = self._is_switched_on()
            if was_on and not is_on:
                return False
            was_on = is_on
            # While it waits for light a bird may be followed; losing that one asks anew.
            return self._state == "returning"

        map_follow.go_home(
            camera_id,
            wanted,
            lambda outcome, moved: self._map_home_ended(run, outcome, moved),
            by_user=by_user,
        )

    def _map_home_ended(self, run: int, outcome: str, moved: bool) -> None:
        camera = self._camera_provider()
        config = ptz_core.normalize_ptz_config((camera or {}).get("ptz"))
        now = self._clock()
        with self._lock:
            if run != self._home_run:
                return  # something newer moves the camera
            returning = self._state == "returning"
            if outcome in ("home", "patrol"):  # a patrol ends at home, too
                if returning:
                    self._state = "overview"
                self._zoom_in_budget_used_sec = 0.0
                self._zoom_in_locked_until_overview = False
                return
            if outcome == "let_go":
                if returning:
                    self._state = "idle"
                self._zoom_in_locked_until_overview = True
                return
            if outcome == "stopped":
                # As after a Stop while following: it returns some time later.
                if returning:
                    self._state = "lost_grace"
                    self._last_zone = ""
                    self._last_seen_mono = now
                    self._manual_view_until = now + float(config["manual_view_sec"])
                if moved:
                    self._zoom_in_locked_until_overview = True
                return
        logger.info("No way home with the camera map: %s", outcome)
        # Also with Auto PTZ off: the start of the app asks for it then.
        self.return_to_overview(allow_disabled=True, by_map=False)

    def _handle_detections_follow(
        self,
        *,
        config: dict[str, Any],
        camera: dict[str, Any],
        target: tuple[float, float, float, tuple[float, float, float, float]],
        frame_shape: tuple[int, ...],
        detections: list[dict[str, Any]],
    ) -> None:
        """Follow-mode dispatch: continuous pan/tilt + zoom keep the bbox
        centred at the target size. No presets, no acquire window — each
        accepted frame steers, gated only by deadband + cooldown.

        Requires the cam's empirical probe to report continuous_works.
        Continuous-zoom is gated separately: if declared and empirical OK,
        zoom corrections fire; otherwise pan/tilt only.
        """
        now = self._clock()
        center_x, center_y, confidence, bbox = target

        # Look up the winning detection's bbox area for the zoom signal.
        # Re-finding it here keeps _select_target's contract unchanged.
        area_pct = self._bbox_area_pct_for_target(
            frame_shape=frame_shape, detections=detections, center=(center_x, center_y)
        )

        with self._lock:
            self._last_seen_mono = now
            self._last_target_center = (center_x, center_y)
            self._last_target_bbox = bbox
            self._manual_view_until = 0.0
            self._state = "tracking"
            self._last_error = ""
            self._last_zone = "follow"
            self._last_preset = ""

        camera_id = int(camera["id"])
        cooldown_sec = int(config["command_cooldown_ms"]) / 1000.0
        with self._lock:
            if now - self._last_command_mono < cooldown_sec:
                return

        offset_x = center_x - 0.5
        offset_y = center_y - 0.5
        deadband = float(config["deadband"])
        max_speed = float(config["max_speed"])
        pan = 0.0
        tilt = 0.0
        pan_duration_ms = 0.0
        tilt_duration_ms = 0.0
        if abs(offset_x) > deadband:
            pan_duration_ms = (
                abs(offset_x) / float(config["follow_pan_rate_per_sec"]) * 1000.0
            )
        if abs(offset_y) > deadband:
            tilt_duration_ms = (
                abs(offset_y) / float(config["follow_tilt_rate_per_sec"]) * 1000.0
            )

        if pan_duration_ms > 0:
            pan = max_speed if offset_x > 0 else -max_speed
        if tilt_duration_ms > 0:
            tilt = -max_speed if offset_y > 0 else max_speed

        zoom = 0.0
        if pan == 0.0 and tilt == 0.0 and area_pct is not None:
            target_pct = float(config.get("follow_zoom_target_pct", 0.18))
            zoom_deadband = float(config.get("follow_zoom_deadband_pct", 0.05))
            zoom_speed = float(config.get("follow_zoom_speed", 0.3))
            delta = target_pct - area_pct
            if abs(delta) > zoom_deadband:
                # area too small (delta > 0) → zoom IN (positive zoom);
                # area too big (delta < 0) → zoom OUT (negative zoom).
                zoom = zoom_speed if delta > 0 else -zoom_speed

        # Near-focus lens guard. On cams without absolute zoom feedback
        # (GetStatus stub), the area-driven loop can drive the lens
        # past its near-focus distance for close subjects and produce
        # blurred frames. The operator declares the per-cam budget in
        # follow_zoom_max_burst_sec; once spent, further zoom-in is
        # suppressed. Zoom-out always passes — it's the direction that
        # *releases* the lens, and we want that available even after
        # the budget is exhausted. 0.0 disables the guard entirely.
        #
        # Additionally, if the operator took manual control (joystick
        # or non-overview goto) we lock zoom-in entirely until an
        # overview goto re-establishes a known wide-angle baseline.
        # The exact post-manual zoom position is unknown without
        # absolute feedback, so refusing to zoom is the only honest
        # option.
        if self._map_follow is not None and self._map_follow.waits_zoomed_in():
            # The zoom budget counts from the widest view, and this is not one.
            with self._lock:
                self._zoom_in_locked_until_overview = True
        budget_sec = float(config.get("follow_zoom_max_burst_sec", 0.0) or 0.0)
        if zoom > 0.0:
            with self._lock:
                if self._zoom_in_locked_until_overview:
                    zoom = 0.0
                elif budget_sec > 0.0 and self._zoom_in_budget_used_sec >= budget_sec:
                    zoom = 0.0

        if pan == 0.0 and tilt == 0.0 and zoom == 0.0:
            return

        if pan != 0.0 or tilt != 0.0:
            required_ms = max(pan_duration_ms, tilt_duration_ms)
            max_duration_ms = (
                int(config["follow_tilt_max_duration_ms"]) if tilt != 0.0 else 2000
            )
            duration_ms = max(100, min(max_duration_ms, int(round(required_ms))))
        else:
            duration_ms = int(config["follow_zoom_duration_ms"])

        with self._lock:
            self._last_command_mono = now
            if pan != 0.0 or tilt != 0.0:
                self._last_follow_direction = (pan, tilt)
                self._last_tracking_move_until = max(
                    self._last_tracking_move_until,
                    now + duration_ms / 1000.0,
                )
            if zoom > 0.0:
                # Charge the calibrated command duration against the guard.
                self._zoom_in_budget_used_sec += duration_ms / 1000.0

        self._enqueue(
            PtzCommand(
                action="move",
                camera_id=camera_id,
                pan=pan,
                tilt=tilt,
                zoom=zoom,
                duration_ms=duration_ms,
                use_manual_tuning=False,
            )
        )
        logger.debug(
            "Auto PTZ follow conf=%.3f center=(%.3f, %.3f) area=%s "
            "→ pan=%.2f tilt=%.2f zoom=%.2f",
            confidence,
            center_x,
            center_y,
            f"{area_pct:.3f}" if area_pct is not None else "n/a",
            pan,
            tilt,
            zoom,
        )

    def _bbox_area_pct_for_target(
        self,
        *,
        frame_shape: tuple[int, ...],
        detections: list[dict[str, Any]],
        center: tuple[float, float],
    ) -> float | None:
        """Find the bbox whose centre matches `center` (within 1px) and
        return its area as a fraction of the frame. Returns None when
        the bbox cannot be located — caller treats that as 'skip zoom'.
        """
        if not frame_shape or len(frame_shape) < 2:
            return None
        frame_h = max(1, int(frame_shape[0]))
        frame_w = max(1, int(frame_shape[1]))
        target_cx_px = center[0] * frame_w
        target_cy_px = center[1] * frame_h
        for det in detections:
            try:
                x1 = float(det["x1"])
                y1 = float(det["y1"])
                x2 = float(det["x2"])
                y2 = float(det["y2"])
            except (KeyError, TypeError, ValueError):
                continue
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            if abs(cx - target_cx_px) <= 1.5 and abs(cy - target_cy_px) <= 1.5:
                w = max(0.0, x2 - x1)
                h = max(0.0, y2 - y1)
                return (w * h) / float(frame_w * frame_h)
        return None

    def _record_target_observation(
        self, *, now: float, center: tuple[float, float]
    ) -> None:
        """Add one target position to the short-horizon motion estimator.

        A large spatial jump is treated as a different bird, and a detection
        after ``lost_grace`` starts a fresh trajectory. Both guards keep the
        open-loop reacquisition pulse from inheriting another target's motion.
        """
        with self._lock:
            if self._state == "lost_grace":
                self._target_motion_samples.clear()

            if self._target_motion_samples:
                previous_at, previous_x, previous_y = self._target_motion_samples[-1]
                elapsed = now - previous_at
                distance_sq = (center[0] - previous_x) ** 2 + (
                    center[1] - previous_y
                ) ** 2
                if (
                    elapsed > _TARGET_MOTION_MAX_GAP_SEC
                    or distance_sq > _TARGET_REASSOCIATION_MAX_DISTANCE**2
                ):
                    self._target_motion_samples.clear()
                elif elapsed <= 0:
                    self._target_motion_samples[-1] = (now, center[0], center[1])
                    self._reset_lost_search_locked()
                    return

            self._target_motion_samples.append((now, center[0], center[1]))
            self._reset_lost_search_locked()

    def _estimate_target_velocity_locked(
        self, *, now: float
    ) -> tuple[float, float] | None:
        """Least-squares velocity in normalised frame units per second."""
        samples = list(self._target_motion_samples)
        if len(samples) < 2 or now - samples[-1][0] > _TARGET_MOTION_MAX_GAP_SEC:
            return None

        mean_t = sum(sample[0] for sample in samples) / len(samples)
        variance_t = sum((sample[0] - mean_t) ** 2 for sample in samples)
        if variance_t <= 0.0025:  # less than roughly 50 ms of useful history
            return None

        mean_x = sum(sample[1] for sample in samples) / len(samples)
        mean_y = sum(sample[2] for sample in samples) / len(samples)
        velocity_x = (
            sum((sample[0] - mean_t) * (sample[1] - mean_x) for sample in samples)
            / variance_t
        )
        velocity_y = (
            sum((sample[0] - mean_t) * (sample[2] - mean_y) for sample in samples)
            / variance_t
        )
        # A target switch that slipped past the distance gate must not create
        # an extreme command. One frame-width per second is already a fast
        # bird for this deliberately short reacquisition horizon.
        return (
            max(-1.0, min(1.0, velocity_x)),
            max(-1.0, min(1.0, velocity_y)),
        )

    def _continue_lost_follow_search(
        self,
        *,
        camera_id: int,
        config: dict[str, Any],
        now: float,
    ) -> bool:
        """Continue a bounded trajectory search; return whether it is active."""
        command: PtzCommand | None = None
        with self._lock:
            if self._lost_search_started_mono <= 0:
                # A bbox trajectory sampled while our own PTZ command is still
                # moving mostly describes camera motion, not bird motion. In
                # that case continue the last steering direction instead of
                # extrapolating the camera-induced image displacement.
                last_sample_at = (
                    self._target_motion_samples[-1][0]
                    if self._target_motion_samples
                    else 0.0
                )
                camera_motion_contaminated = (
                    last_sample_at > 0
                    and last_sample_at <= self._last_tracking_move_until
                )
                velocity = (
                    None
                    if camera_motion_contaminated
                    else self._estimate_target_velocity_locked(now=now)
                )
                if velocity is None:
                    direction = self._last_follow_direction
                    if direction is None or not self._target_motion_samples:
                        return False
                    velocity = (
                        0.15
                        if direction[0] > 0
                        else -0.15
                        if direction[0] < 0
                        else 0.0,
                        -0.15
                        if direction[1] > 0
                        else 0.15
                        if direction[1] < 0
                        else 0.0,
                    )
                self._lost_search_started_mono = now
                self._lost_search_velocity = velocity

            elapsed_search = now - self._lost_search_started_mono
            hold_sec = float(config.get("follow_lost_hold_sec", 2.0))
            search_sec = float(config.get("follow_search_sec", 8.0))
            if elapsed_search < hold_sec:
                return True
            if elapsed_search >= search_sec:
                self._predicted_target_center = None
                return False

            zoom_out_ms = int(config.get("follow_search_zoom_out_ms", 250))
            zoom_out_at = max(hold_sec + 1.0, search_sec * 0.6)
            if (
                zoom_out_ms > 0
                and elapsed_search >= zoom_out_at
                and not self._lost_search_zoom_out_sent
            ):
                self._lost_search_zoom_out_sent = True
                command = PtzCommand(
                    action="move",
                    camera_id=camera_id,
                    zoom=-float(config.get("follow_zoom_speed", 0.3)),
                    duration_ms=zoom_out_ms,
                    use_manual_tuning=False,
                )
                self._last_command_mono = now

            cooldown_sec = max(
                _LOST_SEARCH_MIN_INTERVAL_SEC,
                int(config["command_cooldown_ms"]) / 1000.0,
            )
            if command is None and (
                self._lost_search_bursts >= _LOST_SEARCH_MAX_BURSTS
                or (
                    self._lost_search_last_command_mono > 0
                    and now - self._lost_search_last_command_mono < cooldown_sec
                )
            ):
                return True

            if command is None:
                last_at, last_x, last_y = self._target_motion_samples[-1]
                velocity_x, velocity_y = self._lost_search_velocity or (0.0, 0.0)
                horizon = max(0.0, now - last_at) + _LOST_SEARCH_PREDICT_AHEAD_SEC
                predicted_x = max(0.02, min(0.98, last_x + velocity_x * horizon))
                predicted_y = max(0.02, min(0.98, last_y + velocity_y * horizon))
                self._predicted_target_center = (predicted_x, predicted_y)

                offset_x = predicted_x - 0.5
                offset_y = predicted_y - 0.5
                max_speed = float(config["max_speed"])

                def search_speed(offset: float, *, invert: bool = False) -> float:
                    if abs(offset) <= _LOST_SEARCH_DEADBAND:
                        return 0.0
                    magnitude = min(
                        max_speed,
                        max(_LOST_SEARCH_MIN_COMMAND_SPEED, abs(offset) * max_speed),
                    )
                    direction = -1.0 if offset < 0 else 1.0
                    if invert:
                        direction *= -1.0
                    return direction * magnitude

                pan = search_speed(offset_x)
                tilt = search_speed(offset_y, invert=True)
                if pan == 0.0 and tilt == 0.0:
                    self._predicted_target_center = None
                    return False

                self._lost_search_bursts += 1
                self._lost_search_last_command_mono = now
                self._last_command_mono = now
                command = PtzCommand(
                    action="move",
                    camera_id=camera_id,
                    pan=pan,
                    tilt=tilt,
                    zoom=0.0,
                    duration_ms=int(config.get("follow_search_burst_ms", 400)),
                    use_manual_tuning=False,
                )

        assert command is not None
        self._enqueue(command)
        if command.zoom != 0.0:
            logger.info(
                "Auto PTZ lost-search zoom-out duration_ms=%d", command.duration_ms
            )
            return True
        predicted_center = self._predicted_target_center
        search_velocity = self._lost_search_velocity
        assert predicted_center is not None
        assert search_velocity is not None
        logger.info(
            "Auto PTZ predictive reacquisition burst=%d center=(%.3f, %.3f) "
            "velocity=(%.3f, %.3f) pan=%.3f tilt=%.3f",
            self._lost_search_bursts,
            predicted_center[0],
            predicted_center[1],
            search_velocity[0],
            search_velocity[1],
            command.pan,
            command.tilt,
        )
        return True

    def _stop_lost_follow_motion_once(self, *, camera_id: int) -> None:
        with self._lock:
            if self._lost_search_stop_sent:
                return
            self._lost_search_stop_sent = True
        self._enqueue(PtzCommand(action="stop", camera_id=camera_id))

    def _reset_lost_search_locked(self) -> None:
        self._lost_search_started_mono = 0.0
        self._lost_search_last_command_mono = 0.0
        self._lost_search_bursts = 0
        self._lost_search_stop_sent = False
        self._lost_search_zoom_out_sent = False
        self._lost_search_velocity = None
        self._predicted_target_center = None

    def handle_no_detection(self, *, searched: bool = True) -> None:
        """A frame without a bird to follow. ``searched``: the detector looked at it
        and found none; without motion it does not look."""
        with self._lock:
            # External pause owns the camera — no auto-return either.
            if self._external_pause_reason:
                return
        if searched and self._map_follow is not None:
            self._map_follow.saw_nothing()
        if self._map_follow_misses_bird():
            return
        with self._lock:
            home_owed = self._home_owed and self._state == "idle"
            if self._state not in {"tracking", "lost_grace"} and not home_owed:
                return
            was_tracking = self._state == "tracking"
            predictive_search_active = self._lost_search_started_mono > 0
            manual_view_active = self._manual_view_until > 0

        camera = self._camera_provider()
        if not camera:
            self._set_idle("No enabled PTZ camera matches the active stream")
            return

        config = ptz_core.normalize_ptz_config(camera.get("ptz"))
        if not config.get("enabled"):
            self._set_idle("Auto PTZ disabled")
            return

        now = self._clock()
        if not manual_view_active and (was_tracking or predictive_search_active):
            search_active = self._continue_lost_follow_search(
                camera_id=int(camera["id"]), config=config, now=now
            )
            if not search_active:
                self._stop_lost_follow_motion_once(camera_id=int(camera["id"]))

        with self._lock:
            if self._last_seen_mono <= 0:
                return
            # Manual goto sets _manual_view_until as an explicit deadline
            # (longer than lost_timeout_sec, starting after camera settle).
            # Detection-driven lost_grace falls back to last_seen + timeout.
            if self._manual_view_until > 0:
                deadline = self._manual_view_until
            else:
                deadline = max(
                    self._last_seen_mono,
                    self._last_tracking_move_until,
                ) + float(config["lost_timeout_sec"])
            if now < deadline:
                self._state = "lost_grace"
                return
            # Deadline reached — clear the manual override before firing.
            self._manual_view_until = 0.0

        map_follow = self._map_follow
        by_map = self._returns_by_map(config, int(camera["id"]))
        if by_map and map_follow and map_follow.setup_waits():
            # An unfinished map setup needs the camera where it is.
            self._update_status(state="idle")
            with self._lock:
                self._home_owed = True
                self._last_target_bbox = None
            return

        if self._map_leads_home(config, int(camera["id"])):
            self._go_home_by_map(int(camera["id"]))
            return

        overview = str(config.get("overview_preset") or "")
        if not overview:
            self._update_status(state="idle", error="Overview preset is not configured")
            return

        self._enqueue(
            PtzCommand(
                action="goto",
                camera_id=int(camera["id"]),
                preset_token=overview,
            )
        )
        # Arm a cooldown so the next few detection frames don't yank
        # the cam back into tracking before it reaches the overview.
        # Without this, persistent false-positives keep undoing every
        # return: handle_no_detection fires goto, next detection frame
        # ~2s later resets state to "tracking", cam never arrives.
        # Cooldown duration is lost_timeout_sec — same window the
        # operator already configured as "how long without a bird
        # before I give up." Reusing it keeps the model simple.
        lost_cd = float(config.get("lost_timeout_sec") or 6.0)
        with self._lock:
            self._state = "returning"
            self._home_owed = False
            self._last_preset = overview
            self._last_zone = "overview"
            # Returning to overview — no current target, drop the overlay box.
            self._last_target_bbox = None
            self._target_motion_samples.clear()
            self._reset_lost_search_locked()
            self._lost_cooldown_until = now + lost_cd
            # Overview is the one absolute reference point the lens has;
            # clearing the zoom-in budget here gives the next bird a
            # fresh budget without needing GetStatus feedback. Also
            # clears the manual-control lock so follow-mode can zoom
            # again now that we're definitively at a known position.
            self._zoom_in_budget_used_sec = 0.0
            self._zoom_in_locked_until_overview = False

    def notify_external_goto(self, preset_token: str) -> None:
        """Record a preset goto that was triggered outside this controller.

        Manual UI clicks bypass the controller's own goto path, leaving
        last_preset stale. Callers in the web layer pass the token here
        so the /ptz/auto/status response stays accurate for the UI.

        When auto-PTZ is enabled and the manual goto sent the camera to
        a non-overview preset, we kick off a background settle-then-park
        worker so the manual_view_sec countdown only starts after the
        camera has actually arrived.
        """
        if not preset_token:
            return

        camera = self._camera_provider()
        config = ptz_core.normalize_ptz_config((camera or {}).get("ptz"))
        overview = str(config.get("overview_preset") or "")
        auto_enabled = bool(config.get("enabled"))
        # Where the map leads home, the overview is a preset like any other.
        by_map = camera is not None and self._map_leads_home(config, int(camera["id"]))
        seeds_manual_grace = (
            auto_enabled
            and (by_map or (overview and preset_token != overview))
            and camera is not None
        )

        now = self._clock()
        with self._lock:
            self._home_run += 1
            self._home_owed = False
            self._last_preset = str(preset_token)
            self._last_zone = "manual"
            self._target_motion_samples.clear()
            self._reset_lost_search_locked()
            # Honor the command cooldown: a manual goto IS a command,
            # so subsequent detection-driven gotos must wait the same
            # cooldown_sec before they can fire. Without this, the
            # detection loop happily issues a counter-goto on the very
            # next frame while the camera is still flying — and because
            # the still-Home/wide-angle frame paints the bird in some
            # neighbouring zone, the camera lurches to that zone first
            # before lost_grace eventually returns it to overview.
            self._last_command_mono = now
            if seeds_manual_grace:
                # Park the controller in "settling" — countdown does not
                # start yet. The background settle-worker flips us to
                # lost_grace once the camera reports IDLE (or fallback).
                self._state = "settling"
                self._last_seen_mono = 0.0
                self._manual_view_until = 0.0
                # Operator sent the cam to a non-overview preset — each
                # preset has its own baked-in zoom level we cannot read
                # back. Lock follow-mode zoom-in until an overview goto
                # re-establishes the known wide-angle baseline.
                self._zoom_in_locked_until_overview = True
            else:
                # Manual goto to overview cancels any pending manual return.
                self._manual_view_until = 0.0
                # Overview is the wide-angle reference; fresh budget,
                # lock cleared.
                self._zoom_in_budget_used_sec = 0.0
                self._zoom_in_locked_until_overview = False

        if seeds_manual_grace:
            assert camera is not None
            cam_id = int(camera["id"])
            settle_max = float(config.get("settle_max_sec") or 8.0)
            view_sec = float(config.get("manual_view_sec") or 15.0)
            t = threading.Thread(
                target=self._settle_then_park_manual,
                name="auto-ptz-settle",
                args=(cam_id, settle_max, view_sec),
                daemon=True,
            )
            t.start()
            self._publish_movement_event(kind="preset", estimated_sec=settle_max)
        elif preset_token:
            self._publish_movement_event(
                kind="preset",
                estimated_sec=float(config.get("settle_max_sec") or 8.0),
            )

    @staticmethod
    def _publish_movement_event(kind: str, estimated_sec: float) -> None:
        """Push a PTZ movement start to the live event bus.

        Drives the LED ticker's signal-LED indicator (red/yellow/blue
        colored dot+bar in the status zone) so the operator notices a
        move within ~50 ms of it beginning. No text payload — the
        existing Auto-PTZ pill already handles textual status. Wrapped
        so a bus-side bug never breaks PTZ.
        """
        try:
            from utils.live_event_bus import get_bus

            get_bus().publish(
                {
                    "type": "ptz_move",
                    "ts": time.time(),
                    "kind": kind,
                    "estimated_sec": float(estimated_sec),
                }
            )
        except Exception:
            # Bus-side hiccup must never break PTZ — the doc-comment
            # promises this. Logged at debug for diagnosis without
            # spamming production logs.
            logger.debug("ptz_move event publish failed", exc_info=True)

    def notify_manual_drive(self) -> None:
        """Record a manual joystick move from the stream-page buttons.

        Unlike ``notify_external_goto``, manual drive uses
        ``continuous_move`` which auto-stops after ``duration_ms`` — no
        settle worker needed. The countdown is *refreshable*: every
        Heartbeat-frequency move call pushes the auto-return deadline
        back another ``manual_view_sec`` seconds. So the camera stays
        quiet while the operator is steering, and the deadline only
        starts ticking down after the operator releases the button.

        No-op when auto-PTZ is disabled or there is nowhere to return to: no
        overview preset, and no camera map that leads home.
        """
        camera = self._camera_provider()
        if not camera:
            return
        config = ptz_core.normalize_ptz_config(camera.get("ptz"))
        if not config.get("enabled"):
            return
        if not str(config.get("overview_preset") or "") and not self._map_leads_home(
            config, int(camera["id"])
        ):
            return

        now = self._clock()
        view_sec = float(config.get("manual_view_sec") or 15.0)
        # Edge-detect: only publish a ticker event on the *first* heartbeat
        # of a manual drive session, not every refresh. Without this guard
        # the bus would receive ~10 events/sec while a button is held.
        is_new_drive_session = False
        with self._lock:
            if self._last_zone != "manual_drive":
                is_new_drive_session = True
            # Manual drive overrides the lost-detection cooldown — the
            # operator's intent always wins. Without this, a recently
            # triggered auto-return would silently swallow the manual
            # joystick presses for several seconds.
            self._lost_cooldown_until = 0.0
            self._home_run += 1
            # Operator-controlled motion: zoom position is now unknown
            # without absolute feedback. Lock follow-mode zoom-in until
            # an overview goto re-establishes the wide-angle baseline.
            self._zoom_in_locked_until_overview = True
            # Refresh the deadline on every heartbeat. last_seen_mono is
            # set so handle_no_detection's fallback path (when manual_view
            # is not active) still has a sensible anchor if the manual
            # session ends without a clean release.
            self._last_seen_mono = now
            self._manual_view_until = now + view_sec
            # Seed _last_command_mono so the detection-driven cooldown
            # gate also applies after manual joystick drive — mirroring
            # the same race-protection commit 2e15f32 added for
            # notify_external_goto and return_to_overview. Without this,
            # mid-fly detection frames (still showing the pre-drive view)
            # paint the bird into a neighbouring zone, and the controller
            # fires a counter-goto with no cooldown gate.
            self._last_command_mono = now
            self._last_zone = "manual_drive"
            self._last_preset = ""  # no preset — operator is freely steering
            self._state = "lost_grace"
            self._target_motion_samples.clear()
            self._reset_lost_search_locked()

        if is_new_drive_session:
            self._publish_movement_event(kind="manual", estimated_sec=view_sec)

    # ------------------------------------------------------------------
    # External-pause API
    #
    # The in-UI empirical probe wizard takes exclusive control of the
    # camera while the operator walks through move tests. While
    # paused, handle_detections and handle_no_detection are no-ops so
    # the controller cannot fight the wizard's commands.
    #
    # The pause is *cooperative* — anyone calling pause_for_external
    # must guarantee resume_from_external is called in a finally-block,
    # or the user is locked out of auto-PTZ until app restart.
    # ------------------------------------------------------------------

    def pause_for_external(self, reason: str) -> bool:
        """Acquire exclusive external control of the camera.

        Returns True if the pause was newly acquired, False if the SAME
        reason already holds the pause (idempotent re-pause from the
        same owner is a no-op success).

        Raises ``RuntimeError`` when a DIFFERENT reason is already
        holding the pause — refusing a second owner is the safety
        guarantee: two probes against the same controller would race,
        and one resume would silently release the other's lock.

        ``reason`` is a short human-readable label surfaced to the UI
        ("empirical probe", "firmware update", etc) so the Stream-page
        banner can explain what's holding the camera.
        """
        reason_str = str(reason or "external").strip() or "external"
        with self._lock:
            current = self._external_pause_reason
            if current and current != reason_str:
                raise RuntimeError(
                    f"AutoPtzController already paused by {current!r}; "
                    f"refusing to overwrite with {reason_str!r}"
                )
            was_paused = bool(current)
            self._external_pause_reason = reason_str
            if not was_paused:
                self._target_motion_samples.clear()
                self._reset_lost_search_locked()
        if not was_paused:
            logger.info("AutoPtzController paused (reason=%s)", reason_str)
            if self._map_follow is not None:
                self._map_follow.let_go()
        return not was_paused

    def resume_from_external(self) -> bool:
        """Release the external-pause lock.

        Returns True if the controller was paused (and is now resumed),
        False if it wasn't paused (no-op). Safe to call from finally
        blocks regardless of pause state.
        """
        with self._lock:
            was_paused = bool(self._external_pause_reason)
            self._external_pause_reason = ""
        if was_paused:
            logger.info("AutoPtzController resumed from external pause")
        return was_paused

    def is_paused(self) -> tuple[bool, str]:
        """Return (paused, reason). Used by status endpoint + UI banner."""
        with self._lock:
            reason = self._external_pause_reason
        return (bool(reason), reason)

    def _settle_then_park_manual(
        self, camera_id: int, settle_max_sec: float, view_sec: float
    ) -> None:
        """Wait for the camera to finish moving, then arm the auto-return."""
        try:
            client = ptz_core._client_for_camera(camera_id)
            arrived = False
            try:
                arrived = client.wait_until_idle(max_wait_sec=settle_max_sec)
            except Exception as exc:
                logger.debug("wait_until_idle failed, using fallback: %s", exc)
            if not arrived:
                # Fixed-time fallback for cameras that do not expose MoveStatus.
                time.sleep(5.0)
        except Exception as exc:
            logger.warning("Manual settle worker error: %s", exc)
            time.sleep(5.0)

        # Arm the manual-view deadline so handle_no_detection returns
        # after view_sec instead of the (shorter) lost_timeout_sec.
        with self._lock:
            if self._state != "settling":
                # Another action superseded us; do nothing.
                return
            now = self._clock()
            self._last_seen_mono = now
            self._manual_view_until = now + float(view_sec)
            self._state = "lost_grace"

    def return_to_overview(
        self,
        *,
        allow_disabled: bool = False,
        by_user: bool = False,
        by_map: bool = True,
    ) -> bool:
        """To the home view of the camera map if birds are followed with it, else to
        the overview preset. ``by_map=False``: the map has just failed."""
        # allow_disabled=True is the boot-time "hardware reset" path: even
        # when the operator has Auto-Tracking switched off, we still want
        # the lens parked at the configured overview preset after every
        # app.service restart. The home button works then as well. Tracking-loop
        # callers leave the default.
        camera = self._camera_provider()
        if not camera and (allow_disabled or by_user):
            try:
                camera = ptz_core.find_any_ptz_camera()
            except Exception:
                camera = None
            # Switched off, "Return Overview" does nothing unless a Home is chosen.
            if camera and not allow_disabled and not self._has_home(camera):
                camera = None
        if not camera:
            self._set_idle("No enabled PTZ camera matches the active stream")
            return False

        config = ptz_core.normalize_ptz_config(camera.get("ptz"))
        if by_map and self._map_leads_home(config, int(camera["id"])):
            if by_user and self._map_follow is not None:
                self._map_follow.let_go()
            self._go_home_by_map(int(camera["id"]), by_user=by_user)
            return True
        overview = str(config.get("overview_preset") or "")
        if not overview:
            self._update_status(state="idle", error="Overview preset is not configured")
            return False

        if by_user and self._map_follow is not None:
            self._map_follow.let_go()
        self._enqueue(
            PtzCommand(
                action="goto",
                camera_id=int(camera["id"]),
                preset_token=overview,
                owner=ptz_owner.Owner.USER if by_user else ptz_owner.Owner.FOLLOW,
            )
        )
        now = self._clock()
        with self._lock:
            self._home_run += 1
            self._state = "returning"
            self._home_owed = False
            self._last_preset = overview
            self._last_zone = "overview"
            # Returning to overview — no current target, drop the overlay box.
            self._last_target_bbox = None
            self._target_motion_samples.clear()
            self._reset_lost_search_locked()
            # Same race-protection as notify_external_goto: an active
            # return-to-overview is a command, so block detection-driven
            # gotos for the cooldown window while the camera is flying
            # back. Otherwise a freshly-detected bird in a wide-angle
            # frame can hijack the return mid-fly.
            self._last_command_mono = now
            self._zoom_in_budget_used_sec = 0.0
            self._zoom_in_locked_until_overview = False
        return True

    def status(self) -> dict[str, Any]:
        # Fall back to any PTZ-capable camera (even with auto disabled) so
        # the UI can still expose a toggle to turn auto-return back on.
        camera = self._camera_provider()
        if camera is None:
            try:
                camera = ptz_core.find_any_ptz_camera()
            except Exception:
                camera = None
        with self._lock:
            state = self._state
            last_seen = self._last_seen_mono
            last_tracking_move_until = self._last_tracking_move_until
            lost_search_started = self._lost_search_started_mono
            manual_until = self._manual_view_until
            external_pause = self._external_pause_reason
            status = {
                "state": state,
                "last_error": self._last_error,
                "last_zone": self._last_zone,
                "last_preset": self._last_preset,
                "last_target_center": self._last_target_center,
                # Normalised (x, y, w, h) bbox of the current target for the
                # live tracking overlay; None when there is no target.
                "last_bbox": self._last_target_bbox,
                "predicted_target_center": self._predicted_target_center,
                "prediction_active": bool(
                    state == "lost_grace"
                    and self._predicted_target_center is not None
                    and lost_search_started > 0
                    and self._clock() - lost_search_started < _LOST_SEARCH_WINDOW_SEC
                ),
                # Surfaced for the Stream-page banner: when set, the UI
                # shows "Auto-PTZ paused — <reason>" so it's clear why
                # detections aren't triggering moves.
                "external_pause_reason": external_pause,
            }
        if camera:
            config = ptz_core.normalize_ptz_config(camera.get("ptz"))
            # The home button goes there instead of to the overview preset.
            status["home_on_map"] = (
                self._map_follow is not None
                and self._map_follow.has_home(int(camera["id"]))
            )
            status["prediction_active"] = bool(
                state == "lost_grace"
                and status["predicted_target_center"] is not None
                and lost_search_started > 0
                and self._clock() - lost_search_started
                < float(config.get("follow_search_sec", 8.0))
            )
            configured_enabled = bool(config.get("enabled"))
            seconds_until_return: float | None = None
            if configured_enabled:
                if state == "settling":
                    # Camera still flying to the target; countdown not armed yet.
                    seconds_until_return = None
                elif manual_until > 0:
                    remaining = manual_until - self._clock()
                    seconds_until_return = max(0.0, round(remaining, 1))
                elif state in {"tracking", "lost_grace"} and last_seen > 0:
                    elapsed = self._clock() - max(last_seen, last_tracking_move_until)
                    remaining = float(config["lost_timeout_sec"]) - elapsed
                    seconds_until_return = max(0.0, round(remaining, 1))
            status.update(
                {
                    # `configured_enabled` is the persisted operator intent
                    # (cameras.yaml). `enabled` is kept as an alias so older
                    # API consumers keep working; new code should read
                    # `configured_enabled` to make the meaning explicit.
                    "configured_enabled": configured_enabled,
                    "enabled": configured_enabled,
                    "camera_id": int(camera["id"]),
                    "camera_name": camera.get(
                        "name", f"Camera {int(camera['id']) + 1}"
                    ),
                    "lost_timeout_sec": float(config["lost_timeout_sec"]),
                    "manual_view_sec": float(config.get("manual_view_sec") or 15.0),
                    "seconds_until_return": seconds_until_return,
                }
            )
        else:
            status.update(
                {
                    "configured_enabled": False,
                    "enabled": False,
                    "camera_id": None,
                    "camera_name": "",
                    "lost_timeout_sec": None,
                    "manual_view_sec": None,
                    "seconds_until_return": None,
                }
            )
        return status

    def _select_target(
        self,
        *,
        frame_shape: tuple[int, ...],
        detections: list[dict[str, Any]],
    ) -> tuple[float, float, float, tuple[float, float, float, float]] | None:
        if not frame_shape or len(frame_shape) < 2:
            return None
        frame_h = max(1, int(frame_shape[0]))
        frame_w = max(1, int(frame_shape[1]))

        best: tuple[float, float, float, tuple[float, float, float, float]] | None = (
            None
        )
        best_score = -1.0
        for det in detections:
            od_class = str(det.get("class_name") or "bird")
            if not is_bird_od_class(od_class):
                continue

            try:
                x1 = float(det["x1"])
                y1 = float(det["y1"])
                x2 = float(det["x2"])
                y2 = float(det["y2"])
                confidence = float(det.get("confidence") or 0.0)
            except (KeyError, TypeError, ValueError):
                continue

            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            score = confidence + (area / float(frame_w * frame_h))
            if score <= best_score:
                continue
            center_x = max(0.0, min(1.0, ((x1 + x2) / 2.0) / frame_w))
            center_y = max(0.0, min(1.0, ((y1 + y2) / 2.0) / frame_h))
            # Normalised bbox (x, y, w, h) of the winning detection, clamped
            # to 0..1 so the overlay is resolution-independent. Threaded
            # alongside center/confidence; presentation-only.
            nx = max(0.0, min(1.0, x1 / frame_w))
            ny = max(0.0, min(1.0, y1 / frame_h))
            nw = max(0.0, min(1.0, (x2 - x1) / frame_w))
            nh = max(0.0, min(1.0, (y2 - y1) / frame_h))
            best = (center_x, center_y, confidence, (nx, ny, nw, nh))
            best_score = score
        return best

    def _enqueue(self, command: PtzCommand) -> None:
        if not self._worker_enabled:
            # Worker-less path (tests, in-process callers). Mirror the
            # worker's exception semantics so rollback behaviour is
            # uniform: if the runner raises, undo the optimistic state
            # commit via the same CAS check as _worker_loop.
            try:
                self._command_runner(command)
            except Exception as exc:
                logger.error("Auto PTZ command failed: %s", exc)
                self._on_command_failed(command, exc)
            return
        try:
            self._queue.put_nowait(command)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                # Race: queue drained between Full and get_nowait. The
                # next put_nowait below will succeed regardless, so
                # silently absorbing the Empty is the correct policy.
                pass
            self._queue.put_nowait(command)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                command = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            self._run_with_retry(command)

    def _run_with_retry(self, command: PtzCommand) -> None:
        """Execute a command, retrying transient goto failures.

        Goto-only: move/stop are time-critical operator inputs and must
        never be replayed (an out-of-date move replay would jerk the
        camera against the operator's current heading).

        Retry exits early when:
        * the command succeeds (most retries land on attempt 2)
        * the stop event fires (worker shutdown — no point retrying)
        * a fresher command is already waiting on the queue (the new
          goto supersedes the in-flight one; replaying would waste
          camera bandwidth on a stale target)
        """
        retries = _GOTO_RETRY_ATTEMPTS if command.action == "goto" else 0
        for attempt in range(retries + 1):
            try:
                self._command_runner(command)
                if attempt > 0:
                    logger.info(
                        "Auto PTZ goto accepted on retry attempt=%d preset=%s arrival_verified=false",
                        attempt + 1,
                        command.preset_token,
                    )
                return
            except ptz_owner.LeaseRefused as exc:
                # Someone else has the camera: normal, and a replay would be stale.
                logger.info("Auto PTZ command skipped: %s", exc)
                self._on_command_failed(command, exc)
                return
            except Exception as exc:
                if attempt >= retries:
                    logger.error(
                        "Auto PTZ command failed after %d attempt(s): %s",
                        attempt + 1,
                        exc,
                    )
                    self._on_command_failed(command, exc)
                    return
                logger.warning(
                    "Auto PTZ goto attempt=%d failed (will retry): %s",
                    attempt + 1,
                    exc,
                )
                if self._stop_event.wait(timeout=_GOTO_RETRY_BACKOFF_SEC):
                    return  # shutdown during backoff — drop the command
                if not self._queue.empty():
                    logger.info(
                        "Auto PTZ goto attempt=%d superseded by newer queued "
                        "command; abandoning retry for preset=%s",
                        attempt + 1,
                        command.preset_token,
                    )
                    self._on_command_failed(command, exc)
                    return

    def _on_command_failed(self, command: PtzCommand, exc: Exception) -> None:
        """Record the failure and undo the optimistic state commit.

        For a `goto` whose ONVIF call was rejected (cheap camera says
        "Preset token does not exist", network drop, transient SOAP
        fault), the controller had already set `_last_preset` /
        `_last_zone` to the intended target so the cooldown gate would
        see the in-flight command. With the goto refused, that
        committed state lies: the camera never moved. Roll it back so
        the next `snapshot_for_image_persistence()` reflects what the
        camera is actually showing, not what we hoped it would show.

        CAS check: only restore if `_last_preset` still equals the
        token we just failed on. A newer enqueue (manual click,
        next-frame detection) may have already overwritten the state
        — that newer attempt may yet succeed, and clobbering it would
        re-introduce the same lie in reverse.
        """
        with self._lock:
            self._last_error = str(exc)
            if (
                command.action == "goto"
                and command.preset_token
                and self._last_preset == command.preset_token
            ):
                self._last_preset = command.rollback_preset
                self._last_zone = command.rollback_zone

    def _run_command(self, command: PtzCommand) -> None:
        with ptz_owner.acting_as(command.owner):
            if command.action == "goto":
                ptz_core.goto_preset(command.camera_id, command.preset_token)
            elif command.action == "move":
                self._run_move_with_burst(command)
            elif command.action == "stop":
                ptz_core.stop(command.camera_id)

    def _run_move_with_burst(self, command: PtzCommand) -> None:
        """Issue an optionally manual-tuned move N times back-to-back.

        Same purpose as the joystick's frontend burst (see stream.html):
        cheap PTZ cams that ignore ContinuousMove velocity step a fixed
        firmware-internal distance per call. Calibrated auto-follow commands
        opt out because their duration already represents the required move.

        Burst counts come from the per-camera ptz config. The "axis" of
        a move is determined by which fields are non-zero: a pure-zoom
        command (zoom!=0, pan==tilt==0) uses manual_zoom_burst; anything
        else uses manual_pan_tilt_burst.

        Between calls the worker sleeps BURST_SPACING_SEC so the
        backend's ContinuousMove + sleep + Stop sequence on call K is
        complete before call K+1 starts — otherwise call K+1's stop
        races call K's start and the visible motion is lost.

        Abort path: if a new command lands on the worker queue mid-
        burst (stop, return-to-overview, fresher move), we bail out
        early. The new command's enqueue means the old burst's tail
        is stale by definition.
        """
        burst = self._burst_for_command(command)
        # Apply the per-call duration multiplier *after* burst lookup
        # so the operator can combine: 3 bursts × 2× duration =
        # 3 × 600 ms ContinuousMove calls per follow correction. Read
        # from the same per-cam config as burst.
        effective_duration_ms = self._effective_duration_ms(command)
        if burst <= 1:
            ptz_core.continuous_move(
                command.camera_id,
                pan=command.pan,
                tilt=command.tilt,
                zoom=command.zoom,
                duration_ms=effective_duration_ms,
            )
            return

        # Spacing must be ≥ duration_ms so each call's Stop completes
        # before the next ContinuousMove starts. The +20 ms is a small
        # safety margin for ONVIF round-trip jitter on cheap cams.
        # Uses effective_duration (post-multiplier) so a 2× duration
        # also waits 2× between bursts.
        spacing_sec = max(0.05, (effective_duration_ms + 20) / 1000.0)

        for i in range(burst):
            ptz_core.continuous_move(
                command.camera_id,
                pan=command.pan,
                tilt=command.tilt,
                zoom=command.zoom,
                duration_ms=effective_duration_ms,
            )
            if i == burst - 1:
                break
            # Sleep BUT honour shutdown: bail if the worker is shutting
            # down. Do NOT bail on a non-empty queue — the detection
            # loop enqueues a new follow-correction every ~250 ms, so
            # any active burst would always see queue.empty() == False
            # after call 1 and abort there. The result would be a
            # silent regression to burst=1, which is exactly what showed up
            # in practice. A fresher `stop` or
            # `goto overview` IS allowed to preempt — see the peek
            # below — but a fresher `move` just means "do another
            # burst next" and should not amputate the current one.
            if self._stop_event.wait(timeout=spacing_sec):
                return
            if self._worker_enabled and self._next_command_supersedes_burst():
                return

    def _next_command_supersedes_burst(self) -> bool:
        """True iff the next queued command is `stop` or `goto`.

        Peeks without consuming. The Queue.maxsize=1 invariant means
        at most one command is waiting, so an internal-list peek is
        safe (no race with a second producer because the detection
        loop is the only writer and we hold the worker thread).
        """
        try:
            with self._queue.mutex:
                if not self._queue.queue:
                    return False
                next_cmd = self._queue.queue[0]
        except Exception:
            return False
        return getattr(next_cmd, "action", None) in ("stop", "goto")

    def _burst_for_command(self, command: PtzCommand) -> int:
        """Pick the right per-axis burst count for this move command.

        Pure-zoom (zoom != 0, pan == tilt == 0) → manual_zoom_burst.
        Everything else (pan/tilt with or without zoom) → manual_pan_tilt_burst.
        """
        if not command.use_manual_tuning:
            return 1
        try:
            config = ptz_core.get_ptz_config(command.camera_id) or {}
        except Exception:
            return 1
        is_pure_zoom = (
            abs(command.zoom) > 0.001
            and abs(command.pan) < 0.001
            and abs(command.tilt) < 0.001
        )
        key = "manual_zoom_burst" if is_pure_zoom else "manual_pan_tilt_burst"
        try:
            value = int(config.get(key, 1))
        except (TypeError, ValueError):
            return 1
        return max(1, min(6, value))

    def _effective_duration_ms(self, command: PtzCommand) -> int:
        """Apply the per-cam manual_move_duration_multiplier.

        Default 1.0 = command.duration_ms unchanged. Clamped to
        [0.5, 5.0] via normalize_ptz_config, so the effective
        duration is in [duration_ms/2, duration_ms*5]. The
        underlying PtzClient.continuous_move further clamps to
        [50, 2000] ms before issuing the ONVIF call, so a 5×
        multiplier on a 250 ms base saturates at 1250 ms — well
        within the client cap.
        """
        if not command.use_manual_tuning:
            return command.duration_ms
        try:
            config = ptz_core.get_ptz_config(command.camera_id) or {}
            mult = float(config.get("manual_move_duration_multiplier", 1.0))
        except (TypeError, ValueError, Exception):
            mult = 1.0
        return max(1, int(round(command.duration_ms * mult)))

    def _set_idle(self, error: str = "") -> None:
        if self._map_follow is not None:
            self._map_follow.stop()
        with self._lock:
            self._state = "idle"
            self._home_owed = False
            self._last_error = error
            # No current target in idle — drop the overlay box.
            self._last_target_bbox = None
            self._target_motion_samples.clear()
            self._reset_lost_search_locked()

    def _update_status(
        self,
        *,
        state: PtzState,
        error: str = "",
        target_center: tuple[float, float] | None = None,
    ) -> None:
        with self._lock:
            self._state = state
            self._home_owed = False
            self._last_error = error
            if target_center is not None:
                self._last_target_center = target_center
            if state == "idle":
                self._target_motion_samples.clear()
                self._reset_lost_search_locked()

    def snapshot_for_image_persistence(self) -> dict[str, Any]:
        """Return the PTZ context to record on a captured frame.

        Frame-level (not detection-level): every detection in the same
        frame shares this state. Reads under `_lock`. Returns column-
        ready keys for `insert_image`. v2 absolute-coordinate slots
        stay None until `GetStatus` is wired in.

        State mapping:
          tracking / settling / lost_grace → 'preset'
              (historical DB value for a PTZ-driven close-up frame)
          overview / returning → 'overview'
              (camera is at, or flying to, the overview preset;
              the frame is wide-view)
          idle → 'none'
              (auto-PTZ off or no active camera; we cannot claim the
              camera is at overview because the operator may have left
              it on a manual preset — we just don't know)
        """
        with self._lock:
            state = self._state
            last_preset = self._last_preset
            last_zone = self._last_zone

        # last_zone discriminates between auto-tracking lost_grace and
        # manual-drive lost_grace at the same state value — both keep
        # the camera physically close to the subject, but only the
        # auto case is "preset-targeted" in the literal sense.
        if last_zone == "manual_drive":
            origin = "manual_drive"
        elif state in ("tracking", "settling", "lost_grace"):
            origin = "preset"
        elif state in ("overview", "returning"):
            origin = "overview"
        else:
            origin = "none"

        camera = self._camera_provider()
        camera_id = int(camera["id"]) if camera and "id" in camera else None

        return {
            "ptz_origin": origin,
            "ptz_preset_token": last_preset or None,
            "ptz_zone": last_zone or None,
            "ptz_state": state,
            "ptz_camera_id": camera_id,
            "ptz_pan": None,
            "ptz_tilt": None,
            "ptz_zoom": None,
            "ptz_position_at": None,
        }


def empty_ptz_snapshot() -> dict[str, Any]:
    """PTZ snapshot to record when no controller is available.

    Same key set as `AutoPtzController.snapshot_for_image_persistence`
    so callers can hand the dict straight to `insert_image` without a
    None-check on every key.
    """
    return {
        "ptz_origin": None,
        "ptz_preset_token": None,
        "ptz_zone": None,
        "ptz_state": None,
        "ptz_camera_id": None,
        "ptz_pan": None,
        "ptz_tilt": None,
        "ptz_zoom": None,
        "ptz_position_at": None,
    }
