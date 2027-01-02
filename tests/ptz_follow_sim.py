"""A bird, a detector and a simulated camera, for following with and without a map.

The bird has a direction in the simulated world, so its box follows from where the
camera truly looks. The detector is as late and as unreliable as a real one. Both
ways of following run through the real controller; one virtual clock moves the
camera, the bird, the detector and WatchMyBirds.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.ptz_core import normalize_ptz_config
from core.ptz_tracking_core import AutoPtzController, PtzCommand
from tests.ptz_map_sim import SimLink, sim_camera
from tests.test_ptz_map_contract import Station

TICK = 0.05
WIDTH, HEIGHT = 800, 448
CAMERA = 0


@dataclass(frozen=True)
class Detector:
    """Times in seconds; the defaults are a Raspberry Pi with an RTSP stream."""

    interval: float = 1.0
    analysis: float = 0.4
    stream_delay: float = 0.5
    misses: float = 0.1  # share of frames in which the bird is not found
    jitter: float = 0.01  # of the frame, per edge
    false_alarms: tuple[float, ...] = ()  # when a leaf looks like a bird


class LiveLink(SimLink):
    """Lets the rest of the world go on while the camera moves or the package waits."""

    def __init__(self, camera: Any, on_tick: Callable[[], None]) -> None:
        super().__init__(camera)
        self._on_tick = on_tick

    def sleep(self, seconds: float) -> None:
        while seconds > 0:  # also a tiny rest: who waits for a moment must get there
            self.camera.clock.sleep(min(TICK, seconds))
            seconds -= TICK
            self._on_tick()

    def continuous_move(self, *, duration_ms: int, **velocity: float) -> None:
        self.start_continuous(**{"pan": 0.0, "tilt": 0.0, "zoom": 0.0, **velocity})
        self.log[-1] = "user start"
        self.sleep(duration_ms / 1000)
        self.stop()


class UsualWorker:
    """The worker thread of the usual following: one command at a time, one waiting."""

    def __init__(self, camera: Any, home: tuple[float, float]) -> None:
        self.camera = camera
        self.home = home
        self.waiting: PtzCommand | None = None
        self.stop_at: float | None = None
        self.busy_until = 0.0
        self.commands: list[tuple[float, PtzCommand]] = []

    def put(self, command: PtzCommand) -> None:
        self.waiting = command

    def tick(self) -> None:
        now = self.camera.clock.now()
        if self.stop_at is not None and now >= self.stop_at:
            self.camera.stop_motion(None, self.stop_at)
            self.stop_at = None
        if self.waiting is None or now < self.busy_until or self.stop_at is not None:
            return
        command, self.waiting = self.waiting, None
        self.commands.append((now, command))
        if command.action == "stop":
            self.camera.stop_motion(None, now)
        elif command.action == "move":
            speed = max(abs(command.pan), abs(command.tilt), abs(command.zoom))
            self.camera.start_motion(
                now, command.pan, command.tilt, command.zoom, speed
            )
            self.stop_at = now + command.duration_ms / 1000
        else:
            self.busy_until = self._drive_home(now)

    def _drive_home(self, now: float) -> float:
        """A preset that works as it should: exact, and in one go."""
        from image_guided_ptz.drivers.simulated import _Segment

        params = self.camera.params
        pan, tilt, zoom = self.camera.motor_pose()
        ways = (
            (self.home[0] - pan, params.pan_speed_dps),
            (self.home[1] - tilt, params.tilt_speed_dps),
            (-math.log(zoom), params.zoom_rate),
        )
        longest = 0.0
        for axis, (way, speed) in enumerate(ways):
            velocity = [0.0, 0.0, 0.0]
            velocity[axis] = math.copysign(speed, way)
            seconds = abs(way) / speed
            self.camera.segments.append(_Segment(now, now + seconds, tuple(velocity)))
            longest = max(longest, seconds)
        return now + longest + 0.1


@dataclass(frozen=True)
class Bird:
    where: Callable[[float], tuple[float, float] | None]  # None: not there
    radius_deg: float = 2.0


@dataclass(frozen=True)
class Look:
    """What was true at one moment."""

    t: float
    bird: bool
    offset: tuple[float, float] | None  # of the bird from the centre; None: outside
    area: float | None
    pose: tuple[float, float, float]


class FollowStation(Station):
    """The real controller and map; :class:`UsualWorker` stands in for the worker
    thread of the usual following, because a thread would not keep to the clock."""

    def __init__(
        self,
        base: Path,
        setup: Path,
        *,
        seed: int = 5,
        with_map: bool = True,
        detector: Detector | None = None,
        config: dict[str, Any] | None = None,
        watch: bool = True,
        **camera: Any,
    ) -> None:
        super().__init__(base, seed)
        self.camera = sim_camera(seed, **camera)
        self.link = LiveLink(self.camera, self.tick)
        self.map._camera_link = self.link.camera_link
        self.map._following = self.is_following
        self.live = True
        self.detector = detector or Detector()
        self.rng = np.random.default_rng(seed)
        self.bird: Bird | None = None
        self.looks: list[Look] = []
        self.pending: list[tuple[float, float]] = []  # result at, picture received at
        self.next_frame = 0.0
        self.next_watch = 0.0
        self.watch = watch  # the map's watcher runs as in the app
        self.false_alarms = list(self.detector.false_alarms)
        self.storage.update_ptz_config(
            CAMERA,
            normalize_ptz_config(
                {
                    "enabled": True,
                    "overview_preset": "1",
                    "follow_with_map": with_map,
                    **(config or {}),
                }
            ),
        )
        pan, tilt, _zoom = self.camera.true_pose()
        self.worker = UsualWorker(self.camera, (pan, tilt))
        self.follower = AutoPtzController(
            camera_provider=self.active_camera,
            command_runner=self.worker.put,
            clock=lambda: self.now,
            worker_enabled=False,
        )
        self.follower.use_map(self.map.follow)
        self.offer(setup)
        self.map.use_setup(CAMERA, "garden")

    now = property(lambda self: self.camera.clock.now(), lambda self, _value: None)

    def is_following(self) -> bool:
        """As ``DetectionManager`` tells the statistics."""
        if self.map.follow.running:
            return True
        state = self.follower.snapshot_for_image_persistence()
        return state["ptz_origin"] == "preset"

    @property
    def driver(self) -> Any:
        return self.map._map.driver

    # --------------------------------------------------------------- the world
    def box_at(self, t: float) -> tuple[float, float, float, float] | None:
        """The bird's box in the picture of that moment; None: not in the picture."""
        from image_guided_ptz import geometry

        bird = self.bird  # a test may take it away while a drive is going on
        where = bird.where(t) if bird else None
        if where is None:
            return None
        pan, tilt, zoom = self.camera.pose_at(t)
        # The detector gets a larger picture of the same view than the package.
        params = self.camera.params
        focal = params.focal_wide * zoom * WIDTH / params.width
        centre = geometry.direction_to_pixel(
            geometry.direction(*where), (pan, tilt), focal, WIDTH, HEIGHT
        )
        if centre is None or not (0 < centre[0] < WIDTH and 0 < centre[1] < HEIGHT):
            return None
        half = math.tan(math.radians(bird.radius_deg)) * focal
        x, y = centre
        return x - half, y - half, x + half, y + half

    def tick(self) -> None:
        now = self.now
        self.worker.tick()
        self._look(now)
        if now >= self.next_frame:
            self.next_frame = now + self.detector.interval
            self.pending.append((now + self.detector.analysis, now))
        if self.pending and now >= self.pending[0][0]:
            self._detect(self.pending.pop(0)[1])

    def _look(self, now: float) -> None:
        bird = self.bird
        there = bool(bird and bird.where(now))
        box = self.box_at(now) if there else None
        offset = area = None
        if box is not None:
            offset = (
                (box[0] + box[2]) / 2 / WIDTH - 0.5,
                (box[1] + box[3]) / 2 / HEIGHT - 0.5,
            )
            area = (box[2] - box[0]) * (box[3] - box[1]) / (WIDTH * HEIGHT)
        self.looks.append(Look(now, there, offset, area, self.camera.true_pose()))

    def _detect(self, received: float) -> None:
        found = []
        box = self.box_at(received - self.detector.stream_delay)
        if box is not None and self.rng.random() >= self.detector.misses:
            noise = self.rng.normal(0, self.detector.jitter, 4) * WIDTH
            found.append((*(np.asarray(box) + noise), 0.8))
        if self.false_alarms and received >= self.false_alarms[0]:
            self.false_alarms.pop(0)
            x, y = self.rng.uniform(0.1, 0.8, 2) * (WIDTH, HEIGHT)
            found.append((x, y, x + 50, y + 40, 0.7))
        if not found:
            self.follower.handle_no_detection()
            return
        self.follower.handle_detections(
            frame_shape=(HEIGHT, WIDTH, 3),
            detections=[
                {
                    "class_name": "bird",
                    "x1": max(0.0, x0),
                    "y1": max(0.0, y0),
                    "x2": min(WIDTH, x1),
                    "y2": min(HEIGHT, y1),
                    "confidence": confidence,
                }
                for x0, y0, x1, y1, confidence in found
            ],
            min_confidence=0.5,
            received_monotonic=received,
        )

    # -------------------------------------------------------------- let it run
    def pass_time(
        self, seconds: float, until: Callable[[], bool] = lambda: False
    ) -> bool:
        """Let time go by; a drive moves the clock itself. True: ``until`` happened."""
        end = self.now + seconds
        while self.now < end and not until():
            while self.map.follow._starting:
                time.sleep(0.001)
            if self.driver.active:
                self.driver.wait(0.002)
                continue
            if self.watch and self.now >= self.next_watch:
                self.next_watch = self.now + 1.0
                self.map.run_once()
            self.link.sleep(TICK)
        return until()
