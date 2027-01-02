"""A simulated PTZ camera with a finished setup, for the camera-map tests.

Built from the package's public simulator, so the tests know the true direction
of the camera. The camera's virtual clock makes long drives instant.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2

PAN_HALF_SPAN = 40
TILT_SPAN = 20


def sim_params(seed: int = 5, **overrides: Any) -> Any:
    from image_guided_ptz.drivers.simulated import real_like_params

    settings = {"tilt_limits": (-45.0, 0.0), "start_tilt": -8.0, **overrides}
    return real_like_params(seed=seed, **settings)


def sim_camera(seed: int = 5, *, world: Any = None, **overrides: Any) -> Any:
    from image_guided_ptz.clock import VirtualClock
    from image_guided_ptz.drivers.simulated import SimCamera

    return SimCamera(sim_params(seed, **overrides), VirtualClock(), world)


def sim_rig(camera: Any) -> Any:
    from image_guided_ptz.drivers.simulated import (
        SimulatedDriver,
        SimulatedFrameSource,
    )
    from image_guided_ptz.stages.common import Rig

    return Rig(
        SimulatedDriver(camera, max_pulse_ms=2000),
        SimulatedFrameSource(camera),
        camera.clock,
        "sim",
        camera,
    )


class SimPresets:
    """The presets of the simulated camera, as ``ptz_core.PresetAccess`` offers them.

    By default like many real cameras: every slot is listed, an empty one is accepted
    and moves nothing, and Stop is accepted and ignored while a preset drive goes on.
    """

    def __init__(
        self,
        link: SimLink,
        *,
        maximum: int = 255,
        stores_up_to: int = 255,
        obeys_stop: bool = False,
        lists_all: bool = True,
        slowness: float = 1.0,
        error: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.link = link
        self.count = maximum
        self.stores_up_to = stores_up_to
        self.obeys_stop = obeys_stop
        self.lists_all = lists_all
        self.slowness = slowness
        self.error = error  # pan and tilt, at every arrival
        self.refuses = False  # every GotoPreset
        self.ignores = False  # accepted, and nothing moves
        self.locked: set[str] = set()  # refused although a view is stored there
        self.pause = 0.0  # between turning and zooming
        # The user's overview preset, named in the settings.
        self.stored: dict[str, tuple[float, float, float]] = {"1": (0.0, -20.0, 1.0)}
        self.kept = ["1"]
        self.gotos: list[str] = []
        self.saves: list[str] = []
        self.segments: list[Any] = []

    def maximum(self) -> int:
        return self.count

    def reserved(self) -> list[str]:
        return self.kept

    def tokens(self) -> list[str]:
        if self.lists_all:
            return [str(n) for n in range(1, self.count + 1)]
        return list(self.stored)

    def save(self, _name: str, token: str) -> str:
        self._reach()
        self.saves.append(token)
        if int(token) <= self.stores_up_to:
            self.stored[token] = self.link.camera.motor_pose()
        return token

    def goto(self, token: str) -> None:
        from zeep.exceptions import Fault

        self._reach()
        self.gotos.append(token)
        self.link.log.append(f"preset {token}")
        if self.refuses or token in self.locked:
            raise Fault("preset token does not exist", code="s:Sender")
        if not self.ignores and token in self.stored:
            self._drive(self.stored[token])

    def _reach(self) -> None:
        if self.link.offline:
            raise ConnectionError("camera offline")

    def _drive(self, goal: tuple[float, float, float]) -> None:
        from image_guided_ptz.drivers.simulated import _Segment

        camera, params = self.link.camera, self.link.camera.params
        self.end()
        now = camera.clock.now() + params.start_delay_s
        pan, tilt, zoom = camera.motor_pose()
        ways = (
            (goal[0] + self.error[0] - pan, params.pan_speed_dps),
            (goal[1] + self.error[1] - tilt, params.tilt_speed_dps),
            (math.log(goal[2] / zoom), params.zoom_rate),
        )
        for axis, (way, speed) in enumerate(ways):
            velocity = [0.0, 0.0, 0.0]
            velocity[axis] = math.copysign(speed / self.slowness, way)
            seconds = abs(way) / speed * self.slowness
            if axis == 2 and self.pause:
                now = max(part.t_off for part in self.segments) + self.pause
            segment = _Segment(now, now + seconds, tuple(velocity))
            self.segments.append(segment)
            camera.segments.append(segment)

    @property
    def driving(self) -> bool:
        now = self.link.camera.clock.now()
        return any(part.t_off > max(now, part.t_on) for part in self.segments)

    def end(self) -> None:
        now = self.link.camera.clock.now()
        self.link.camera.advance_to(now)
        for segment in self.segments:
            segment.t_off = min(segment.t_off, max(now, segment.t_on))
        self.segments = []

    def before_move(self, zoom: float) -> list[Any]:
        """A zoom pulse ends all of a drive; pan or tilt leave its zoom going on."""
        now = self.link.camera.clock.now()
        going_on = [] if zoom else [s for s in self.segments if s.v[2]]
        left = [(s.t_on, s.t_off, s.v) for s in going_on if s.t_off > now]
        self.end()
        return left

    def go_on(self, left: list[Any]) -> None:
        from image_guided_ptz.drivers.simulated import _Segment

        for part in left:
            self.segments.append(_Segment(*part))
            self.link.camera.segments.append(self.segments[-1])


class SimLink:
    """The simulated camera behind the interface of a real one's connection.

    ``log`` holds what reached the motor. ``on_sleep(moving)`` lets a test act in
    the middle of a pulse or between two pulses.
    """

    def __init__(self, camera: Any) -> None:
        self.camera = camera
        self.log: list[str] = []
        self.moving = False
        self.offline = False
        self.lost_stops = 0
        self.on_sleep: Any = None
        self.presets: SimPresets | None = None

    # the package's client
    def start_continuous(
        self, *, pan: float, tilt: float, zoom: float, timeout_s: float | None = None
    ) -> None:
        if self.offline:
            raise ConnectionError("camera offline")
        half_trip = self.camera.params.rtt_s / 2
        now = self.camera.clock.now()
        speed = max(abs(pan), abs(tilt), abs(zoom))
        left = [] if self.presets is None else self.presets.before_move(zoom)
        self.camera.start_motion(now + half_trip, pan, tilt, zoom, speed)
        if self.presets is not None:
            self.presets.go_on(left)
        self.camera.clock.sleep(2 * half_trip)
        self.log.append("start")
        self.moving = True

    def stop(self, **_axes: bool) -> None:
        if self.offline:
            raise ConnectionError("camera offline")
        if self.lost_stops:
            self.lost_stops -= 1
            raise ConnectionError("stop lost")
        half_trip = self.camera.params.rtt_s / 2
        if self.presets is not None and self.presets.obeys_stop:
            self.presets.end()
        self.camera.stop_motion(None, self.camera.clock.now() + half_trip)
        self.camera.clock.sleep(2 * half_trip)
        self.log.append("stop")
        self.moving = False

    # the arrows' client
    def goto_preset(self, *, preset_token: str, **_speed: Any) -> None:
        assert self.presets is not None
        self.presets.goto(preset_token)

    def continuous_move(self, *, duration_ms: int, **velocity: float) -> None:
        self.start_continuous(**{"pan": 0.0, "tilt": 0.0, "zoom": 0.0, **velocity})
        self.log[-1] = "user start"
        self.camera.clock.sleep(duration_ms / 1000)
        self.stop()

    # the clock
    def now(self) -> float:
        return self.camera.clock.now()

    def sleep(self, seconds: float) -> None:
        if self.on_sleep is not None:
            self.on_sleep(self.moving)
        self.camera.clock.sleep(seconds)

    def camera_link(self, _camera_id: int, _width: int) -> Any:
        from image_guided_ptz.drivers.simulated import SimulatedFrameSource

        from core.ptz_map_rig import CameraLink

        return CameraLink(self, SimulatedFrameSource(self.camera), self, self.presets)


def true_model(params: Any, *, zoom_timing: bool = False) -> Any:
    """Calibration as a perfect setup would have measured it.

    ``zoom_timing``: also how long the zoom runs on after Stop. Following needs it.
    It is not the default because package 0.3.0 then saves one place of the drive
    tests with the camera at its end stop.
    """
    from image_guided_ptz.motion_model import AXIS_KEYS, AxisFit, MotionModel

    model = MotionModel.prior(
        params.width, params.height, hfov_deg=params.hfov_wide_deg
    )
    for key in AXIS_KEYS:
        axis = "pan" if key.startswith("pan") else "tilt"
        model.axes[key] = AxisFit(
            speed_dps=getattr(params, f"{axis}_speed_dps"),
            dead_time_s=params.start_delay_s - params.coast_s,
            overhead_s=params.rtt_s,
            backlash_deg=getattr(params, f"backlash_{axis}_deg"),
        )
    if zoom_timing:
        model.zoom.dead_time_s = params.start_delay_s - params.coast_s
        model.zoom.overhead_s = params.rtt_s
    if params.pan_zoom_speed_table:
        slower = {
            "pan": params.pan_zoom_speed_table,
            "tilt": params.tilt_zoom_speed_table,
        }
        model.speed_scale_axis = {
            axis: [list(row) for row in table] for axis, table in slower.items()
        }
        jump = [
            [zoom, params.zoom_pulse_intercept_deg]
            for zoom, _factor in params.pan_zoom_speed_table
            if zoom >= params.zoom_intercept_min_zoom
        ]
        model.intercept_axis = {"pan": jump, "tilt": jump}
    model.tilt_offset_deg = params.start_tilt
    model.source = "simulator truth"
    return model


def build_setup(
    folder: Path,
    seed: int = 5,
    *,
    world: Any = None,
    zoom_timing: bool = False,
    home: tuple[float, float] | None = None,
    **overrides: Any,
) -> Path:
    """Write map, calibration and home view of a simulated scene to ``folder``.

    ``home``: where its home view looks, if not where the camera stands at the start.
    """
    from image_guided_ptz.stages.mapping import run_mapping

    camera = sim_camera(seed, world=world, **overrides)
    model = true_model(camera.params, zoom_timing=zoom_timing)
    folder.mkdir(parents=True)
    run_mapping(
        sim_rig(camera),
        model=model,
        out=folder.with_name(f"{folder.name}_report"),
        map_dir=folder / "map",
        pan_half_span_deg=PAN_HALF_SPAN,
        tilt_span_deg=TILT_SPAN,
    )
    model.save(folder / "calibration.yaml")
    # Where the camera stood at the start, as in a real setup. The nearest picture of
    # the map is up to 5 degrees away, another distance with every PTZ_TEST_SEED.
    if home is None:
        home = sim_camera(seed, world=world, **overrides).true_pose()[:2]
    (folder / "views").mkdir()
    cv2.imwrite(str(folder / "views" / "home.jpg"), render(camera, *home))
    view = {
        "reference": "views/home.jpg",
        "wide_pose": list(home),
        "start_zoom": 1.0,
        "map_dir": "map",
    }
    (folder / "home.json").write_text(
        json.dumps({"views": {"home": view}, "default": "home"})
    )
    # The first test of a file builds the shared map. Without this it would go on with
    # other chance than when the map is there already: alone another run than in a series.
    testing = sys.modules.get("image_guided_ptz.testing")
    if testing is not None:
        testing.restart()
    return folder


def render(camera: Any, pan: float, tilt: float, zoom: float = 1.0) -> Any:
    """What the camera shows in that direction, with its usual pixel noise."""
    return camera.world.render(pan, tilt, zoom)
