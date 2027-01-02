"""Everything ``image-guided-ptz`` gets from WatchMyBirds: folder, frames, driver.

The package is optional. It is imported on first use only, so a station without
it (or with a broken install) starts normally and simply has no camera map.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.ptz_map_drive import (
    Grip,
    LeasedClient,
    LeasedClock,
    LeasedFrames,
    has_fast_drive,
    measure_now,
)

logger = logging.getLogger(__name__)

HOME_ENV = "IMAGE_GUIDED_PTZ_HOME"


Measure = Callable[..., dict[str, Any]]


class MapUnavailable(RuntimeError):
    """The package is missing or cannot be loaded."""


def load_package(work_dir: Path) -> Any:
    """Import the package's API; its session logs go to ``work_dir``.

    The package reads the folder once, at its first import, and would otherwise
    write next to its installed files.
    """
    os.environ.setdefault(HOME_ENV, str(work_dir))
    try:
        return importlib.import_module("image_guided_ptz.api")
    except Exception as exc:  # noqa: BLE001 - a broken optional package must not stop WMB
        raise MapUnavailable(type(exc).__name__) from exc


def scale_to_width(frame: np.ndarray, width: int) -> np.ndarray:
    if frame.shape[1] == width:
        return frame
    height = round(frame.shape[0] * width / frame.shape[1])
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


class NoMotionDriver:
    """Driver of the measuring controller: it can never move the camera."""

    name = "watchmybirds-read-only"

    @property
    def capabilities(self) -> Any:
        from image_guided_ptz.drivers.base import Capabilities

        return Capabilities(
            variable_speed=False,
            position_feedback=False,
            absolute_move=False,
            zoom=False,
        )

    def pulse(self, *_args: Any, **_kwargs: Any) -> Any:
        raise PermissionError("measuring must not move the camera")

    def stop(self) -> None:
        """Nothing runs, so there is nothing to stop."""

    def get_position(self) -> tuple[float, float, float]:
        raise PermissionError("the camera reports no position")

    def goto_position(self, *_args: Any, **_kwargs: Any) -> None:
        raise PermissionError("measuring must not move the camera")

    def close(self) -> None:
        """No connection is held."""


class HandedFrame:
    """Frame source that returns the WatchMyBirds frame it was last given."""

    name = "watchmybirds-stream"

    def __init__(self) -> None:
        self._image: np.ndarray | None = None
        self._seq = 0

    def hand(self, frame: np.ndarray) -> None:
        self._image = frame
        self._seq += 1

    def read(self) -> Any:
        from image_guided_ptz.frames.base import Frame

        if self._image is None:
            raise RuntimeError("no frame was handed over")
        now = time.monotonic()
        return Frame(self._image, now, now, self._seq, self.name)

    def close(self) -> None:
        self._image = None


def open_measuring_controller(api: Any, setup_dir: Path) -> tuple[Any, Measure]:
    """A second controller on the same setup that only looks.

    Returns the controller and ``measure(frame, near)``, the package's own
    localization of that one frame. ``near`` (pan, tilt) is where to look first;
    the whole map takes about 15 times longer. Keeping it apart from the driving controller means a
    measurement never holds the camera.
    """
    from image_guided_ptz.clock import RealClock
    from image_guided_ptz.stages.common import Rig

    frames = HandedFrame()
    rig = Rig(NoMotionDriver(), frames, RealClock(), "watchmybirds")
    controller = api.PlaceController(setup_dir, rig=rig)
    width = int(controller.runner.m.width)

    def measure(
        frame: np.ndarray,
        near: tuple[float, float] | None = None,
        near_only: bool = False,
    ) -> dict[str, Any]:
        frames.hand(scale_to_width(frame, width))
        hint: dict[str, Any] = {}
        if near and has_fast_drive(controller):
            hint = {"near": near, "near_only": near_only}
        return measure_now(controller, **hint)

    return controller, measure


@dataclass(frozen=True)
class CameraLink:
    """A camera as the package needs it; tests put a simulated one here."""

    client: Any  # start_continuous(), stop()
    frames: Any  # the package's FrameSource
    clock: Any | None = None  # None: real time
    presets: Any | None = None  # as ``ptz_core.PresetAccess``; None: not used


def connect_camera(camera_id: int, width: int) -> CameraLink:
    """Own connection of the package's kind.

    While driving, the package reads snapshots instead of the stream: its timing
    was calibrated with them during setup.
    """
    from image_guided_ptz.drivers.onvif_client import PtzClient
    from image_guided_ptz.frames.snapshot import SnapshotSource
    from image_guided_ptz.stages.common import ResizingSource

    from core.ptz_core import PresetAccess, command_lock, connection_settings

    login = connection_settings(camera_id)
    host, user, password = login["ip"], login["username"], login["password"]
    client = PtzClient(host, login["port"], user, password, login["profile_index"])
    with command_lock(camera_id):
        uri = client.get_snapshot_uri()
    frames = SnapshotSource(uri, host, user, password)
    return CameraLink(
        client, ResizingSource(frames, width), presets=PresetAccess(camera_id)
    )


def read_rig_options(setup_dir: Path) -> dict[str, Any]:
    """Directions and speed the setup was made with, if it says so."""
    try:
        data = json.loads((setup_dir / "rig.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        logger.warning("rig.json of the camera map is not readable; ignored")
        return {}
    options: dict[str, Any] = {
        key: bool(data[key])
        for key in ("invert_pan", "invert_tilt", "invert_zoom", "send_timeout")
        if key in data
    }
    if "speed" in data:
        options["speed"] = float(data["speed"])
    return options


def open_driving_controller(
    api: Any,
    setup_dir: Path,
    grip: Grip,
    link: CameraLink,
    request_lock: Callable[[], AbstractContextManager[Any]],
    loaded_map: Any | None = None,
    camera_id: int = 0,
) -> Any:
    from image_guided_ptz.config import CameraSettings
    from image_guided_ptz.drivers.onvif_driver import OnvifDriver
    from image_guided_ptz.stages.common import Rig

    clock = LeasedClock(grip, link.clock)
    options = read_rig_options(setup_dir)
    driver = OnvifDriver(
        # The connection is injected; the driver itself needs no address.
        CameraSettings(host="", onvif_port=0, user="", password=""),
        clock=clock,
        max_pulse_ms=2000,
        client=LeasedClient(
            link.client,
            grip,
            request_lock,
            options.get("invert_zoom", False),
            camera_id=camera_id,
            presets=link.presets,
            pause=clock.sleep,
        ),
        **options,
    )
    frames = LeasedFrames(link.frames, grip)
    controller = api.PlaceController(
        setup_dir, rig=Rig(driver, frames, clock, "watchmybirds")
    )
    if loaded_map is not None:
        # The map keeps every picture it was asked for, 200 MB and more. Both
        # controllers only read it, so one copy is enough.
        controller.runner.m = loaded_map
    return controller
