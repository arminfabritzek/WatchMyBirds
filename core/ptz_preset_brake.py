"""Ends a preset drive on cameras that ignore Stop during one.

Some cameras accept ONVIF Stop while they drive to a preset and go on to the preset.
A short zoom pulse with its own Stop ends such a drive; a pan or tilt pulse does not
end its zoom part. So as long as a preset drive may be going on, a Stop is followed
by that pulse. On a camera that obeys Stop the pulse changes nothing worth seeing.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)

_clock = time.monotonic

# How long a preset drive may last that nobody watches in the picture. A slow camera
# (15 degrees per second) needs 12 s for half a turn, and up to 2 s to start and stop.
UNWATCHED_SEC = 15.0
# The shortest move all our clients can send.
PULSE_MS = 50
# Outwards: at the widest view, where most presets end, it does nothing.
PULSE_ZOOM = -0.5

# The camera map says each second that it sees the picture; after this it does not.
WATCHED_SEC = 5.0

# camera -> when its preset drive began, and when it is over at the latest
_drives: dict[int, tuple[float, float]] = {}
_watched: dict[int, float] = {}  # camera -> when the map saw a picture last
_lock = threading.Lock()


def begun(camera_id: int, limit_sec: float = UNWATCHED_SEC) -> None:
    """A preset is about to be asked for. Say so before: the answer may get lost."""
    now = _clock()
    with _lock:
        _drives[int(camera_id)] = now, now + limit_sec


def over(camera_id: int, stood_sec: float | None = None) -> None:
    """The camera stands: a Stop is only a Stop again. ``stood_sec``: for how long; a
    drive that began since then is not over."""
    with _lock:
        drive = _drives.get(int(camera_id))
        if drive and (stood_sec is None or _clock() - drive[0] >= stood_sec):
            del _drives[int(camera_id)]


def note_watched(camera_id: int) -> None:
    """The map sees the picture, and will say when the camera stands."""
    with _lock:
        _watched[int(camera_id)] = _clock()


def watched(camera_id: int) -> bool:
    with _lock:
        seen = _watched.get(int(camera_id))
    return seen is not None and _clock() - seen < WATCHED_SEC


def running(camera_id: int) -> bool:
    with _lock:
        drive = _drives.get(int(camera_id))
    return drive is not None and _clock() < drive[1]


def stop(
    camera_id: int, send_stop: Callable[[], None], pulse_zoom: Callable[[], None]
) -> None:
    """Send Stop, and end a preset drive that may be going on.

    ``pulse_zoom`` starts the pulse, waits and may send its Stop; one more follows in
    any case: a camera may accept the pulse and refuse its Stop. Raises only if a Stop
    was lost. The caller holds the command lock."""
    send_stop()
    if not running(camera_id):
        return
    try:
        pulse_zoom()
    except Exception as exc:  # noqa: BLE001 - no zoom, or its answer got lost
        logger.info("Preset drive: no zoom pulse (%s)", type(exc).__name__)
    send_stop()
    over(camera_id)


def reset_for_tests() -> None:
    with _lock:
        _drives.clear()
        _watched.clear()
