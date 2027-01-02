"""What is checked before a map is made: a camera that cannot do it, a login that
is wrong or a plain wall should be reported at once, not after half an hour.

Apart from zooming out nothing here moves the camera. Whether it really turns, and in which direction, is
tested by the first step of the setup itself.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from core.ptz_map_position import FrameSample
from core.ptz_map_rig import CameraLink, scale_to_width

logger = logging.getLogger(__name__)

# The package gives up below a mean of 25. A setup takes about an hour, so it needs
# some light in reserve; an overcast day gives 80 and more, dusk 40 to 60.
START_BRIGHTNESS = 60.0
# Night pictures of infrared cameras have no colour at all; grey weather still has.
NO_COLOUR = 1.0
# Features the package wants in a picture it can recognise again.
MIN_FEATURES = 60
# The map is made from still pictures and used with the stream. 5 % of a common lens
# (60 degrees) are 3 degrees: beyond that every shown position would be wrong.
SAME_SHIFT = 0.05
SAME_SCALE = 0.05
# Mean difference of two pictures of a resting camera: noise, no change of the view.
SAME_PICTURE = 2.0
TRIES = 3
RETRY_SECONDS = 2.0


class CheckFailed(Exception):
    """``code`` maps to a text on the page."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def brightness(frame: np.ndarray) -> float:
    return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())


def without_colour(frame: np.ndarray) -> bool:
    channels = frame.astype(np.int16)
    return float((channels.max(axis=2) - channels.min(axis=2)).mean()) < NO_COLOUR


def check_stream(sample: FrameSample | None, *, night_allowed: bool = False) -> None:
    if sample is None:
        raise CheckFailed("no_picture")
    if brightness(sample.frame) < START_BRIGHTNESS:
        raise CheckFailed("dark")
    if not night_allowed and without_colour(sample.frame):
        raise CheckFailed("night_view")


def check_camera(
    ask: Callable[[], dict[str, Any]],
    zoom_out: Callable[[], None],
    connect: Callable[[], CameraLink],
    stream: Callable[[], FrameSample | None],
) -> np.ndarray:
    """Login, abilities and still picture at the widest view; returns the picture.

    ``ask`` returns what the camera says about its abilities.
    """
    answer = _check_abilities(ask)
    if not answer["nodes"] or answer["declared"].get("continuous_zoom", True):
        zoom_out()
    picture = _still_picture(connect)
    sample = stream()
    if sample is None:
        raise CheckFailed("no_picture")
    _check_same_view(scale_to_width(sample.frame, picture.shape[1]), picture)
    return picture


def _still_picture(connect: Callable[[], CameraLink]) -> np.ndarray:
    """One slow answer must not be told as "this camera has no still pictures"."""
    for attempt in range(1, TRIES + 1):
        try:
            link = connect()
            try:
                return link.frames.read().image
            finally:
                link.frames.close()
        except Exception as exc:  # noqa: BLE001 - it answered to the question before
            logger.info("Camera map check: no still picture (%s)", type(exc).__name__)
            if attempt == TRIES:
                raise CheckFailed("no_snapshot") from exc
            time.sleep(RETRY_SECONDS)
    raise AssertionError("unreachable")


def _check_abilities(ask: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    for attempt in range(1, TRIES + 1):
        try:
            answer = ask()
            break
        except Exception as exc:
            logger.info("Camera map check: no connection (%s)", type(exc).__name__)
            problem = _connection_problem(exc)
            if problem != "no_answer" or attempt == TRIES:
                raise CheckFailed(problem) from exc
            time.sleep(RETRY_SECONDS)
    # Many cameras answer this wrongly or not at all; only a clear "no" counts.
    if answer["nodes"] and not answer["declared"]["continuous_pan_tilt"]:
        raise CheckFailed("cannot_turn")
    return answer


def _connection_problem(exc: BaseException) -> str:
    """Judged by type and code only; a camera's message may hold anything."""
    chain: list[BaseException] = []
    seen: BaseException | None = exc
    while seen is not None and seen not in chain:
        chain.append(seen)
        seen = seen.__cause__ or seen.__context__
    codes = " ".join(
        str(part)
        for e in chain
        for part in (
            getattr(e, "code", ""),
            getattr(e, "status_code", ""),
            *(getattr(e, "subcodes", None) or ()),
        )
    ).lower()
    if any(word in codes for word in ("notauthorized", "failedauthentication", "401")):
        return "login"
    names = {type(e).__name__ for e in chain}
    if any(isinstance(e, OSError) for e in chain) or re.search(r"\b50[0234]\b", codes):
        return "no_answer"
    if "ONVIFError" not in names:
        return "no_answer"
    # A camera that knows ONVIF names no service that turns it, or refuses it with a
    # fault that has a code. Anything else, a web page for example, is not ONVIF.
    known = all(getattr(e, "code", None) for e in chain if type(e).__name__ == "Fault")
    return "cannot_turn" if known and names <= {"ONVIFError", "Fault"} else "not_onvif"


def _check_same_view(stream: np.ndarray, picture: np.ndarray) -> None:
    from image_guided_ptz.vision.align import FeatureAligner

    aligner = FeatureAligner()
    if len(aligner.extract(picture)) < MIN_FEATURES:
        raise CheckFailed("plain_view")
    found = aligner.align(picture, stream)
    if not found.success:
        raise CheckFailed("other_view")
    shift = max(abs(found.pixel_dx), abs(found.pixel_dy)) / picture.shape[1]
    if shift > SAME_SHIFT or abs(found.scale - 1.0) > SAME_SCALE:
        raise CheckFailed("other_view")


def same_view(reference: Path, picture: np.ndarray) -> bool:
    """The package's own rule for "the camera is back at its start view"."""
    from image_guided_ptz.stages.setup import check_start_at_home

    frames = SimpleNamespace(read=lambda: SimpleNamespace(image=picture))
    return bool(check_start_at_home(SimpleNamespace(frames=frames), reference)["ok"])


def zoom_change(before: np.ndarray, now: np.ndarray) -> float | None:
    """How much larger things became; None if the pictures do not match."""
    from image_guided_ptz.vision.align import FeatureAligner

    if float(cv2.absdiff(before, now).mean()) < SAME_PICTURE:
        return 1.0
    found = FeatureAligner().align(before, now)
    return float(found.scale) if found.success and found.scale else None
