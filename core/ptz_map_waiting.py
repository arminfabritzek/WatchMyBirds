"""Home: the view the user wants the camera to return to, and how it is recognized.

It is a saved place or the wide view of the map. The package knows only that wide view,
which it calls its home view, and finds its way by it. A place chosen as Home is called
the waiting place in the code.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from core.ptz_map_geometry import MapView, frame_point_direction

logger = logging.getLogger(__name__)

# "Use the current view" keeps the view under this name.
CURRENT_VIEW_NAME = "Waiting place"

Pose = tuple[float, float, float]

# Zoomed out further than this, the map itself locates the view better.
SAME_ZOOM = 1.3
# As the package asks for on the map. In simulated views up to 3.7x false matches had up
# to 13 points; of about 1200 true ones a single one had fewer than 15 (13). Rather one
# needless drive than a wrong position.
MIN_POINTS = 15


class WaitingChoice:
    """The user's Home: the id of the chosen place, kept beside ``patrol.json``. It
    belongs to one map: with another one, or if the file is damaged, nothing is
    chosen."""

    def __init__(self, path: Path, map_id: str) -> None:
        self._path = path
        self._map_id = map_id
        self._place, self._made = self._load()

    def _load(self) -> tuple[str | None, bool]:
        try:
            data = json.loads(self._path.read_text("utf-8"))
            if data["map_id"] != self._map_id:
                return None, False
            place = data["place"]
        except (OSError, ValueError, KeyError, TypeError):
            return None, False
        if isinstance(place, str) and place:
            return place, True
        # Before there was one Home, no place meant that nothing was chosen.
        return None, data.get("wide_view") is True

    @property
    def place(self) -> str | None:
        """None: the wide view of the map, or nothing was chosen (``made``)."""
        return self._place

    @property
    def made(self) -> bool:
        return self._made

    def choose(self, place: str | None) -> None:
        self._write(place, made=True)

    def clear(self) -> None:
        """As if nothing had ever been chosen."""
        self._write(None, made=False)

    def _write(self, place: str | None, *, made: bool) -> None:
        data = {
            "map_id": self._map_id,
            "place": place,
            "wide_view": made and place is None,
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        draft = self._path.with_suffix(".new")
        draft.write_text(json.dumps(data), "utf-8")
        os.replace(draft, self._path)
        self._place, self._made = place, made


# Measured on 99 real garden pictures. Made grey they have no colour at all (0), also with
# noise, JPEG and a coloured clock. Of those with clear colour none fell to the lower
# limit in snow or in fog that left 5 % of the contrast. Places with little colour and
# black-and-white cameras are left out, and so is an infrared picture with a tint.
CLEAR_COLOUR = 20.0
NO_COLOUR = 1.0


def colour_of(picture: np.ndarray) -> float:
    """How far apart red, green and blue are, at the more colourful tenth of a picture."""
    if picture.ndim != 3:
        return 0.0
    height = max(8, round(picture.shape[0] * 160 / picture.shape[1]))
    small = cv2.resize(picture, (160, height), interpolation=cv2.INTER_AREA)
    small = small.astype(np.int16)
    return float(np.percentile(small.max(axis=2) - small.min(axis=2), 90))


def lost_its_colour(saved: np.ndarray, now: np.ndarray) -> bool:
    """The camera sees by infrared light: the place was saved in colour."""
    return colour_of(now) <= NO_COLOUR and colour_of(saved) >= CLEAR_COLOUR


class KeptPlace:
    """What was saved under the name of a place, to bring it back after a Stop."""

    def __init__(self, controller: Any, name: str) -> None:
        self._controller = controller
        self._name = name
        self._older: Any = None
        self._pictures: dict[Path, bytes] = {}
        try:
            self._older = controller.store.get(name)
        except KeyError:
            return
        for picture in (self._older.reference, self._older.wide_reference):
            path = Path(controller.data_dir) / picture
            if path.is_file():
                self._pictures[path] = path.read_bytes()

    def restore(self) -> None:
        if self._older is None:
            try:
                self._controller.remove_place(self._name)
            except KeyError:
                pass  # it was not saved yet
            return
        for path, content in self._pictures.items():
            draft = path.with_suffix(".new")
            draft.write_bytes(content)
            os.replace(draft, path)
        self._controller.store.upsert(self._older)


def fits_zoom(place: Pose, seen: Pose) -> bool:
    """The zoom is that of the place, by the package's own tolerance. Its "in frame"
    looks at the direction only: a lens that never zoomed in passes it."""
    from image_guided_ptz.stages.places import ALIGNED_MAX_LN_SCALE

    return abs(math.log(seen[2] / place[2])) <= ALIGNED_MAX_LN_SCALE


def seen_from_place(view: MapView, place: Pose, check: dict[str, Any]) -> Pose | None:
    """Where the camera looks, by the package's comparison of its picture with the one
    taken at the place; None if it does not show the middle of the place."""
    if not check.get("in_frame"):
        return None
    pan, tilt = frame_point_direction(
        view,
        place,
        0.5 - float(check["dx"]) / view.width,
        0.5 - float(check["dy"]) / view.height,
    )
    return pan, tilt, max(1.0, place[2] * float(check.get("scale") or 1.0))


def locate_by_place(
    controller: Any, view: MapView, place: str, frame: np.ndarray
) -> dict[str, Any] | None:
    """Locate a close-up by the picture kept of the place. The map is made of wide views:
    nothing much closer than 1.3x is found on it for certain."""
    kept = controller.get_place(place)
    pose = (float(kept["pan"]), float(kept["tilt"]), float(kept["zoom"]))
    return locate_by_picture(
        view, pose, Path(controller.data_dir) / kept["reference"], frame
    )


def locate_by_picture(
    view: MapView, pose: Pose, picture: Path, frame: np.ndarray
) -> dict[str, Any] | None:
    """The same with a picture that was taken at ``pose``."""
    from image_guided_ptz.control import zoom_match_ok
    from image_guided_ptz.stages.places import final_check
    from image_guided_ptz.vision.align import FeatureAligner

    reference = cv2.imread(str(picture))
    if reference is None:
        return None
    match = FeatureAligner().align(reference, frame)
    if not zoom_match_ok(match) or (match.inliers or 0) < MIN_POINTS:
        return None
    once = SimpleNamespace(align=lambda *_args, **_kwargs: match)
    check = final_check(once, reference, frame, view.focal_wide_px * pose[2])
    seen = seen_from_place(view, pose, check)
    if seen is None or not math.isfinite(sum(seen)):
        return None
    if not pose[2] / SAME_ZOOM <= seen[2] <= pose[2] * SAME_ZOOM:
        return None
    return {
        "success": True,
        "trusted": True,
        "pan": seen[0],
        "tilt": seen[1],
        "zoom": seen[2],
        "drive_zoom": seen[2],
    }
