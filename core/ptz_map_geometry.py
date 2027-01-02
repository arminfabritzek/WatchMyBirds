"""Pure maths between a camera view, a direction and the map picture.

Directions are ``(pan, tilt)`` in degrees of the package's map. Points on the map
picture are fractions of its width and height, so the page can scale it freely.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

OUTLINE_POINTS_PER_EDGE = 8
# Up to here a view may count as wide by its corrected zoom, and the fast drive start
# from it. This is a cautious choice and not a measured boundary: in the simulator
# ``lens_zoom`` stays within 2 % of the true zoom further out as well. But such a match
# has only the rim of both pictures in common, and the correction hides the more, the
# further out it is.
LENS_ZOOM_WITHIN_DEG = 25.0


@dataclass(frozen=True)
class MapView:
    """Lens and picture facts of one camera map."""

    focal_wide_px: float
    width: int
    height: int
    overview: Any  # the package's OverviewGeometry

    def to_fraction(self, pan: float, tilt: float) -> tuple[float, float]:
        x, y = self.overview.pixel(pan, tilt)
        return x / self.overview.width, y / self.overview.height

    def from_fraction(self, x: float, y: float) -> tuple[float, float]:
        return self.overview.pose(x * self.overview.width, y * self.overview.height)

    def fitting_zoom(self, area: tuple[float, float, float, float]) -> float:
        """Zoom at which a rectangle of the map picture just fits into the frame;
        below 1 it does not fit at all."""
        x0, y0, x1, y1 = area
        _, tilt = self.from_fraction((x0 + x1) / 2, (y0 + y1) / 2)
        scale = self.overview.px_per_deg
        across = (x1 - x0) * self.overview.width / scale * math.cos(math.radians(tilt))
        along = (y1 - y0) * self.overview.height / scale

        def fits(degrees: float, pixels: int) -> float:
            half = math.radians(min(max(degrees, 1e-3), 179.0)) / 2
            return pixels / 2 / (self.focal_wide_px * math.tan(half))

        return min(fits(across, self.width), fits(along, self.height))


def lens_zoom(found: dict[str, Any], keyframes: Sequence[Any]) -> float:
    """The zoom of a located view, whichever picture of the map it was matched with.

    The package compares sizes in the middle of the map picture. A flat picture
    shows things off its axis larger: at an angle ``a`` by 1/cos(a) across and by
    1/cos(a)^2 along, so by cos(a)^-1.5 on average. Matched with a picture 24 degrees
    away, the widest view would pass for a zoom of 1.15.
    """
    zoom = float(found.get("zoom") or 1.0)
    angle = _off_the_map_picture(found, keyframes)
    return zoom if angle is None else zoom * math.cos(math.radians(angle)) ** 1.5


def drive_zoom(found: dict[str, Any], keyframes: Sequence[Any]) -> float:
    """The zoom by which a drive chooses between the fast and the careful way.

    Further out than ``LENS_ZOOM_WITHIN_DEG`` this is the measured one, which is too
    large: a wide view may then count as zoomed in. The careful drive that follows
    zooms out first and arrives as well, but takes longer. For everything else, such
    as where a bird is, that value would be wrong: use ``lens_zoom``.
    """
    angle = _off_the_map_picture(found, keyframes)
    if angle is not None and angle > LENS_ZOOM_WITHIN_DEG:
        return float(found.get("zoom") or 1.0)
    return lens_zoom(found, keyframes)


def _off_the_map_picture(
    found: dict[str, Any], keyframes: Sequence[Any]
) -> float | None:
    """Degrees between a located view and the map picture it was matched with."""
    if found.get("view") is not None:
        return None  # matched with a learned view, whose direction is not told
    matched = next((k for k in keyframes if k.id == found.get("keyframe")), None)
    if matched is None or found.get("pan") is None:
        return None
    return angle_between(
        (float(found["pan"]), float(found["tilt"])), (matched.pan, matched.tilt)
    )


def frame_point_direction(
    view: MapView, pose: tuple[float, float, float], x: float, y: float
) -> tuple[float, float]:
    """Direction of a point given as fractions of a frame taken at ``pose``."""
    from image_guided_ptz.geometry import pixel_to_pose

    pan, tilt, zoom = pose
    return pixel_to_pose(
        x * view.width,
        y * view.height,
        (pan, tilt),
        view.focal_wide_px * max(zoom, 0.1),
        view.width,
        view.height,
    )


def view_outline(
    view: MapView, pose: tuple[float, float, float]
) -> list[tuple[float, float]]:
    """Border of the camera frame on the map picture, clockwise from top left.

    The edges are sampled because straight image borders are curved on the map.
    """
    n = OUTLINE_POINTS_PER_EDGE
    steps = [i / n for i in range(n)]
    border = (
        [(s, 0.0) for s in steps]
        + [(1.0, s) for s in steps]
        + [(1.0 - s, 1.0) for s in steps]
        + [(0.0, 1.0 - s) for s in steps]
    )
    return [
        view.to_fraction(*frame_point_direction(view, pose, x, y)) for x, y in border
    ]


def angle_between(a: tuple[float, float], b: tuple[float, float]) -> float:
    from image_guided_ptz.geometry import angular_distance

    return float(angular_distance(a, b))


def points_in_view(
    view: MapView,
    pose: tuple[float, float, float],
    pan: np.ndarray,
    tilt: np.ndarray,
    margin_deg: float = 0.0,
) -> np.ndarray:
    """Which directions the camera sees at ``pose``; one bool per direction.

    ``margin_deg`` also takes what lies this close outside the picture.
    """
    from image_guided_ptz.geometry import rotation_world_to_cam

    p, t = np.radians(pan), np.radians(tilt)
    directions = np.stack(
        [np.cos(t) * np.sin(p), -np.sin(t), np.cos(t) * np.cos(p)], axis=-1
    )
    seen = directions @ np.asarray(rotation_world_to_cam(pose[0], pose[1])).T
    x, y, depth = seen[..., 0], seen[..., 1], seen[..., 2]
    focal = view.focal_wide_px * max(pose[2], 0.1)
    extra = focal * np.tan(np.radians(margin_deg))
    return (
        (depth > 0)
        & (np.abs(x) * focal <= depth * (view.width / 2 + extra))
        & (np.abs(y) * focal <= depth * (view.height / 2 + extra))
    )


def box_directions(
    view: MapView,
    poses: Sequence[tuple[float, float, float]],
    boxes: Sequence[tuple[float, float, float, float]],
) -> list[tuple[float, float]]:
    """Direction of the centre of each stored box ``(x, y, w, h)`` in fractions."""
    if not poses:
        return []
    pan, tilt, zoom = np.asarray(poses, dtype=float).T
    x, y, w, h = np.asarray(boxes, dtype=float).T
    focal = view.focal_wide_px * np.maximum(zoom, 0.1)
    right = (x + w / 2 - 0.5) * view.width / focal
    down = (y + h / 2 - 0.5) * view.height / focal
    t = np.radians(tilt)
    # The ray turned up by the tilt; the pan is added to its own bearing.
    forward = np.cos(t) + down * np.sin(t)
    up = np.sin(t) - down * np.cos(t)
    found_pan = pan + np.degrees(np.arctan2(right, forward))
    found_tilt = np.degrees(np.arctan2(up, np.hypot(right, forward)))
    return list(zip(found_pan.tolist(), found_tilt.tolist(), strict=True))


def box_sizes(
    view: MapView,
    poses: Sequence[tuple[float, float, float]],
    boxes: Sequence[tuple[float, float, float, float]],
) -> list[float]:
    """Edge of a square as large as each box, in degrees, whatever the zoom."""
    if not poses:
        return []
    zoom = np.asarray(poses, dtype=float)[:, 2]
    _, _, w, h = np.asarray(boxes, dtype=float).T
    edge = np.sqrt(w * view.width * h * view.height)
    focal = view.focal_wide_px * np.maximum(zoom, 0.1)
    return np.degrees(2 * np.arctan(edge / 2 / focal)).tolist()
