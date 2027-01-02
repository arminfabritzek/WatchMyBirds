"""Frame outline and box position against the simulator's true directions."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("image_guided_ptz")

from image_guided_ptz.geometry import direction, direction_to_pixel
from image_guided_ptz.places import OverviewGeometry

from core.ptz_map_geometry import (
    MapView,
    angle_between,
    box_directions,
    drive_zoom,
    frame_point_direction,
    lens_zoom,
    points_in_view,
    view_outline,
)

OVERVIEW = OverviewGeometry(-70.0, 12.0, 10.0, 1400, 560, 6, [])
VIEW = MapView(focal_wide_px=721.6, width=800, height=448, overview=OVERVIEW)
POSES = [(0.0, -8.0, 1.0), (-38.0, -3.0, 1.0), (25.0, -30.0, 1.2), (10.0, -12.0, 3.0)]


@pytest.mark.parametrize("pose", POSES)
def test_frame_point_and_its_direction_are_inverse(pose):
    for x, y in [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0), (0.2, 0.9)]:
        found = frame_point_direction(VIEW, pose, x, y)
        u, v = direction_to_pixel(
            direction(*found), pose[:2], VIEW.focal_wide_px * pose[2], 800, 448
        )
        assert (u / 800, v / 448) == pytest.approx((x, y), abs=1e-6)


@pytest.mark.parametrize("pose", POSES)
def test_centre_of_the_frame_is_where_the_camera_points(pose):
    assert frame_point_direction(VIEW, pose, 0.5, 0.5) == pytest.approx(pose[:2])


def test_a_box_is_where_its_middle_is():
    pose = (10.0, -12.0, 1.0)
    boxes = [(0.4, 0.4, 0.2, 0.2), (0.8, 0.45, 0.1, 0.1)]
    middle, right = box_directions(VIEW, [pose, pose], boxes)
    assert middle == pytest.approx(pose[:2])
    assert right[0] > pose[0]


def test_outline_surrounds_the_direction_and_shrinks_with_zoom():
    def width(pose):
        xs = [x for x, _ in view_outline(VIEW, pose)]
        return (max(xs) - min(xs)) * OVERVIEW.width / OVERVIEW.px_per_deg

    pose = (5.0, -10.0, 1.0)
    points = view_outline(VIEW, pose)
    cx, cy = VIEW.to_fraction(5.0, -10.0)
    assert min(x for x, _ in points) < cx < max(x for x, _ in points)
    assert min(y for _, y in points) < cy < max(y for _, y in points)
    # 800 px at this focal length are 58 degrees, seen at the height of the lens.
    assert width((5.0, 0.0, 1.0)) == pytest.approx(58.0, abs=0.5)
    assert width((5.0, 0.0, 2.0)) < 0.6 * width((5.0, 0.0, 1.0))


def test_outline_leaves_the_picture_instead_of_bending_back_at_its_edge():
    assert min(x for x, _ in view_outline(VIEW, (-65.0, 0.0, 1.0))) < 0


def test_map_fraction_round_trip_and_angles():
    assert VIEW.from_fraction(*VIEW.to_fraction(-20.0, 3.0)) == pytest.approx(
        (-20.0, 3.0)
    )
    # A degree of pan is a smaller angle the further the camera looks down.
    assert angle_between((0, -60), (10, -60)) == pytest.approx(
        10 * math.cos(math.radians(60)), abs=0.1
    )


@pytest.mark.parametrize("zoom", [1.0, 1.2, 1.5, 3.0])
@pytest.mark.parametrize("seen", [(24.0, -8.0), (-12.0, -30.0), (0.0, -8.0)])
def test_zoom_does_not_depend_on_which_map_picture_matched(zoom, seen):
    """What the package measures is the size of things in the middle of the map
    picture. Off the axis of the lens the same things are larger."""
    from image_guided_ptz import geometry as geo

    def in_view(direction):
        at = geo.direction(*direction)
        return np.array(
            geo.direction_to_pixel(at, seen, VIEW.focal_wide_px * zoom, 800, 448)
        )

    picture = SimpleNamespace(id=7, pan=0.0, tilt=-8.0, zoom=1.0)
    size = 0.01
    middle = in_view((0.0, -8.0))
    across = in_view((size / math.cos(math.radians(8.0)), -8.0)) - middle
    down = in_view((0.0, -8.0 - size)) - middle
    per_degree = math.sqrt(np.linalg.norm(across) * np.linalg.norm(down)) / size
    measured = per_degree / (VIEW.focal_wide_px * math.radians(1.0))
    found = {"pan": seen[0], "tilt": seen[1], "zoom": measured, "keyframe": 7}
    if seen == (24.0, -8.0):
        assert measured == pytest.approx(1.14 * zoom, abs=0.02 * zoom)
    assert lens_zoom(found, [picture]) == pytest.approx(zoom, rel=0.01)


@pytest.mark.parametrize("pan, corrected", [(24.9, True), (-24.9, True), (25.1, False)])
def test_only_the_choice_of_the_drive_keeps_the_measured_zoom_far_out(pan, corrected):
    picture = SimpleNamespace(id=7, pan=0.0, tilt=0.0, zoom=1.0)
    found = {"pan": pan, "tilt": 0.0, "zoom": 1.2, "keyframe": 7}
    lens = 1.2 * math.cos(math.radians(pan)) ** 1.5
    assert lens_zoom(found, [picture]) == pytest.approx(lens) and lens < 1.1
    assert drive_zoom(found, [picture]) == pytest.approx(lens if corrected else 1.2)


def test_zoom_stays_as_measured_without_a_known_map_picture():
    found = {"pan": 24.0, "tilt": -8.0, "zoom": 1.2, "keyframe": 7}
    assert lens_zoom(found, []) == drive_zoom(found, []) == 1.2
    picture = SimpleNamespace(id=7, pan=0.0, tilt=-8.0, zoom=1.0)
    assert lens_zoom({**found, "view": "v3"}, [picture]) == 1.2


def test_many_boxes_give_the_same_directions_as_one_by_one():
    boxes = [(0.0, 0.0, 0.1, 0.2), (0.8, 0.7, 0.2, 0.3), (0.4, 0.1, 0.05, 0.05)]
    # The last one looks almost straight down, where the bearing turns fast.
    poses = [*POSES, (170.0, -80.0, 1.0)]
    pairs = [(pose, box) for pose in poses for box in boxes]
    together = box_directions(VIEW, *map(list, zip(*pairs, strict=True)))
    for (pose, box), found in zip(pairs, together, strict=True):
        x, y, w, h = box
        alone = frame_point_direction(VIEW, pose, x + w / 2, y + h / 2)
        assert found == pytest.approx(alone, abs=1e-6)
    assert box_directions(VIEW, [], []) == []


@pytest.mark.parametrize("pose", POSES)
def test_points_in_view_agree_with_the_border_of_the_frame(pose):
    inside = [
        frame_point_direction(VIEW, pose, x, y) for x, y in [(0.02, 0.02), (0.98, 0.5)]
    ]
    outside = [
        frame_point_direction(VIEW, pose, x, y) for x, y in [(-0.02, 0.5), (0.5, 1.02)]
    ]
    outside.append((pose[0] + 180.0, -pose[1]))
    pan, tilt = np.array(inside + outside).T
    assert points_in_view(VIEW, pose, pan, tilt).tolist() == [True] * 2 + [False] * 3
