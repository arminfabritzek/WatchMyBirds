"""Frames from the way to a place on the camera map give no photo and no clip."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

from detectors.detection_manager import DetectionManager
from tests.test_person_filter import (  # noqa: F401 - fixture
    BIRD_BOX,
    PERSON_BOX,
    WITH_PERSON,
    _detector,
    _discards,
    _run_one_frame,
    _stored,
    manager,
)


@pytest.mark.parametrize("turning", [True, False])
def test_bird_like_shape_on_the_way_is_not_stored(
    manager: DetectionManager,  # noqa: F811
    tmp_path: Path,
    turning: bool,
) -> None:
    manager.ptz_map.turning_camera = lambda: turning
    manager.clips.observe = Mock()
    _run_one_frame(manager, _detector(WITH_PERSON, [(BIRD_BOX, (0.9, 0.0))]))

    assert _stored(manager, tmp_path)[0] == (0 if turning else 1)
    assert manager.clips.observe.call_args.kwargs["bird"] is not turning
    # Following decides for itself what to do with a detection.
    manager.auto_ptz_controller.handle_detections.assert_called_once()


def test_person_on_the_way_still_reaches_the_clips(
    manager: DetectionManager,  # noqa: F811
    tmp_path: Path,
) -> None:
    manager.ptz_map.turning_camera = lambda: True
    manager.clips.observe = Mock()
    boxes = [(BIRD_BOX, (0.9, 0.0)), (PERSON_BOX, (0.0, 0.8))]
    _run_one_frame(manager, _detector(WITH_PERSON, boxes))

    assert _stored(manager, tmp_path) == (0, 0, 0)
    assert manager.clips.observe.call_args.args[0].person_detected
    assert _discards(manager) == 0


def test_without_a_map_nothing_changes(manager: DetectionManager) -> None:  # noqa: F811
    assert manager.ptz_map.turning_camera() is False
