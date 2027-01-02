"""The simulated bird for tests of a real camera: off, invisible, and never a sighting."""

from __future__ import annotations

import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np
import pytest

import config
from core.ptz_test_bird import REAL_BIRD_LOOKS, SimulatedBird, parse_tracks
from detectors.detection_manager import DetectionManager
from detectors.interfaces.detection import DetectionResult
from tests.test_detection_frame_samples import manager as manager  # a fixture
from web.web_interface import create_web_interface

ROOT = Path(__file__).resolve().parents[1]
STILL = [[(0.0, (0.4, 0.4, 0.1, 0.2))]]
REAL = {"class_name": "bird", "confidence": 0.95, "x1": 1, "y1": 1, "x2": 9, "y2": 9}


def scene() -> np.ndarray:
    """A wide picture with details of every size, like a garden."""
    rng = np.random.default_rng(3)
    picture = np.full((1080, 1920, 3), 120, np.uint8)
    for _ in range(900):
        x, y = int(rng.integers(0, 1920)), int(rng.integers(0, 1080))
        size, colour = int(rng.integers(4, 40)), rng.integers(0, 255, 3).tolist()
        if rng.random() < 0.5:
            cv2.circle(picture, (x, y), size, colour, -1)
        else:
            cv2.rectangle(picture, (x, y), (x + size, y + 2 * size), colour, -1)
    return picture


def view(left: int, top: int, width: int) -> np.ndarray:
    part = scene()[top : top + width * 9 // 16, left : left + width]
    return cv2.resize(part, (1280, 720), interpolation=cv2.INTER_LINEAR)


# ------------------------------------------------------------------- the boxes
def test_the_box_stays_at_its_spot_while_the_camera_turns_and_zooms() -> None:
    bird = SimulatedBird(clock=lambda: 0.0)
    bird.start(STILL, 60)
    left, top, width = 400, 200, 960
    bird.detections(view(left, top, width), 1.0, real_bird=False)
    # The spot in the wide picture: x 784 to 880, y 416 to 524.
    for at, (x, y, w) in enumerate([(480, 230, 960), (600, 300, 480)], start=2):
        (box,) = bird.detections(view(x, y, w), float(at), real_bird=False) or [{}]
        scale = 1280 / w
        wanted = [(784 - x), (416 - y), (880 - x), (524 - y)]
        got = [box["x1"], box["y1"], box["x2"], box["y2"]]
        assert got == pytest.approx([v * scale for v in wanted], abs=8)
    assert bird.report()["look"]["zoomed"] == pytest.approx(2.0, abs=0.05)


def test_a_camera_at_rest_is_not_searched_again_and_a_small_turn_is(
    monkeypatch,
) -> None:
    bird = SimulatedBird(clock=lambda: 0.0)
    bird.start(STILL, 60)
    searched = Mock(side_effect=bird._first_in)
    monkeypatch.setattr(bird, "_first_in", searched)
    noise = np.random.default_rng(1).integers(0, 6, (720, 1280, 3), np.uint8)
    still, turned = view(400, 200, 960), view(406, 200, 960)
    before = bird.detections(still, 1.0, real_bird=False)
    assert bird.detections(cv2.add(still, noise), 2.0, real_bird=False) == before
    assert searched.call_count == 1
    (box,) = bird.detections(turned, 3.0, real_bird=False) or [{}]
    assert searched.call_count == 2 and box["x1"] == pytest.approx(504, abs=2)


def test_a_bird_that_is_away_or_out_of_the_picture_is_not_seen() -> None:
    bird = SimulatedBird(clock=lambda: 0.0)
    bird.start(
        [[(0.0, (0.4, 0.4, 0.1, 0.2)), (5.0, None)], [(0.0, (1.2, 0.4, 0.1, 0.2))]], 9
    )
    here = view(400, 200, 960)
    assert len(bird.detections(here, 1.0, real_bird=False) or []) == 1
    assert bird.detections(here, 7.0, real_bird=False) == []
    assert bird.detections(np.zeros_like(here), 8.0, real_bird=False) == []
    assert bird.detections(here, 11.0, real_bird=False) is None
    assert not bird.active and bird.report()["ended"] == "finished"


def test_a_picture_from_before_the_start_does_not_count() -> None:
    bird = SimulatedBird(clock=lambda: 100.0)
    bird.start(STILL, 60)
    assert bird.detections(view(400, 200, 960), 99.0, real_bird=False) == []
    assert bird.report()["look"] is None


@pytest.mark.parametrize(
    "tracks",
    [
        None,
        [],
        [[]],
        [[[0, 0.1, 0.1, 0.1]]],
        [[[0, 0.1, 0.1, 0, 0.1]]],
        [[[1], [1]]],
        [[["0", 0.1, 0.1, 0.1, 0.1]]],
        [[[float("nan")]]],
        [[[10**400]]],
        [[[0]]] * 5,
    ],
)
def test_tracks_that_make_no_sense_are_refused(tracks: Any) -> None:
    assert parse_tracks(tracks) is None


def test_a_far_view_is_found_through_the_one_between() -> None:
    bird = SimulatedBird(clock=lambda: 0.0)
    bird.start(STILL, 60)
    bird.detections(view(0, 0, 960), 1.0, real_bird=False)
    for at, left in enumerate((500, 850), start=2):
        bird.detections(view(left, 0, 960), float(at), real_bird=False)
    middle = bird.report()["look"]["middle"]
    assert middle == pytest.approx([(850 + 480) / 960, 0.5], abs=0.02)


def test_a_new_start_during_a_look_does_not_mix_the_tests(monkeypatch) -> None:
    bird = SimulatedBird(clock=lambda: 0.0)
    bird.start(STILL, 60)
    look = bird._first_in

    def slow(*args: Any) -> Any:
        bird.start(STILL, 60)
        return look(*args)

    monkeypatch.setattr(bird, "_first_in", slow)
    assert bird.detections(view(400, 200, 960), 1.0, real_bird=False) == []
    assert bird.active and bird._views == [] and bird.report()["look"] is None


def test_a_test_that_cannot_begin_is_given_up() -> None:
    bird = SimulatedBird(clock=lambda: 0.0)
    bird.start(STILL, 60)
    assert bird.detections(view(400, 200, 960), 3600.0, real_bird=False) is None
    assert bird.report()["ended"] == "no picture came in time"


def test_a_picture_nobody_searched_does_not_change_the_count_of_real_birds() -> None:
    bird = SimulatedBird(clock=lambda: 0.0)
    bird.start(STILL, 60)
    here = view(400, 200, 960)
    for at, real in enumerate([True, None, True, None], start=1):
        assert bird.detections(here, float(at), real_bird=real) is not None
    assert bird.detections(here, 5.0, real_bird=True) is None
    bird.start(STILL, 60, gives_way=False)
    for at in range(1, 6):
        assert bird.detections(here, float(at), real_bird=True) is not None


# --------------------------------------------------------------- never a sighting
def one_look(
    manager: DetectionManager,
    monkeypatch: pytest.MonkeyPatch,
    real: bool,
    frame_id: int,
) -> None:
    """One round of the detection loop on a fresh picture."""
    manager.latest_raw_frame = view(400, 200, 960)
    manager.latest_raw_frame_id = frame_id
    manager.latest_raw_monotonic = time.monotonic()
    manager.latest_raw_timestamp = time.time()
    monkeypatch.setattr(manager, "_initialize_components", lambda: True)
    monkeypatch.setattr(manager, "_should_run_od_now", lambda: True)
    monkeypatch.setattr("detectors.detection_manager.time.sleep", lambda _: None)
    manager.clips.observe = Mock()
    manager.auto_ptz_controller.handle_detections = Mock()
    manager.auto_ptz_controller.handle_no_detection = Mock()

    def detect(**kwargs: Any) -> DetectionResult:
        manager.stop_event.set()
        return DetectionResult(
            detected=real,
            original_frame=kwargs["frame"],
            detections=[dict(REAL)] if real else [],
        )

    manager.detection_service.detect = detect
    manager.stop_event.clear()
    manager._detection_loop()


def boxes_for_the_camera(manager: DetectionManager) -> list[dict[str, Any]]:
    call = manager.auto_ptz_controller.handle_detections.call_args
    return call.kwargs["detections"]


@pytest.mark.parametrize("motion_gate", [False, True])
def test_only_the_camera_hears_of_the_test_bird(manager, monkeypatch, motion_gate):
    monkeypatch.setitem(manager.config, "MOTION_DETECTION_ENABLED", motion_gate)

    def nothing_moves(_frame: np.ndarray) -> bool:
        manager.stop_event.set()
        return False

    monkeypatch.setattr(manager.motion_detector, "detect", nothing_moves)
    manager.test_bird.start(STILL, 60)
    one_look(manager, monkeypatch, real=False, frame_id=1)
    (box,) = boxes_for_the_camera(manager)
    assert box["x1"] == pytest.approx(512, abs=2)
    assert manager.processing_queue.empty(), "nothing to classify, save or send"
    if motion_gate:
        manager.clips.observe.assert_not_called()  # the detector was not even asked
    else:
        assert manager.clips.observe.call_args.kwargs["bird"] is False
        assert manager.clips.observe.call_args.args[0].detections == []


def test_a_real_bird_is_saved_as_always_and_soon_gets_the_camera(manager, monkeypatch):
    monkeypatch.setitem(manager.config, "MOTION_DETECTION_ENABLED", False)
    manager.test_bird.start(STILL, 60)
    for look in range(1, REAL_BIRD_LOOKS + 1):
        one_look(manager, monkeypatch, real=True, frame_id=look)
        job = manager.processing_queue.get_nowait()
        assert job["detection_info_list"] == [REAL], "only what the detector saw"
        seen = boxes_for_the_camera(manager)
        assert (seen == [REAL]) is (look == REAL_BIRD_LOOKS)
    assert manager.test_bird.report()["ended"] == "a real bird came"


def test_without_a_test_the_camera_gets_the_detectors_boxes(manager, monkeypatch):
    monkeypatch.setitem(manager.config, "MOTION_DETECTION_ENABLED", False)
    one_look(manager, monkeypatch, real=True, frame_id=1)
    assert boxes_for_the_camera(manager) == [REAL]
    one_look(manager, monkeypatch, real=False, frame_id=2)
    manager.auto_ptz_controller.handle_detections.assert_not_called()
    manager.auto_ptz_controller.handle_no_detection.assert_called_once_with()


def test_a_failure_of_the_test_bird_does_not_stop_the_detection(manager, monkeypatch):
    monkeypatch.setitem(manager.config, "MOTION_DETECTION_ENABLED", False)
    manager.test_bird.start(STILL, 60)
    monkeypatch.setattr(manager.test_bird, "_first_in", Mock(side_effect=ValueError))
    one_look(manager, monkeypatch, real=True, frame_id=1)
    assert manager.processing_queue.get_nowait()["detection_info_list"] == [REAL]


# ------------------------------------------------------------------ off, invisible
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.delenv("PTZ_TEST_BIRD_ENABLED", raising=False)
    from tests.conftest import reset_config_in_place

    reset_config_in_place()
    app_manager = MagicMock()
    app_manager.frame_lock = nullcontext()
    app_manager.latest_raw_timestamp = app_manager.last_good_frame_timestamp = 0.0
    app_manager._first_frame_received = False
    app_manager.ptz_map, app_manager.test_bird = None, SimulatedBird()
    service = "web.services.auth_service."
    with (
        patch(service + "should_require_password_setup", return_value=False),
        patch(service + "is_default_password", return_value=False),
    ):
        app = create_web_interface(app_manager)
        app.config["TESTING"] = True
        with app.test_client() as client:
            client.bird = app_manager.test_bird
            yield client


def log_in(client: Any) -> None:
    with client.session_transaction() as session:
        session["authenticated"] = True
        session["_csrf_token"] = "token"


ADDRESS = "/api/v1/ptz-map/test-bird"
CSRF = {"X-CSRF-Token": "token"}
START = {"tracks": [[[0, 0.4, 0.4, 0.1, 0.2]]], "seconds": 30}


def test_it_is_off_and_answers_nobody(client):
    log_in(client)
    for answer in (client.get(ADDRESS), client.post(ADDRESS, json=START, headers=CSRF)):
        assert answer.status_code == 404
    assert not client.bird.active


def test_switched_on_it_needs_a_login_and_can_be_ended(client, monkeypatch):
    monkeypatch.setitem(config.get_config(), "PTZ_TEST_BIRD_ENABLED", True)
    assert client.post(ADDRESS, json=START, headers=CSRF).status_code != 200
    assert not client.bird.active
    log_in(client)
    assert (
        client.post(ADDRESS, json={"tracks": 1, "seconds": 5}, headers=CSRF).status_code
        == 400
    )
    assert (
        client.post(ADDRESS, json={**START, "seconds": 1e9}, headers=CSRF).status_code
        == 400
    )
    assert client.post(ADDRESS, json=START, headers=CSRF).json["active"] is True
    assert client.bird.active
    assert client.delete(ADDRESS, headers=CSRF).json["ended"] == "stopped"


def test_only_the_environment_switches_it_on(tmp_path, monkeypatch):
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    monkeypatch.delenv("PTZ_TEST_BIRD_ENABLED", raising=False)
    (tmp_path / "settings.yaml").write_text("PTZ_TEST_BIRD_ENABLED: true\n")
    assert config._load_config()["PTZ_TEST_BIRD_ENABLED"] is False
    assert "PTZ_TEST_BIRD_ENABLED" not in config.RUNTIME_KEYS
    monkeypatch.setenv("PTZ_TEST_BIRD_ENABLED", "true")
    assert config._load_config()["PTZ_TEST_BIRD_ENABLED"] is True


def test_no_page_shows_it():
    for folder in ("templates", "assets"):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix in (".html", ".js"):
                text = path.read_text(encoding="utf-8", errors="replace").lower()
                assert "test-bird" not in text and "test_bird" not in text, path
