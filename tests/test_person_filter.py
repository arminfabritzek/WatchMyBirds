"""A frame with a person is never stored, even with a bird in it."""

from __future__ import annotations

import sqlite3
import time
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import config
from core.person_filter import PersonDiscardCounter, init_person_filter_schema
from detectors.detection_manager import DetectionManager
from detectors.detector import Detector, ONNXDetectionModel
from detectors.interfaces.classification import ClassificationResult
from detectors.services.detection_service import DetectionService

BIRD_BOX = (100.0, 100.0, 80.0, 80.0)
PERSON_BOX = (400.0, 320.0, 120.0, 300.0)
WITH_PERSON = {"0": "bird", "1": "person"}
WITHOUT_PERSON = {"0": "bird", "1": "squirrel"}
THRESHOLD = 0.10


class _Session:
    """Stands in for ONNX Runtime and returns fixed raw YOLOX boxes."""

    def __init__(self, boxes: list[tuple[tuple[float, ...], tuple[float, ...]]]):
        self.boxes = boxes

    def run(self, _outputs: None, _inputs: dict) -> list[np.ndarray]:
        raw = np.zeros((1, len(self.boxes), 7), dtype=np.float32)
        for i, (box, scores) in enumerate(self.boxes):
            raw[0, i] = (*box, 1.0, *scores)
        return [raw]


def _detector(
    class_names: dict[str, str],
    boxes: list[tuple[tuple[float, ...], tuple[float, ...]]],
    *,
    suppressed: bool = True,
) -> Detector:
    model = ONNXDetectionModel.__new__(ONNXDetectionModel)
    model.input_size = (640, 640)
    model.input_name = "images"
    model.session = _Session(boxes)
    model.class_names = class_names
    model.conf_threshold_default = 0.4
    model.iou_threshold_default = 0.5
    model.conf_per_class_name = {"bird": 0.1, "person": THRESHOLD}
    model.conf_per_class_id = np.array([0.1, THRESHOLD], dtype=np.float32)
    names = {"person"} if suppressed else set()
    model.suppressed_classes = frozenset(names)
    model.suppressed_class_ids = frozenset(
        int(i) for i, name in class_names.items() if name in names
    )
    model.min_bbox_size_px = 8.0
    model.inference_error_count = 0
    detector = Detector.__new__(Detector)
    detector.model = model
    detector.model_id = "test-detector"
    return detector


@pytest.fixture
def manager(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> DetectionManager:
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    settings = config._load_config()
    settings.update(
        MOTION_DETECTION_ENABLED=False, SAVE_THRESHOLD_MODE="manual", SAVE_THRESHOLD=0.5
    )
    monkeypatch.setattr(config, "_CONFIG", settings)
    monkeypatch.setattr("detectors.detection_manager.config", settings)
    monkeypatch.setattr("detectors.detection_manager.time.sleep", lambda _: None)
    monkeypatch.setattr("utils.live_event_bus.get_bus", Mock())
    manager = DetectionManager()
    monkeypatch.setattr(manager, "_initialize_components", lambda: True)
    monkeypatch.setattr(manager, "_should_run_od_now", lambda: True)
    manager.auto_ptz_controller.handle_detections = Mock()
    manager.notification_service = Mock()
    manager.mqtt_detection_service = Mock()
    manager.classification_service.classify = Mock(
        return_value=ClassificationResult(
            class_name="Parus_major",
            confidence=0.95,
            model_id="test-classifier",
            top_k_classes=["Parus_major"],
            top_k_confidences=[0.95],
            raw_species_name="Parus_major",
        )
    )
    return manager


def _run_one_frame(manager: DetectionManager, detector: Detector) -> None:
    """Drive one frame through the real loop, detector code and persistence."""
    service = DetectionService(detector=detector)
    detect = service.detect

    def detect_once(**kwargs: object) -> object:
        manager.stop_event.set()
        return detect(**kwargs)

    service.detect = detect_once
    manager.detection_service = service
    manager.latest_raw_frame = np.full((640, 640, 3), 90, dtype=np.uint8)
    manager.latest_raw_frame_id += 1
    manager.latest_raw_timestamp = time.time()
    manager.latest_raw_monotonic = time.monotonic()
    manager.stop_event.clear()
    manager._detection_loop()
    while not manager.processing_queue.empty():
        manager._process_job(manager.processing_queue.get_nowait())
    manager._flush_person_discards(force=True)


def _stored(manager: DetectionManager, tmp_path: Path) -> tuple[int, int, int]:
    count = manager.db_conn.execute
    return (
        count("SELECT COUNT(*) FROM images").fetchone()[0],
        count("SELECT COUNT(*) FROM detections").fetchone()[0],
        sum(
            path.is_file()
            for folder in ("originals", "derivatives")
            for path in (tmp_path / folder).rglob("*")
        ),
    )


def _discards(manager: DetectionManager) -> int:
    return manager.get_person_filter_status()["today"]


@pytest.mark.parametrize("suppressed", [True, False])
def test_bird_and_person_stores_nothing_and_is_counted(
    manager: DetectionManager, tmp_path: Path, suppressed: bool
) -> None:
    boxes = [(BIRD_BOX, (0.9, 0.0)), (PERSON_BOX, (0.0, 0.8))]
    _run_one_frame(manager, _detector(WITH_PERSON, boxes, suppressed=suppressed))

    assert _stored(manager, tmp_path) == (0, 0, 0)
    manager.classification_service.classify.assert_not_called()
    manager.notification_service.queue_detection.assert_not_called()
    manager.mqtt_detection_service.publish_detection.assert_not_called()
    assert _discards(manager) == 1


def test_person_only_stores_nothing_and_is_not_a_lost_bird(
    manager: DetectionManager, tmp_path: Path
) -> None:
    _run_one_frame(manager, _detector(WITH_PERSON, [(PERSON_BOX, (0.0, 0.8))]))

    assert _stored(manager, tmp_path) == (0, 0, 0)
    assert _discards(manager) == 0


def test_bird_only_is_stored(manager: DetectionManager, tmp_path: Path) -> None:
    _run_one_frame(manager, _detector(WITH_PERSON, [(BIRD_BOX, (0.9, 0.0))]))

    images, detections, files = _stored(manager, tmp_path)
    assert (images, detections) == (1, 1)
    assert files > 0
    assert _discards(manager) == 0


@pytest.mark.parametrize(("score", "stored"), [(0.099, 1), (THRESHOLD, 0)])
def test_the_models_own_threshold_decides(
    manager: DetectionManager, tmp_path: Path, score: float, stored: int
) -> None:
    boxes = [(BIRD_BOX, (0.9, 0.0)), (PERSON_BOX, (0.0, score))]
    _run_one_frame(manager, _detector(WITH_PERSON, boxes))

    assert _stored(manager, tmp_path)[0] == stored
    assert _discards(manager) == 1 - stored


def test_person_hidden_behind_a_stronger_bird_score_counts(
    manager: DetectionManager, tmp_path: Path
) -> None:
    _run_one_frame(manager, _detector(WITH_PERSON, [(BIRD_BOX, (0.9, 0.3))]))

    assert _stored(manager, tmp_path) == (0, 0, 0)


def test_edge_artifact_is_not_a_person(
    manager: DetectionManager, tmp_path: Path
) -> None:
    boxes = [(BIRD_BOX, (0.9, 0.0)), ((1.5, 0.9, 1.5, 1.6), (0.0, 0.5))]
    _run_one_frame(manager, _detector(WITH_PERSON, boxes))

    assert _stored(manager, tmp_path)[0] == 1


def test_model_without_persons_behaves_as_before(
    manager: DetectionManager, tmp_path: Path
) -> None:
    boxes = [(BIRD_BOX, (0.9, 0.0)), (PERSON_BOX, (0.0, 0.95))]
    _run_one_frame(manager, _detector(WITHOUT_PERSON, boxes))

    assert _stored(manager, tmp_path)[:2] == (1, 2)
    status = manager.get_person_filter_status()
    assert status == {"active": False, "today": 0, "last_7_days": 0}


def test_model_switch_during_the_inference_keeps_the_person(
    manager: DetectionManager, tmp_path: Path
) -> None:
    detector = _detector(
        WITH_PERSON, [(BIRD_BOX, (0.9, 0.0)), (PERSON_BOX, (0.0, 0.8))]
    )
    run = detector.model.session.run

    def switched_meanwhile(*args: object) -> list[np.ndarray]:
        # What the Settings page does from its own thread.
        manager.detection_service._detector = None
        return run(*args)

    detector.model.session.run = switched_meanwhile
    _run_one_frame(manager, detector)
    assert _stored(manager, tmp_path) == (0, 0, 0)
    assert _discards(manager) == 1


def test_failed_inference_is_unchecked_not_clean() -> None:
    detector = _detector(WITH_PERSON, [(BIRD_BOX, (0.9, 0.0))])
    service = DetectionService(detector=detector)
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    assert service.detect(frame, save_threshold=0.5).person_score == 0.0

    detector.model.session = SimpleNamespace(run=Mock(side_effect=RuntimeError("x")))
    result = service.detect(frame, save_threshold=0.5)
    assert result.person_score is None
    assert result.detections == []


def test_scalar_threshold_is_the_fallback() -> None:
    detector = _detector(WITH_PERSON, [])
    detector.model.conf_per_class_id = None
    assert detector.model.person_threshold == 0.4


def _database() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    init_person_filter_schema(conn)
    return conn


def test_counter_adds_up_over_days_and_restarts() -> None:
    conn = _database()
    today = date.today()
    first = PersonDiscardCounter()
    for days_ago in (0, 0, 6, 7, 91):
        first.record(today - timedelta(days=days_ago))
    first.flush(conn, force=True)

    second = PersonDiscardCounter()
    second.record(today)
    assert second.summary(conn, today) == {"today": 3, "last_7_days": 4}
    second.flush(conn, force=True)
    assert second.summary(conn, today) == {"today": 3, "last_7_days": 4}
    oldest = conn.execute("SELECT MIN(day) FROM person_frame_discards").fetchone()[0]
    assert oldest == (today - timedelta(days=7)).isoformat()


def test_counter_keeps_counts_when_the_database_is_unavailable() -> None:
    counter = PersonDiscardCounter()
    counter.record(date.today())
    broken = sqlite3.connect(":memory:")
    with pytest.raises(sqlite3.Error):
        counter.flush(broken, force=True)
    conn = _database()
    counter.flush(conn, force=True)
    assert counter.summary(conn, date.today())["today"] == 1
