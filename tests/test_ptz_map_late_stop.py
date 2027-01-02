"""A drive that ended without a confirmed Stop, also in the last run of the app."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from core import ptz_core
from core.ptz_map_core import PtzMap
from detectors.detection_manager import DetectionManager
from tests.test_ptz_stop_keeper import CAMERA, client, wait_until  # noqa: F401
from utils.path_manager import PathManager

KEY = "0123456789abcdef"


@pytest.fixture
def ptz_map(tmp_path: Path) -> PtzMap:
    return PtzMap(
        frame_provider=lambda: None,
        camera_provider=lambda: {"id": CAMERA, "ptz_map_key": KEY},
        paths_provider=lambda: PathManager(str(tmp_path)),
    )


def _lose_a_drive(ptz_map: PtzMap, at: int) -> Path:
    marker = ptz_map._drive_marker(KEY)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    os.utime(marker, ns=(at, at))
    return marker


def test_second_lost_drive_gets_its_own_stop(
    ptz_map: PtzMap, monkeypatch: pytest.MonkeyPatch
) -> None:
    stops: list[threading.Event] = []

    def stop_until_confirmed(_camera_id: int) -> threading.Event:
        stops.append(threading.Event())
        return stops[-1]

    monkeypatch.setattr(ptz_core, "stop_until_confirmed", stop_until_confirmed)
    monkeypatch.setattr("core.ptz_map_core.LATE_STOP_WAIT_SEC", 0)
    driver = SimpleNamespace(active=False)
    current = SimpleNamespace(camera_key=KEY, camera_id=CAMERA, driver=driver)

    _lose_a_drive(ptz_map, at=1_000)
    ptz_map._stop_after_crash(current)
    ptz_map._stop_after_crash(current)
    assert len(stops) == 1, "one Stop is enough for one drive"
    stops[0].set()
    marker = _lose_a_drive(ptz_map, at=2_000)  # the next drive lost its Stop as well

    ptz_map._stop_after_crash(current)
    assert len(stops) == 2 and marker.exists()
    stops[1].set()
    ptz_map._stop_after_crash(current)
    assert not marker.exists()


@pytest.mark.parametrize("crashed", [True, False])
def test_stop_of_the_last_run_comes_before_the_overview(
    ptz_map: PtzMap,
    client,  # noqa: F811
    crashed: bool,
) -> None:
    """The start sends the camera to its overview; a Stop after that cuts it short."""
    if crashed:
        _lose_a_drive(ptz_map, at=1_000)
    manager = DetectionManager.__new__(DetectionManager)
    manager.stop_event = threading.Event()
    for name in (
        "mqtt_detection_service",
        "frame_thread",
        "detection_thread",
        "processing_thread",
        "_refresh_hf_registries_async",
    ):
        setattr(manager, name, Mock())
    manager.ptz_map = ptz_map
    ptz_map._loop = lambda: None  # the map itself loads much later
    manager.auto_ptz_controller = SimpleNamespace(
        return_to_overview=lambda **_kwargs: ptz_core.goto_preset(CAMERA, "1")
    )
    try:
        manager.start()
        assert wait_until(lambda: "preset" in client.log)
        assert wait_until(lambda: not ptz_core.ptz_stop_keeper.lost(CAMERA))
        ptz_map._stop_after_crash(
            SimpleNamespace(
                camera_key=KEY, camera_id=CAMERA, driver=SimpleNamespace(active=False)
            )
        )
        assert client.log[-1] == "preset", "nothing may follow the overview move"
        assert ("stop" in client.log) is crashed
        assert not ptz_map._drive_marker(KEY).exists()
    finally:
        ptz_map.stop()
