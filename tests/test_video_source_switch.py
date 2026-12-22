"""A changed video source must end the previous FFmpeg process for good."""

import os
import subprocess
import sys
import threading
import time
from threading import Lock

import pytest

from camera import video_capture as vc_module
from camera.video_capture import VideoCapture
from detectors.detection_manager import DetectionManager

OLD_SOURCE = "rtsp://192.0.2.10:554/11"
NEW_SOURCE = "rtsp://192.0.2.20:8554/camera"

# Stands in for FFmpeg: delivers 4x2 pixel frames until it is stopped.
FAKE_FFMPEG = """#!{python}
import sys, time
while True:
    sys.stdout.buffer.write(bytes(4 * 2 * 3))
    sys.stdout.buffer.flush()
    time.sleep(0.05)
"""


@pytest.fixture
def started(monkeypatch, tmp_path):
    """Every FFmpeg process that was started during the test."""
    program = tmp_path / "ffmpeg"
    program.write_text(FAKE_FFMPEG.format(python=sys.executable))
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    for name in (
        "_register_instance_for_shutdown",
        "_prime_stream_settings_from_cache",
    ):
        monkeypatch.setattr(VideoCapture, name, lambda self: None)

    def known_size(self):
        self.stream_width, self.stream_height = 4, 2

    monkeypatch.setattr(
        VideoCapture, "_ensure_current_rtsp_stream_settings", known_size
    )

    processes = []
    popen = subprocess.Popen

    def recording_popen(*args, **kwargs):
        process = popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(vc_module.subprocess, "Popen", recording_popen)
    yield processes
    for process in processes:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


def _manager(capture: VideoCapture) -> DetectionManager:
    manager = DetectionManager.__new__(DetectionManager)
    manager.video_source = capture.source
    manager.config = {"VIDEO_SOURCE": capture.source}
    manager.motion_detector = None
    manager.frame_lock = Lock()
    manager.video_capture = capture
    return manager


def _running(processes) -> int:
    return sum(process.poll() is None for process in processes)


def _wait_for(condition, seconds: float = 20) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


def test_changed_source_ends_ffmpeg_and_its_threads(started):
    capture = VideoCapture(OLD_SOURCE)
    capture.start()
    threads = [capture.reader_thread, capture.health_check_thread]
    assert _wait_for(lambda: capture.get_frame() is not None)
    assert _running(started) == 1

    manager = _manager(capture)
    manager.update_configuration({"VIDEO_SOURCE": NEW_SOURCE})

    assert manager.video_capture is None
    assert _running(started) == 0
    assert not any(thread.is_alive() for thread in threads)


def test_changed_source_during_recovery_leaves_no_ffmpeg(started, monkeypatch):
    capture = VideoCapture(OLD_SOURCE)
    capture.start()

    at_restart, go_on = threading.Event(), threading.Event()
    setup = capture._setup_capture

    def paused_setup(**kwargs):
        at_restart.set()
        assert go_on.wait(20)
        setup(**kwargs)

    monkeypatch.setattr(capture, "_setup_capture", paused_setup)
    recovery = threading.Thread(
        target=capture.request_recovery, kwargs={"trigger": "health_check"}
    )
    recovery.start()
    assert at_restart.wait(20)

    _manager(capture).update_source(NEW_SOURCE)
    go_on.set()
    recovery.join(timeout=60)

    assert not recovery.is_alive()
    assert _running(started) == 0
    assert capture._pending_reinit_timer is None


def test_changed_source_during_start_leaves_no_ffmpeg(started, monkeypatch):
    capture = VideoCapture(OLD_SOURCE)
    at_start, go_on = threading.Event(), threading.Event()
    setup = capture._setup_ffmpeg

    def paused_setup():
        at_start.set()
        assert go_on.wait(20)
        setup()

    monkeypatch.setattr(capture, "_setup_ffmpeg", paused_setup)
    start = threading.Thread(target=capture.start)
    start.start()
    assert at_start.wait(20)

    _manager(capture).update_source(NEW_SOURCE)
    go_on.set()
    start.join(timeout=60)

    assert not start.is_alive()
    assert _running(started) == 0


def test_closed_capture_ignores_late_recovery(started):
    capture = VideoCapture(OLD_SOURCE)
    capture.close()

    capture.request_recovery(trigger="scheduled_reinit")
    capture._schedule_reinit(reason="late timer")

    assert started == []
    assert capture._pending_reinit_timer is None


def test_stop_alone_still_allows_a_restart(started):
    capture = VideoCapture(OLD_SOURCE)
    capture.start()

    capture.request_recovery(trigger="health_check")

    assert _running(started) == 1
    assert _wait_for(lambda: capture.get_frame() is not None)
    capture.close()
    assert _running(started) == 0
