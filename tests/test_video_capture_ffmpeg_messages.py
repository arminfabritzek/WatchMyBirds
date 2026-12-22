"""FFmpeg must keep delivering frames, however much it writes to stderr."""

import logging
import os
import sys
import time

import pytest

from camera import video_capture as vc_module
from camera.video_capture import VideoCapture
from utils.log_safety import hide_camera_address

PASSWORD = "s3cr/t@pa?ss"
ADDRESS = f"rtsp://viewer:{PASSWORD}@192.0.2.10:554/11"

# Stands in for FFmpeg: writes far more messages than a pipe holds (64 KB)
# before the frame, as the real one does within about five minutes.
FAKE_FFMPEG = """#!{python}
import sys, time
address = sys.argv[sys.argv.index("-i") + 1]
for number in range(3000):
    sys.stderr.write(f"[rtsp] {{address}}: message {{number}} " + "x" * 80 + "\\n")
sys.stderr.flush()
while True:
    sys.stdout.buffer.write(bytes(4 * 2 * 3))
    sys.stdout.buffer.flush()
    time.sleep(0.05)
"""


@pytest.fixture
def capture(monkeypatch, tmp_path):
    program = tmp_path / "ffmpeg"
    program.write_text(FAKE_FFMPEG.format(python=sys.executable))
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(
        VideoCapture, "_register_instance_for_shutdown", lambda self: None
    )
    monkeypatch.setattr(
        VideoCapture, "_prime_stream_settings_from_cache", lambda self: None
    )
    cap = VideoCapture(ADDRESS, debug=False)
    cap.stream_width, cap.stream_height = 4, 2
    yield cap
    cap._terminate_ffmpeg_process(reason="test end")


@pytest.fixture
def messages(monkeypatch):
    seen: list[tuple[int, str]] = []

    class Handler(logging.Handler):
        def emit(self, record):
            seen.append((record.levelno, record.getMessage()))

    handler = Handler()
    level = vc_module.logger.level
    vc_module.logger.addHandler(handler)
    vc_module.logger.setLevel(logging.DEBUG)
    yield seen
    vc_module.logger.removeHandler(handler)
    vc_module.logger.setLevel(level)


def _first_frame(cap, seconds=20):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        frame = cap._read_ffmpeg_frame(read_timeout_sec=0.5)
        if frame is not None:
            return frame
    return None


def test_unread_messages_do_not_stop_the_stream(capture):
    capture._setup_ffmpeg()

    assert _first_frame(capture) is not None


def test_ffmpeg_still_ends_on_request(capture):
    capture._setup_ffmpeg()
    assert _first_frame(capture) is not None
    process = capture.ffmpeg_process

    started = time.monotonic()
    capture._terminate_ffmpeg_process()

    assert process.returncode is not None
    assert time.monotonic() - started < 4
    end = time.monotonic() + 5
    while not process.stderr.closed and time.monotonic() < end:
        time.sleep(0.01)
    assert process.stderr.closed


def test_messages_are_limited_and_hide_the_address(capture, messages):
    capture._setup_ffmpeg()
    assert _first_frame(capture) is not None
    capture._terminate_ffmpeg_process()
    end = time.monotonic() + 5
    while time.monotonic() < end and not any("more messages" in m for _, m in messages):
        time.sleep(0.01)

    warnings = [text for level, text in messages if level == logging.WARNING]
    assert sum("message " in text for text in warnings) == 5
    assert any("2995 more messages not logged" in text for text in warnings)
    everything = "\n".join(text for _, text in messages)
    assert "FFmpeg command" in everything
    for part in (PASSWORD, "s3cr", "t@pa", "?ss", "viewer"):
        assert part not in everything


def test_failed_probe_hides_the_address(capture, messages, monkeypatch, tmp_path):
    for name in ("ffmpeg", "ffprobe"):
        program = tmp_path / name
        program.write_text('#!/bin/sh\necho "$@: refused" >&2\nexit 1\n')
        program.chmod(0o755)

    with pytest.raises(RuntimeError) as failure:
        capture._get_stream_resolution_ffprobe()

    assert failure.value.__suppress_context__
    text = "\n".join(text for _, text in messages) + str(failure.value)
    assert "FFprobe failed" in text
    assert "s3cr" not in text and "?ss" not in text


@pytest.mark.parametrize(
    "address",
    [
        ADDRESS,
        "rtsp://viewer:a b c@192.0.2.10/11",
        "rtsp://192.0.2.10/live?user=viewer&password=a@b.c",
        "rtsp://192.0.2.10/user=viewer_password=abc_channel=1",
        "http://viewer:abc@192.0.2.10/snapshot.jpg",
    ],
)
def test_every_kind_of_login_is_hidden(address):
    scheme = address.partition("://")[0]

    text = hide_camera_address(f"open {address} failed", address)

    assert text == f"open {scheme}://[hidden] failed"


def test_addresses_without_login_stay_readable():
    text = "rtsp://127.0.0.1:8554/camera: Connection refused"

    assert hide_camera_address(text, "rtsp://127.0.0.1:8554/camera") == text
    assert hide_camera_address(0, 0) == "0"
    assert hide_camera_address(None) == "None"
