"""Ring buffer, cutting and restart of the visit clip recorder."""

from __future__ import annotations

import io
import json
import subprocess
import time
from pathlib import Path

import pytest

from camera import clip_recorder
from camera.clip_recorder import (
    ClipFrames,
    ClipRecorder,
    ClipVideoError,
    FragmentRing,
    StreamPart,
    probe_clip,
    read_stream,
    write_clip,
)
from tests.clip_video import FPS, copied_parts, make_video, numbers_in, read_number

# Arrival is this much later than the camera's clock, on another zero point.
OFFSET = 5000.0


def _filled_ring(source: Path, until: float, hold: float | None = None) -> FragmentRing:
    ring = FragmentRing()
    ring.hold(hold)
    for number, part in enumerate(copied_parts(ClipRecorder(str(source))._command())):
        if part.begin >= until:
            break
        # Late arrivals are normal; the ring must not shift because of them.
        ring.add(part, part.end + OFFSET + (0.4 if number % 3 else 0.0))
    return ring


@pytest.mark.parametrize("codec", ["libx264", "libx265"])
@pytest.mark.parametrize("keyframe_every", [1, 4])
def test_clip_starts_before_the_bird_and_is_complete(
    tmp_path: Path, codec: str, keyframe_every: int
) -> None:
    source = make_video(
        tmp_path / "camera.mp4", seconds=40, keyframe_every=keyframe_every, codec=codec
    )
    bird = 22.3
    ring = _filled_ring(source, until=36, hold=OFFSET + bird - 5)
    cut = ring.cut(OFFSET + bird - 5, OFFSET + bird + 10)
    assert cut is not None

    clip = tmp_path / "clip.mp4"
    info = write_clip(cut, clip)

    numbers = numbers_in(clip)
    first, last = numbers[0] / FPS, numbers[-1] / FPS
    assert first <= bird - 5 and bird - 5 - first <= keyframe_every
    assert abs(last - (bird + 10)) <= 0.3
    assert numbers == list(range(numbers[0], numbers[-1] + 1))
    assert cut.begin == pytest.approx(OFFSET + first, abs=0.11)
    assert info.codec == ("hevc" if codec == "libx265" else "h264")
    assert info.duration == pytest.approx(len(numbers) / FPS, abs=0.2)


@pytest.mark.parametrize("codec", ["libx264", "libx265"])
def test_reordered_frames_do_not_cost_lead_time(tmp_path: Path, codec: str) -> None:
    source = make_video(
        tmp_path / "camera.mp4", seconds=30, keyframe_every=2, codec=codec, bframes=3
    )
    cut = _filled_ring(source, until=30).cut(OFFSET + 15.3, OFFSET + 26)
    assert cut is not None
    clip = tmp_path / "clip.mp4"
    write_clip(cut, clip)
    numbers = numbers_in(clip)
    assert numbers[0] / FPS <= 15.3 and numbers[-1] / FPS >= 25.7


def test_h265_gets_the_tag_apple_devices_need_and_index_comes_first(
    tmp_path: Path,
) -> None:
    source = make_video(
        tmp_path / "camera.mp4", seconds=20, keyframe_every=1, codec="libx265"
    )
    cut = _filled_ring(source, until=20).cut(OFFSET + 5, OFFSET + 12)
    assert cut is not None
    clip = tmp_path / "clip.mp4"
    write_clip(cut, clip)
    tag = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(clip)],
        capture_output=True,
        check=True,
    )
    streams = json.loads(tag.stdout)["streams"]
    assert [stream["codec_tag_string"] for stream in streams] == ["hvc1"]
    data = clip.read_bytes()
    assert data.index(b"moov") < data.index(b"mdat")


def test_sound_never_enters_the_buffer(tmp_path: Path) -> None:
    source = tmp_path / "sound.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=r=10:d=6"]
        + ["-f", "lavfi", "-i", "sine=d=6", "-c:v", "libx264", "-g", "10"]
        + ["-pix_fmt", "yuv420p", "-c:a", "aac", str(source)],
        check=True,
    )
    parts = copied_parts(ClipRecorder(str(source))._command())
    assert parts
    assert b"soun" not in parts[0].header and b"mp4a" not in parts[0].header


def test_end_that_has_not_arrived_yet_is_not_cut(tmp_path: Path) -> None:
    source = make_video(tmp_path / "camera.mp4", seconds=20, keyframe_every=1)
    ring = _filled_ring(source, until=15)
    assert ring.cut(OFFSET + 6, OFFSET + 17) is None


def _part(begin: float, end: float, size: int = 10) -> StreamPart:
    return StreamPart(b"", "h264", b"x" * size, begin, end)


def test_ring_keeps_about_twenty_seconds() -> None:
    ring = FragmentRing()
    for second in range(100):
        ring.add(_part(second, second + 1), second + 1)
    assert ring.size_bytes == 20 * 10


def test_held_beginning_survives_until_released() -> None:
    ring = FragmentRing()
    for second in range(15):
        ring.add(_part(second, second + 1), second + 1)
    ring.hold(3.5)
    for second in range(15, 60):
        ring.add(_part(second, second + 1), second + 1)
    cut = ring.cut(3.5, 20)
    assert cut is not None and cut.begin == 3
    ring.hold(None)
    ring.add(_part(60, 61), 61)
    with pytest.raises(ClipVideoError):
        ring.cut(3.5, 20)


def test_memory_limit_wins_over_a_held_beginning() -> None:
    ring = FragmentRing(limit=1000)
    ring.hold(0)
    for second in range(50):
        ring.add(_part(second, second + 1, size=100), second + 1)
        assert ring.size_bytes <= 1000
    with pytest.raises(ClipVideoError):
        ring.cut(0, 10)


def test_rare_key_frames_give_no_clip_and_a_reason(tmp_path: Path) -> None:
    source = make_video(tmp_path / "camera.mp4", seconds=60, keyframe_every=30)
    ring = FragmentRing()
    parts = copied_parts(ClipRecorder(str(source))._command())
    with pytest.raises(ClipVideoError, match="key frames"):
        ring.add(parts[0], OFFSET)
    assert ring.size_bytes == 0


def test_clock_jump_clears_the_ring() -> None:
    ring = FragmentRing()
    for second in range(10):
        ring.add(_part(second, second + 1), second + 1)
    ring.add(_part(500, 501), 11)
    assert ring.size_bytes == 10


def test_unusable_video_format_is_refused(tmp_path: Path) -> None:
    source = tmp_path / "old.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=r=10:d=2"]
        + ["-c:v", "mpeg4", str(source)],
        check=True,
    )
    with pytest.raises(ClipVideoError, match="format"):
        copied_parts(ClipRecorder(str(source))._command())


@pytest.mark.parametrize("data", [b"", b"\0\0", b"\0\0\0\x04free", b"\xff" * 64])
def test_damaged_stream_ends_reading(data: bytes) -> None:
    with pytest.raises((EOFError, ClipVideoError)):
        list(read_stream(io.BytesIO(data)))


def _wait_for(condition, seconds: float = 15.0) -> None:
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.05)


def test_recorder_restarts_after_the_stream_breaks(tmp_path: Path) -> None:
    source = make_video(tmp_path / "camera.mp4", seconds=4, keyframe_every=1)
    recorder = ClipRecorder(
        str(source), input_options=("-readrate", "4"), retry_seconds=(0.1,)
    )
    recorder.start()
    try:
        _wait_for(lambda: recorder.ring.size_bytes > 0)
        first = recorder._process
        assert recorder.problem == ""
        _wait_for(lambda: recorder._process is not first)
        _wait_for(lambda: recorder.ring.size_bytes > 0)
    finally:
        recorder.stop()
    assert recorder._process.poll() is not None
    assert recorder.ring.size_bytes == 0


def test_silent_stream_is_ended_and_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(clip_recorder, "STALL_SECONDS", 0.3)
    source = make_video(tmp_path / "camera.mp4", seconds=60, keyframe_every=30)
    recorder = ClipRecorder(str(source), input_options=("-re",), retry_seconds=(60,))
    recorder.start()
    try:

        def stalled() -> bool:
            recorder.check_alive()
            return "key frames" in recorder.problem

        _wait_for(stalled)
    finally:
        recorder.stop()


def test_stop_ends_ffmpeg_quickly(tmp_path: Path) -> None:
    source = make_video(tmp_path / "camera.mp4", seconds=30, keyframe_every=1)
    recorder = ClipRecorder(str(source), input_options=("-re",))
    recorder.start()
    _wait_for(lambda: recorder.ring.size_bytes > 0)
    started = time.monotonic()
    recorder.stop()
    assert time.monotonic() - started < 3
    assert recorder._process.poll() is not None


def test_damaged_clip_is_refused(tmp_path: Path) -> None:
    source = make_video(tmp_path / "camera.mp4", seconds=20, keyframe_every=1)
    cut = _filled_ring(source, until=20).cut(OFFSET + 5, OFFSET + 15)
    assert cut is not None
    broken = clip_recorder.ClipCut(
        cut.data[: len(cut.data) // 3], cut.codec, cut.begin, cut.duration
    )
    with pytest.raises(ClipVideoError):
        write_clip(broken, tmp_path / "clip.mp4")
    (tmp_path / "text.mp4").write_text("no video")
    with pytest.raises(ClipVideoError):
        probe_clip(tmp_path / "text.mp4")


def test_checking_reads_the_whole_clip_twice_per_second(tmp_path: Path) -> None:
    source = make_video(tmp_path / "camera.mp4", seconds=12, keyframe_every=2)
    frames = ClipFrames(source, probe_clip(source), 2.0)
    numbers = []
    while (frame := frames.read()) is not None:
        numbers.append(read_number(frame))
    frames.close()
    assert len(numbers) == 24
    assert numbers[0] <= 5 and numbers[-1] >= 12 * FPS - 6
    assert max(b - a for a, b in zip(numbers, numbers[1:], strict=False)) <= 6
