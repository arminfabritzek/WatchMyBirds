"""Keeps the last seconds of the camera stream in memory and cuts clips from it.

A separate ffmpeg copies the stream without re-encoding into MP4 fragments. Each
fragment starts at a key frame, so any run of fragments is a playable video.
Nothing is written to disk before a clip is cut, and the process has no
connection to the capture process: if it fails, detection does not notice.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import threading
import time
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from logging_config import get_logger

logger = get_logger(__name__)

# Covers the lead time plus the delay until a detection result is known.
RING_SECONDS = 20.0
# A stream that is cut less often would need too much memory and lead time.
MAX_KEYFRAME_INTERVAL = 20.0
# 20 s plus a long key frame interval at 12 Mbit/s; a Pi must stay usable.
MAX_RING_BYTES = 64 * 1024 * 1024
# Without a complete fragment for this long the stream is dead or unusable.
STALL_SECONDS = MAX_KEYFRAME_INTERVAL + 10.0
RETRY_SECONDS = (5.0, 10.0, 20.0, 40.0, 60.0)
# A larger shift between camera clock and arrival is a jump, not jitter.
MAX_CLOCK_SHIFT = 10.0
FFMPEG_TIMEOUT = 60.0
PLAYABLE_CODECS = {
    "avc1": "h264",
    "avc3": "h264",
    "hvc1": "hevc",
    "hev1": "hevc",
}


class ClipVideoError(Exception):
    """The stream or a clip file cannot be used."""


# ---------------------------------------------------------------------------
# Fragmented MP4
# ---------------------------------------------------------------------------


def _read_exactly(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if data is None or len(data) != size:
        raise EOFError
    return data


def _read_box(stream: BinaryIO) -> tuple[bytes, bytes]:
    """Return the kind and all bytes of the next box."""
    header = _read_exactly(stream, 8)
    size, kind = struct.unpack(">I4s", header)
    if size == 1:
        header += _read_exactly(stream, 8)
        size = struct.unpack(">Q", header[8:])[0]
    if not len(header) <= size <= MAX_RING_BYTES:
        raise ClipVideoError("unusable box size in the copied stream")
    return kind, header + _read_exactly(stream, size - len(header))


def _children(data: bytes, start: int, end: int) -> list[tuple[bytes, int, int]]:
    found = []
    while start + 8 <= end:
        size, kind = struct.unpack_from(">I4s", data, start)
        if size < 8 or start + size > end:
            break
        found.append((kind, start + 8, start + size))
        start += size
    return found


def _descend(data: bytes, start: int, end: int, *path: bytes) -> tuple[int, int]:
    for kind in path:
        for name, first, last in _children(data, start, end):
            if name == kind:
                start, end = first, last
                break
        else:
            raise ClipVideoError(f"missing {kind.decode()} in the copied stream")
    return start, end


@dataclass(frozen=True)
class _Track:
    timescale: int
    codec: str
    default_duration: int


def _parse_track(moov: bytes) -> _Track:
    media = _descend(moov, 8, len(moov), b"trak", b"mdia")
    first, _ = _descend(moov, *media, b"mdhd")
    timescale = struct.unpack_from(">I", moov, first + (20 if moov[first] else 12))[0]
    first, _ = _descend(moov, *media, b"minf", b"stbl", b"stsd")
    codec = moov[first + 12 : first + 16].decode("latin-1")
    first, _ = _descend(moov, 8, len(moov), b"mvex", b"trex")
    default_duration = struct.unpack_from(">I", moov, first + 12)[0]
    if not timescale:
        raise ClipVideoError("copied stream has no clock")
    return _Track(timescale, codec, default_duration)


def _fragment_times(moof: bytes, track: _Track) -> tuple[float, float]:
    """Return start and end of a fragment on the camera's clock, in seconds."""
    traf = _descend(moof, 8, len(moof), b"traf")
    first, _ = _descend(moof, *traf, b"tfdt")
    begin = struct.unpack_from(">Q" if moof[first] else ">I", moof, first + 4)[0]
    first, _ = _descend(moof, *traf, b"tfhd")
    flags = struct.unpack_from(">I", moof, first)[0] & 0xFFFFFF
    offset = first + 8 + (8 if flags & 0x1 else 0) + (4 if flags & 0x2 else 0)
    default = track.default_duration
    if flags & 0x8:
        default = struct.unpack_from(">I", moof, offset)[0]
    length = 0
    for kind, first, _ in _children(moof, *traf):
        if kind != b"trun":
            continue
        flags, samples = struct.unpack_from(">II", moof, first)
        flags &= 0xFFFFFF
        if not flags & 0x100:
            length += samples * default
            continue
        offset = first + 8 + (4 if flags & 0x1 else 0) + (4 if flags & 0x4 else 0)
        stride = 4 * sum(bool(flags & bit) for bit in (0x100, 0x200, 0x400, 0x800))
        length += sum(
            struct.unpack_from(">I", moof, offset + i * stride)[0]
            for i in range(samples)
        )
    return begin / track.timescale, (begin + length) / track.timescale


@dataclass(frozen=True)
class StreamPart:
    """One fragment with the header it needs, timed by the camera's clock."""

    header: bytes
    codec: str
    data: bytes
    begin: float
    end: float


def read_stream(stream: BinaryIO) -> Iterator[StreamPart]:
    """Split ffmpeg's output into fragments. Ends with EOFError."""
    header = b""
    track: _Track | None = None
    moof = b""
    while True:
        kind, data = _read_box(stream)
        if kind == b"moov":
            track = _parse_track(data)
            if track.codec not in PLAYABLE_CODECS:
                raise ClipVideoError("the camera's video format cannot be copied")
            header += data
        elif track is None:
            header += data
        elif kind == b"moof":
            moof = data
        elif kind == b"mdat" and moof:
            begin, end = _fragment_times(moof, track)
            yield StreamPart(
                header, PLAYABLE_CODECS[track.codec], moof + data, begin, end
            )
            moof = b""


# ---------------------------------------------------------------------------
# Ring
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClipCut:
    """Consecutive fragments and what they cover, on ``time.monotonic()``."""

    data: bytes
    codec: str
    begin: float
    duration: float


class FragmentRing:
    """Thread-safe memory for the newest fragments, bounded in time and bytes."""

    def __init__(self, seconds: float = RING_SECONDS, limit: int = MAX_RING_BYTES):
        self._seconds = seconds
        self._limit = limit
        self._lock = threading.Lock()
        self._fragments: deque[StreamPart] = deque()
        # Arrival minus camera time. The smallest recent value is the best
        # estimate of the delay; everything above it is buffering.
        self._shifts: deque[float] = deque(maxlen=30)
        self._bytes = 0
        self._hold: float | None = None

    @property
    def size_bytes(self) -> int:
        with self._lock:
            return self._bytes

    def reset(self) -> None:
        with self._lock:
            self._clear()

    def _clear(self) -> None:
        self._fragments.clear()
        self._shifts.clear()
        self._bytes = 0

    def hold(self, since: float | None) -> None:
        """Keep everything after ``since`` until released, within the byte limit."""
        with self._lock:
            self._hold = since

    def add(self, part: StreamPart, arrived: float) -> None:
        with self._lock:
            shift = arrived - part.end
            if part.end <= part.begin or (
                self._shifts and abs(shift - min(self._shifts)) > MAX_CLOCK_SHIFT
            ):
                self._clear()
            if part.end - part.begin > MAX_KEYFRAME_INTERVAL:
                self._clear()
                raise ClipVideoError("key frames are too far apart")
            self._shifts.append(shift)
            self._fragments.append(part)
            self._bytes += len(part.data)
            keep_from = part.end - self._seconds
            if self._hold is not None:
                keep_from = min(keep_from, self._hold - min(self._shifts))
            while len(self._fragments) > 1 and (
                self._fragments[1].begin <= keep_from or self._bytes > self._limit
            ):
                self._bytes -= len(self._fragments.popleft().data)

    def covers(self, moment: float) -> bool:
        """Whether ``moment`` is still in memory."""
        with self._lock:
            return bool(self._fragments) and (
                self._fragments[0].begin <= moment - min(self._shifts)
            )

    def cut(self, begin: float, end: float) -> ClipCut | None:
        """Return the fragments covering ``begin`` to ``end``.

        None means the end has not arrived yet. The cut starts at the last key
        frame before ``begin``, so it can be longer than asked, never shorter.
        """
        with self._lock:
            if not self._fragments:
                return None
            shift = min(self._shifts)
            begin, end = begin - shift, end - shift
            if self._fragments[-1].end < end:
                return None
            if self._fragments[0].begin > begin:
                raise ClipVideoError("the beginning is no longer in memory")
            chosen = [
                fragment
                for i, fragment in enumerate(self._fragments)
                if fragment.begin < end
                and (i + 1 == len(self._fragments) or fragment.end > begin)
            ]
            return ClipCut(
                data=chosen[0].header + b"".join(part.data for part in chosen),
                codec=chosen[0].codec,
                begin=chosen[0].begin + shift,
                duration=end - chosen[0].begin,
            )


# ---------------------------------------------------------------------------
# Recorder
# ---------------------------------------------------------------------------


class ClipRecorder:
    """Runs the copying ffmpeg and restarts it after interruptions."""

    def __init__(
        self,
        source: str,
        *,
        input_options: Sequence[str] = (),
        retry_seconds: Sequence[float] = RETRY_SECONDS,
    ) -> None:
        self.source = source
        self.ring = FragmentRing()
        # Empty while recording works, otherwise a short reason.
        self.problem = "starting"
        self._input_options = tuple(input_options) or (
            ("-rtsp_transport", "tcp") if source.startswith("rtsp://") else ()
        )
        self._retry_seconds = retry_seconds
        self._stop = threading.Event()
        self._process: subprocess.Popen[bytes] | None = None
        self._last_fragment = time.monotonic()
        self._stalled = False
        self._thread = threading.Thread(
            target=self._run, name="ClipRecorder", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._kill()
        if self._thread.is_alive():
            self._thread.join(timeout=5)
        self.ring.reset()

    def _command(self) -> list[str]:
        return [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            *self._input_options,
            "-i",
            self.source,
            "-map",
            "0:v:0",
            # Sound never enters the buffer.
            "-an",
            "-c",
            "copy",
            "-f",
            "mp4",
            "-movflags",
            "frag_keyframe+empty_moov+default_base_moof+delay_moov",
            "pipe:1",
        ]

    def _run(self) -> None:
        failures = 0
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self._record_until_interrupted()
            except ClipVideoError as exc:
                self.problem = str(exc)
            except (EOFError, OSError, ValueError, struct.error, IndexError):
                self.problem = (
                    "no usable video, or key frames are too far apart"
                    if self._stalled
                    else "stream interrupted"
                )
            finally:
                self._kill()
                self.ring.reset()
            if self._stop.is_set():
                return
            failures = 0 if time.monotonic() - started > 60 else failures
            delay = self._retry_seconds[min(failures, len(self._retry_seconds) - 1)]
            failures += 1
            logger.info(
                "Clip recorder stopped (%s); next try in %.0f s", self.problem, delay
            )
            self._stop.wait(delay)

    def _record_until_interrupted(self) -> None:
        self._last_fragment = time.monotonic()
        self._stalled = False
        self._process = subprocess.Popen(
            self._command(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        if self._stop.is_set():
            return
        stream = self._process.stdout
        assert stream is not None
        for part in read_stream(stream):
            if self._stop.is_set():
                return
            now = time.monotonic()
            self.ring.add(part, now)
            self._last_fragment = now
            self.problem = ""

    def check_alive(self) -> None:
        """End a silent ffmpeg; the recorder thread then starts a new one."""
        if time.monotonic() - self._last_fragment > STALL_SECONDS:
            self._last_fragment = time.monotonic()
            self._stalled = True
            self._kill()

    def _kill(self) -> None:
        process = self._process
        if process is None:
            return
        if process.poll() is None:
            process.kill()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                logger.warning("Clip recorder ffmpeg did not exit")


# ---------------------------------------------------------------------------
# Clip files
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClipInfo:
    codec: str
    width: int
    height: int
    duration: float


def write_clip(cut: ClipCut, target: Path) -> ClipInfo:
    """Write a browser-ready MP4 and return what is really in it."""
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "mp4", "-i", "pipe:0"]
    command += ["-map", "0:v:0", "-an", "-c", "copy", "-t", f"{cut.duration:.3f}"]
    if cut.codec == "hevc":
        # Apple devices refuse ffmpeg's default tag.
        command += ["-tag:v", "hvc1"]
    # The index at the front lets browsers start and seek without the whole file.
    command += ["-movflags", "+faststart", "-f", "mp4", str(target)]
    # The input arrives through the pipe, so -nostdin only disables hotkeys.
    try:
        done = subprocess.run(
            command,
            input=cut.data,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=FFMPEG_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ClipVideoError("clip could not be written") from exc
    if done.returncode != 0:
        raise ClipVideoError("clip could not be written")
    info = probe_clip(target)
    if info.duration < cut.duration - 2.0:
        raise ClipVideoError("clip is shorter than recorded")
    return info


def probe_clip(path: Path) -> ClipInfo:
    try:
        output = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height:format=duration",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            timeout=FFMPEG_TIMEOUT,
            check=True,
        ).stdout
        data = json.loads(output)
        stream = data["streams"][0]
        return ClipInfo(
            codec=str(stream["codec_name"]),
            width=int(stream["width"]),
            height=int(stream["height"]),
            duration=float(data["format"]["duration"]),
        )
    except (OSError, subprocess.SubprocessError, ValueError, LookupError) as exc:
        raise ClipVideoError("clip is not readable") from exc


class ClipFrames:
    """Decodes a clip slowly in the background, a few pictures per second."""

    # The detector scales down further; this only limits memory for 4K cameras.
    MAX_SIDE = 1280

    def __init__(self, path: Path, info: ClipInfo, per_second: float) -> None:
        scale = min(1.0, self.MAX_SIDE / max(info.width, info.height))
        self._width = max(2, round(info.width * scale / 2) * 2)
        self._height = max(2, round(info.height * scale / 2) * 2)
        self._process = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "1",
                "-i",
                str(path),
                "-vf",
                f"fps={per_second:g},scale={self._width}:{self._height}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "pipe:1",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            os.setpriority(os.PRIO_PROCESS, self._process.pid, 10)
        except OSError:
            # Already finished, or not permitted; only the priority is lost.
            pass

    def read(self) -> np.ndarray | None:
        """Return the next picture, or None after the last one."""
        size = self._width * self._height * 3
        assert self._process.stdout is not None
        data = self._process.stdout.read(size)
        if not data:
            if self._process.wait(timeout=FFMPEG_TIMEOUT) != 0:
                raise ClipVideoError("clip cannot be decoded")
            return None
        if len(data) != size:
            raise ClipVideoError("clip cannot be decoded")
        return np.frombuffer(data, np.uint8).reshape(self._height, self._width, 3)

    def close(self) -> None:
        if self._process.poll() is None:
            self._process.kill()
        if self._process.stdout is not None:
            self._process.stdout.close()
        self._process.wait(timeout=5)
