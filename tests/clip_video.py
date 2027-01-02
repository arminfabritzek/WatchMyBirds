"""Generated test video whose pictures carry a readable number."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

import cv2
import numpy as np

from camera.clip_recorder import StreamPart, read_stream

FPS = 10
WIDTH, HEIGHT = 320, 192
_BITS = 12
_CELL = 48


def numbered_frame(number: int) -> np.ndarray:
    frame = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)
    for bit in range(_BITS):
        y, x = divmod(bit, 6)
        value = 235 if number >> bit & 1 else 20
        frame[y * _CELL : (y + 1) * _CELL, x * _CELL : (x + 1) * _CELL] = value
    return frame


def read_number(frame: np.ndarray) -> int:
    scale = frame.shape[1] / WIDTH
    number = 0
    for bit in range(_BITS):
        y, x = divmod(bit, 6)
        cy, cx = int((y + 0.5) * _CELL * scale), int((x + 0.5) * _CELL * scale)
        number |= int(frame[cy, cx].mean() > 128) << bit
    return number


def make_video(
    path: Path,
    *,
    seconds: int,
    keyframe_every: float,
    codec: str = "libx264",
    bframes: int = 0,
) -> Path:
    gop = str(int(keyframe_every * FPS))
    options = ["-c:v", codec, "-preset", "ultrafast", "-g", gop, "-an"]
    if codec == "libx265":
        params = f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes={bframes}:log-level=error"
        options += ["-x265-params", params]
    else:
        options += ["-keyint_min", gop, "-sc_threshold", "0", "-bf", str(bframes)]
    frames = b"".join(numbered_frame(n).tobytes() for n in range(seconds * FPS))
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24"]
        + ["-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0", *options]
        + ["-pix_fmt", "yuv420p", str(path)],
        input=frames,
        check=True,
        timeout=60,
    )
    return path


def copied_parts(command: list[str]) -> list[StreamPart]:
    """Run the recorder's ffmpeg to the end and return its fragments."""
    output = subprocess.run(command, capture_output=True, check=True, timeout=60)
    parts: list[StreamPart] = []
    try:
        for part in read_stream(io.BytesIO(output.stdout)):
            parts.append(part)
    except EOFError:
        pass
    return parts


def numbers_in(path: Path) -> list[int]:
    video = cv2.VideoCapture(str(path))
    numbers = []
    while True:
        ok, frame = video.read()
        if not ok:
            video.release()
            return numbers
        numbers.append(read_number(frame))
