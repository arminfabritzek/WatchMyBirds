"""A simulated bird for tests of a real camera: boxes at fixed spots of the real scene.

For developers. It is off unless ``PTZ_TEST_BIRD_ENABLED`` is set in the environment. The
boxes take the place of the detector's only for the code that turns the camera: photos,
database, clips and statistics get what the detector really saw.
"""

from __future__ import annotations

import json
import threading
import time
from bisect import bisect_right
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from logging_config import get_logger

logger = get_logger(__name__)

MAX_SECONDS = 300.0
MAX_TRACKS = 4
MAX_ROWS = 2000
FAR = 1000.0  # beyond any time or place of a test
# Without a picture for this long, for example at night, nobody waits for the test.
START_WITHIN = 30.0
# Enough detail to find a view again at twice the zoom, and still quick on a small
# computer: what the test costs makes the real detector slower.
WIDTH = 640
FEATURES = 1500
# The camera rests while a small picture differs from the last one by less than this share
# of what a turn by one of its 320 columns would change. Leaves in the wind stay below 0.6.
SAME_VIEW = 0.75
RATIO = 0.75
MIN_INLIERS = 15
# With fewer common points than this the picture is kept as a second one to compare with.
WEAK_INLIERS = 300
# A detector still recognizes a bird of which this share is in the picture.
MIN_VISIBLE = 0.35
CONFIDENCE = 0.9
# One look may be a leaf. A real bird that stays gets the camera at once.
REAL_BIRD_LOOKS = 3

Row = tuple[float, tuple[float, float, float, float] | None]


def parse_tracks(value: Any) -> list[list[Row]] | None:
    """Rows of ``[seconds, x, y, width, height]``, or ``[seconds]`` for a bird that is
    away; each counts until the next. Positions are shares of the first picture and may
    lie outside of it. None: not understood."""
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_TRACKS:
        return None
    tracks: list[list[Row]] = []
    for rows in value:
        if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ROWS:
            return None
        track: list[Row] = []
        for row in rows:
            if not isinstance(row, list) or len(row) not in (1, 5):
                return None
            if not all(
                isinstance(n, int | float)
                and not isinstance(n, bool)
                and -FAR < n < FAR
                for n in row
            ):
                return None
            if track and row[0] <= track[-1][0]:
                return None
            if len(row) == 5 and not (row[3] > 0 and row[4] > 0):
                return None
            box = (row[1], row[2], row[3], row[4]) if len(row) == 5 else None
            track.append((float(row[0]), box))
        tracks.append(track)
    return tracks


class _View:
    """The points of one picture, and where the first picture lies in it."""

    def __init__(self, points: np.ndarray, marks: np.ndarray, first: np.ndarray):
        self.points, self.marks, self.first = points, marks, first


class _Rest:
    """The small picture of the last view that was found, and where the first lies in it."""

    def __init__(self, small: np.ndarray, first: np.ndarray):
        self.small, self.first = small, first


class SimulatedBird:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._sift: Any = None
        self._run = 0
        self._ended = "never started"
        self._tracks: list[list[Row]] | None = None
        self._seconds = 0.0
        self._asked = 0.0
        self._began: float | None = None
        self._views: list[_View] = []
        self._rest: _Rest | None = None
        self._real = 0
        self._gives_way = True
        self._look: dict[str, Any] | None = None

    @property
    def active(self) -> bool:
        return self._tracks is not None

    def start(
        self, tracks: list[list[Row]], seconds: float, *, gives_way: bool = True
    ) -> None:
        """``gives_way`` False: somebody looked, and what the detector sees is no bird."""
        with self._lock:
            self._run += 1
            self._tracks, self._seconds = tracks, min(seconds, MAX_SECONDS)
            self._gives_way = gives_way
            self._asked, self._began = self._clock(), None
            self._views, self._rest = [], None
            self._real, self._look, self._ended = 0, None, ""
        logger.info("Test bird: started for %.0f s", self._seconds)

    def stop(self) -> None:
        self._end(None, "stopped")

    def _end(self, run: int | None, reason: str) -> None:
        with self._lock:
            if self._tracks is None or run not in (None, self._run):
                return
            self._tracks, self._ended = None, reason
            self._views, self._rest = [], None
        logger.info("Test bird: %s", reason)

    def report(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": self.active,
                "ended": self._ended,
                "look": self._look,
            }

    def detections(
        self, frame: np.ndarray, received_monotonic: float, *, real_bird: bool | None
    ) -> list[dict[str, Any]] | None:
        """What the camera is to believe about this picture. None: what the detector
        says, because no test runs. ``real_bird`` None: nobody looked for one."""
        with self._lock:
            tracks, run = self._tracks, self._run
            views, rest = self._views, self._rest
            if tracks is None:
                return None
            if received_monotonic < self._asked:
                return []  # from before the test
            if self._began is None:
                self._began = received_monotonic
            seconds = received_monotonic - self._began
            if real_bird is not None:
                self._real = self._real + 1 if real_bird else 0
            ended = None
            if self._began - self._asked > START_WITHIN:
                ended = "no picture came in time"
            elif self._gives_way and self._real >= REAL_BIRD_LOOKS:
                ended = "a real bird came"
            elif seconds > self._seconds:
                ended = "finished"
        if ended:
            self._end(run, ended)
            return None
        small = _small(frame)
        if rest is not None and _same_view(rest.small, small):
            first = rest.first
        else:
            first, views = self._first_in(frame, views)
            rest = None if first is None else _Rest(small, first)
        height, width = frame.shape[:2]
        found = []
        if first is not None:
            for track in tracks:
                box = _box_at(track, seconds)
                seen = None if box is None else _seen(box, first, width, height)
                if seen is not None:
                    found.append(seen)
        look = _look(seconds, received_monotonic, first, found, frame)
        with self._lock:
            if run != self._run or self._tracks is None:
                return []  # ended or begun anew meanwhile
            self._views, self._rest, self._look = views, rest, look
        logger.info("Test bird: %s", json.dumps(look))
        return [
            {
                "class_name": "bird",
                "confidence": CONFIDENCE,
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
            }
            for x1, y1, x2, y2 in found
        ]

    def _first_in(
        self, frame: np.ndarray, views: list[_View]
    ) -> tuple[np.ndarray | None, list[_View]]:
        """How shares of the first picture lie in this one, found by its details, and
        the pictures to compare the next one with."""
        height, width = frame.shape[:2]
        small = cv2.resize(
            frame, (WIDTH, round(height * WIDTH / width)), interpolation=cv2.INTER_AREA
        )
        if self._sift is None:
            self._sift = cv2.SIFT_create(FEATURES)
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        keys, marks = self._sift.detectAndCompute(grey, None)
        if marks is None or len(keys) < MIN_INLIERS:
            return None, views
        points = np.array([key.pt for key in keys], np.float32)
        points *= width / WIDTH
        if not views:
            shares = np.diag([float(width), float(height), 1.0])
            return shares, [_View(points, marks, shares)]
        best, first = 0, None
        for view in views:
            matched = _match(view, points, marks)
            if matched is not None and matched[1] > best:
                best, first = matched[1], matched[0] @ view.first
        if first is not None and best < WEAK_INLIERS:
            views = [views[0], _View(points, marks, first)]
        return first, views


def _small(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
    grey = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    return grey - grey.mean(dtype=np.float32)


def _same_view(a: np.ndarray, b: np.ndarray) -> bool:
    turned = min(
        float(np.abs(a[:, 1:] - a[:, :-1]).mean()),
        float(np.abs(a[1:] - a[:-1]).mean()),
    )
    return float(np.abs(a - b).mean()) < SAME_VIEW * turned


def _match(
    view: _View, points: np.ndarray, marks: np.ndarray
) -> tuple[np.ndarray, int] | None:
    pairs = cv2.BFMatcher().knnMatch(view.marks, marks, k=2)
    good = [
        p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO * p[1].distance
    ]
    if len(good) < MIN_INLIERS:
        return None
    step, used = cv2.findHomography(
        view.points[[m.queryIdx for m in good]],
        points[[m.trainIdx for m in good]],
        cv2.RANSAC,
        8.0,
    )
    if step is None or int(used.sum()) < MIN_INLIERS:
        return None
    return step, int(used.sum())


def _box_at(track: list[Row], seconds: float) -> tuple[float, ...] | None:
    index = bisect_right([row[0] for row in track], seconds) - 1
    return None if index < 0 else track[index][1]


def _seen(
    box: tuple[float, ...], first: np.ndarray, width: int, height: int
) -> tuple[float, float, float, float] | None:
    x, y, w, h = box
    corners = np.array([[x, y, 1], [x + w, y, 1], [x + w, y + h, 1], [x, y + h, 1]])
    there = corners @ first.T
    if (there[:, 2] <= 0).any():
        return None
    there = there[:, :2] / there[:, 2:]
    (x1, y1), (x2, y2) = there.min(axis=0), there.max(axis=0)
    whole = (x2 - x1) * (y2 - y1)
    x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(width, x2), min(height, y2)
    if x2 - x1 < 2 or y2 - y1 < 2 or (x2 - x1) * (y2 - y1) < MIN_VISIBLE * whole:
        return None
    return float(x1), float(y1), float(x2), float(y2)


def _look(
    seconds: float,
    received: float,
    first: np.ndarray | None,
    found: list[tuple[float, float, float, float]],
    frame: np.ndarray,
) -> dict[str, Any]:
    """For the report: the boxes, and where the camera had turned to meanwhile."""
    height, width = frame.shape[:2]
    look: dict[str, Any] = {
        "seconds": round(seconds, 2),
        "clock": round(received, 2),
        "boxes": [
            [round(float(v), 4) for v in (a / width, b / height, c / width, d / height)]
            for a, b, c, d in found
        ],
    }
    if first is not None:
        middle = np.linalg.solve(first, [width / 2, height / 2, 1.0])
        edge = np.linalg.solve(first, [width / 2 + 1, height / 2, 1.0])
        middle, edge = middle[:2] / middle[2], edge[:2] / edge[2]
        look["middle"] = [round(float(v), 4) for v in middle]
        look["zoomed"] = round(1.0 / float(max(edge[0] - middle[0], 1e-9) * width), 3)
    return look
