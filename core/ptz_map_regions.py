"""Spots of the camera map where the detector often sees birds that are not there.

A post, a leaf or a shadow is taken for a bird again and again at the same spot.
The owner's own answers show it. This module finds such spots and says whether a
new detection lies in one the owner has agreed to; it decides nothing by itself.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from core.ptz_map_geometry import MapView, box_directions, box_sizes
from core.ptz_map_stats import angle

# A wrong suggestion costs birds: they wait in Review and are missing until then. A
# missing suggestion only costs answers. So the lower bound must reach 85 %: 22
# answers without a bird, or 33 and one with a bird. At 80 % a real station would
# have been asked about a spot where one bird in seven was real. A clear spot is
# found anywhere between 75 and 90 %, only with 12 to 35 answers.
SUGGEST_SHARE = 0.85
CONFIDENCE_Z = 1.96  # 95 %
# One windy afternoon is not a habit.
MIN_DAYS = 3
# Positions are good to 2 degrees and the box of a leaf moves a little.
RADIUS_DEG = 3.0
# A swaying branch spreads its false alarms. A wider circle is taken when it holds
# clearly more of them, so that one cause is one question and not several.
RADII_DEG = (RADIUS_DEG, 5.0, 8.0)
WIDER_GAIN = 1.25
# The same thing keeps its size on the map. A bird in front of it often does not.
SIZE_FACTOR = 2.0
# Leaves, light and garden change. Older answers say little about today, and an
# area without a new false alarm for that long has probably lost its cause.
EVIDENCE_DAYS = 180


@dataclass(frozen=True)
class Answer:
    direction: tuple[float, float]
    size_deg: float
    bird: bool
    day: str
    answered_at: str | None  # None: counts as a bird, but nobody was asked
    detection_id: int


@dataclass(frozen=True)
class Region:
    pan: float
    tilt: float
    size_deg: float
    radius_deg: float = RADIUS_DEG

    def contains(self, direction: tuple[float, float], size_deg: float) -> bool:
        ratio = size_deg / self.size_deg
        return (
            1 / SIZE_FACTOR <= ratio <= SIZE_FACTOR
            and angle(direction, (self.pan, self.tilt)) <= self.radius_deg
        )

    def grown(self, radius_deg: float) -> Region:
        """Holds the middle of every area of this radius that overlaps this one."""
        return replace(self, radius_deg=self.radius_deg + radius_deg)


@dataclass(frozen=True)
class Suggestion:
    region: Region
    no_bird: int
    birds: int
    unanswered: int  # photos that count as birds without an answer
    days: int
    detection_id: int


def wilson_lower_bound(hits: int, total: int, z: float = CONFIDENCE_Z) -> float:
    """The share that is reached with 97.5 % certainty, given ``hits`` of ``total``."""
    if total <= 0:
        return 0.0
    share, square = hits / total, z * z
    margin = z * math.sqrt(share * (1 - share) / total + square / (4 * total**2))
    return (share + square / (2 * total) - margin) / (1 + square / total)


def answers_of(view: MapView, rows: Sequence[Mapping[str, Any]]) -> list[Answer]:
    """Stored answers with their place on the map.

    Rows without an ``answer_value`` are birds the station counts by itself.
    """
    # A real squirrel answered with "No bird" is no false alarm of this kind.
    rows = [row for row in rows if (row["od_class_name"] or "bird") == "bird"]
    rows = [row for row in rows if row["bbox_w"] and row["bbox_h"]]
    poses = [(r["ptz_pan"], r["ptz_tilt"], r["ptz_zoom"] or 1.0) for r in rows]
    boxes = [(r["bbox_x"], r["bbox_y"], r["bbox_w"], r["bbox_h"]) for r in rows]
    return [
        Answer(
            direction,
            size,
            row.get("answer_value", "present") == "present",
            str(row["timestamp"])[:8],
            row.get("created_at"),
            int(row["detection_id"]),
        )
        for row, direction, size in zip(
            rows,
            box_directions(view, poses, boxes),
            box_sizes(view, poses, boxes),
            strict=True,
        )
    ]


def oldest_day(now: datetime) -> str:
    return (now - timedelta(days=EVIDENCE_DAYS)).strftime("%Y%m%d")


def recent(answers: Iterable[Answer], now: datetime) -> list[Answer]:
    oldest = oldest_day(now)
    return [answer for answer in answers if answer.day >= oldest]


def suggest(
    answers: Iterable[Answer],
    known: Iterable[Region] = (),
    *,
    share: float = SUGGEST_SHARE,
) -> list[Suggestion]:
    """Spots worth asking the owner about, the clearest first.

    ``known`` areas were decided before, for or against, and are not asked again.
    Nor is anything of similar size that overlaps them: false alarms scatter, and
    those just outside the circle have the same cause.
    Birds without an answer speak against a spot like confirmed ones: owners
    answer doubtful photos first, so at a feeder the good ones have no answer.
    """
    known = list(known)
    left = [
        answer
        for answer in answers
        if not any(r.contains(answer.direction, answer.size_deg) for r in known)
    ]
    found: list[Suggestion] = []
    while True:
        best = None
        for radius in RADII_DEG:
            wider = _best_spot(left, share, radius, known)
            if wider and (best is None or wider.no_bird >= WIDER_GAIN * best.no_bird):
                best = wider
        if best is None:
            return found
        found.append(best)
        known.append(best.region)
        left = [
            answer
            for answer in left
            if not best.region.contains(answer.direction, answer.size_deg)
        ]


def _best_spot(
    answers: list[Answer], share: float, radius: float, known: list[Region]
) -> Suggestion | None:
    centres = [answer for answer in answers if not answer.bird]
    if wilson_lower_bound(len(centres), len(centres)) < share:
        return None
    pan, tilt = np.radians([answer.direction for answer in answers]).T
    rays = np.stack(
        [np.cos(tilt) * np.sin(pan), np.sin(tilt), np.cos(tilt) * np.cos(pan)], axis=1
    )
    sizes = np.array([answer.size_deg for answer in answers])
    bird = np.array([answer.bird for answer in answers])
    asked = np.array([answer.answered_at is not None for answer in answers])
    best: Suggestion | None = None
    taken = [area.grown(radius) for area in known]
    for index in np.flatnonzero(~bird):
        ratio = sizes / sizes[index]
        inside = (
            (rays @ rays[index] >= math.cos(math.radians(radius)))
            & (ratio <= SIZE_FACTOR)
            & (ratio >= 1 / SIZE_FACTOR)
        )
        birds = int((inside & bird).sum())
        no_bird = int(inside.sum()) - birds
        if best is not None and no_bird <= best.no_bird:
            continue
        if wilson_lower_bound(no_bird, no_bird + birds) < share:
            continue
        # Not the size of the answer in the middle: that one may be an outlier.
        typical = float(np.median(sizes[inside & ~bird]))
        if any(area.contains(answers[index].direction, typical) for area in taken):
            continue
        days = {answers[i].day for i in np.flatnonzero(inside & ~bird)}
        if len(days) < MIN_DAYS:
            continue
        centre = answers[index]
        best = Suggestion(
            Region(*centre.direction, centre.size_deg, radius),
            no_bird,
            int((inside & bird & asked).sum()),
            int((inside & bird & ~asked).sum()),
            len(days),
            centre.detection_id,
        )
    return best


def birds_since(region: Region, since: str, answers: Iterable[Answer]) -> bool:
    """Whether the owner has confirmed a bird in this area after ``since``."""
    # Both are ISO texts in UTC; parsed, because their precision may differ.
    start = _utc(since)
    return any(
        answer.bird
        and answer.answered_at is not None
        and _utc(answer.answered_at) > start
        and region.contains(answer.direction, answer.size_deg)
        for answer in answers
    )


def is_stale(
    region: Region, since: str, answers: Iterable[Answer], now: datetime
) -> bool:
    """No false alarm confirmed here for :data:`EVIDENCE_DAYS`."""
    limit = now - timedelta(days=EVIDENCE_DAYS)
    if _utc(since) > limit:
        return False
    return not any(
        not answer.bird and region.contains(answer.direction, answer.size_deg)
        for answer in recent(answers, now)
    )


def _utc(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    return value if value.tzinfo else value.replace(tzinfo=UTC)
