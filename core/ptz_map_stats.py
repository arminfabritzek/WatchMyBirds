"""Where birds were seen on the camera map, compared fairly with the watch time.

A camera that rests at one view all day photographs most birds there, whatever
the garden is like. So the page asks: in how many of the minutes the camera
watched a spot was a bird there? Every stay is cut into minutes, and a minute
counts once, however many photos it has. A feeder that is always busy and one
that is watched all day are therefore measured alike.

Counting arrivals instead looks natural but fails twice: at a busy spot one bird
follows the other without a gap, and a short look takes every bird that was
there before for a new one.

* Following turns the camera to where a bird is, so it counts for nothing here.
* A stay is cut from its start; the rest at its end, less than a minute, is left
  out with its photos. Stays under a minute are left out as a whole: a look
  always starts with a photo of what is there, and the shorter it is, the more
  that lifts the result (up to 1.8 times for looks of 30 s in simulations).
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from core._geom_helpers import ts_to_epoch
from core.ptz_map_geometry import MapView, box_directions, points_in_view
from utils.species_names import UNKNOWN_SPECIES_KEY

# Positions are good to about 2 degrees, and a bird's box moves about as much
# while it hops. Smaller spots would show that noise, larger ones hide a feeder.
SPOT_DEG = 5.0
# Photos of one species this close belong to one visit: two spots further, so a
# bird on the border of a spot or hopping beside a feeder does not count twice.
SAME_VISIT_DEG = 10.0
# A bird that sits is photographed every 15 to 60 seconds; after three minutes
# without a photo the next one is mostly a new visit.
VISIT_GAP_SECONDS = 180.0
# Longer than the pause between two photos of a sitting bird (the station saves the
# same bird at most every 15 s), short enough for the shortest useful patrol stop.
SLICE_SECONDS = 60.0
# A view starts once the picture rests and ends with its last picture, so a patrol
# stop of one minute is stored as 57 to 61 s. It counts as the minute it was meant
# to be; stops of 45 s and less stay out.
SLICE_TOLERANCE = 5.0
# Less than this and one bird more or less changes the picture.
MIN_WATCH_HOURS = 1.0
# The camera returns to the same view with small differences.
SAME_VIEW_DEG = 1.0
# Something passing in front of the lens interrupts a view for a few seconds.
REJOIN_SECONDS = 15.0
# Views closer than this share one calculation of what they cover. It is far below
# what a position is good for, and a patrol returns to a few views thousands of times.
COVER_STEP_DEG = 0.5
# Share of a spot inside the picture, measured on a grid of this many points.
SAMPLES_PER_SIDE = 4
# Birds of a spot whose own direction decides how long it was watched.
WATCH_SAMPLES = 16
# A spot is listed among the best only after this many visits. One visit can be a
# single bird that sat there for an hour.
MIN_BEST_VISITS = 5


@dataclass(frozen=True)
class Grid:
    """The map picture divided into spots of about :data:`SPOT_DEG`."""

    columns: int
    rows: int

    @classmethod
    def of(cls, view: MapView) -> Grid:
        left, top = view.from_fraction(0.0, 0.0)
        right, bottom = view.from_fraction(1.0, 1.0)
        return cls(
            max(1, round(abs(right - left) / SPOT_DEG)),
            max(1, round(abs(top - bottom) / SPOT_DEG)),
        )

    def spot(self, view: MapView, direction: tuple[float, float]) -> tuple[int, int]:
        """Column and row of a direction; what lies outside goes to the edge.

        A map of a full turn shows its seam twice; the left copy counts.
        """
        pan, tilt = direction
        turns = ((view.to_fraction(pan + turn, tilt)) for turn in (-360, 0, 360))
        inside = [point for point in turns if 0 <= point[0] < 1]
        x, y = min(inside) if inside else view.to_fraction(pan, tilt)
        return (
            min(self.columns - 1, max(0, int(x * self.columns))),
            min(self.rows - 1, max(0, int(y * self.rows))),
        )

    def middle(self, view: MapView, spot: tuple[int, int]) -> tuple[float, float]:
        return view.from_fraction(
            (spot[0] + 0.5) / self.columns, (spot[1] + 0.5) / self.rows
        )

    def original(self, view: MapView, spot: tuple[int, int]) -> tuple[int, int]:
        """The spot itself, or its left copy beyond a full turn."""
        return self.spot(view, self.middle(view, spot))

    def samples(self, view: MapView) -> tuple[np.ndarray, np.ndarray]:
        """Directions of the measuring points, spots in the first two axes."""
        n = SAMPLES_PER_SIDE
        steps = (np.arange(n) + 0.5) / n
        x = (np.arange(self.columns)[:, None] + steps) / self.columns
        y = (np.arange(self.rows)[:, None] + steps) / self.rows
        pan, _ = view.from_fraction(x, 0.0)
        _, tilt = view.from_fraction(0.0, y)
        shape = (self.rows, self.columns, n, n)
        return (
            np.broadcast_to(pan[None, :, None, :], shape),
            np.broadcast_to(tilt[:, None, :, None], shape),
        )


@dataclass
class Stay:
    """Uninterrupted watching of one view, without following."""

    pose: tuple[float, float, float]
    start: float
    end: float
    watched: float  # seconds the detector was running

    @property
    def slices(self) -> int:
        """Full minutes of this stay."""
        return int((self.end - self.start + SLICE_TOLERANCE) // SLICE_SECONDS)

    @property
    def counting(self) -> float:
        """Seconds of these minutes in which the detector was running."""
        length = self.end - self.start
        running = min(1.0, self.watched / length) if length > 0 else 0.0
        return min(length, self.slices * SLICE_SECONDS) * running


@dataclass
class Sighting:
    """One bird on one photo."""

    epoch: float
    species: str
    direction: tuple[float, float]
    detection_id: int
    stay: Stay | None  # None: following, or only an estimated position

    @property
    def minute(self) -> tuple[float, int] | None:
        """The minute of its stay in which this bird was seen."""
        if self.stay is None:
            return None
        number = int((self.epoch - self.stay.start) // SLICE_SECONDS)
        return (self.stay.start, number) if number < self.stay.slices else None


@dataclass
class Visit:
    species: str
    last: Sighting
    counted: Sighting | None = None  # first photo outside following


@dataclass
class Spot:
    visits: int = 0
    hours: float = 0.0
    minutes: set[tuple[float, int]] = field(default_factory=set)
    species: Counter[str] = field(default_factory=Counter)

    @property
    def rate(self) -> float | None:
        """Minutes with a bird per hour watched, 0 to 60."""
        if self.hours <= 0:
            return None
        return min(60.0, len(self.minutes) / self.hours)


@dataclass
class Best(Spot):
    """Neighbouring spots taken together: a feeder can lie on their border."""

    column: int = 0
    row: int = 0
    columns: int = 1
    rows: int = 1


def angle(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Degrees between two directions; plain floats, called for every photo."""
    pan = math.radians(a[0] - b[0])
    t1, t2 = math.radians(a[1]), math.radians(b[1])
    cosine = math.sin(t1) * math.sin(t2) + math.cos(t1) * math.cos(t2) * math.cos(pan)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def photo_epoch(timestamp: str) -> float:
    """Photo timestamps are local time, down to the microsecond."""
    return ts_to_epoch(timestamp) + float(f"0.{timestamp[16:] or 0}")


def stays_of(
    intervals: Iterable[Mapping[str, Any]], since: float | None = None
) -> list[Stay]:
    """Join the stored intervals of known views, oldest first."""
    stays: list[Stay] = []
    for row in intervals:
        if row["state"] != "known" or row["following"] or row["pan"] is None:
            continue
        start = datetime.fromisoformat(row["started_at"]).timestamp()
        end = datetime.fromisoformat(row["ended_at"]).timestamp()
        watched = float(row["detector_seconds"])
        if since is not None and start < since:
            if end <= since:
                continue
            watched *= (end - since) / (end - start)
            start = since
        pose = (float(row["pan"]), float(row["tilt"]), float(row["zoom"] or 1.0))
        last = stays[-1] if stays else None
        if (
            last is not None
            and start - last.end <= REJOIN_SECONDS
            and angle(last.pose[:2], pose[:2]) <= SAME_VIEW_DEG
            and abs(last.pose[2] - pose[2]) < 0.1
        ):
            last.end = max(last.end, end)
            last.watched += watched
        else:
            stays.append(Stay(pose, start, end, watched))
    return stays


def sightings_of(
    view: MapView, birds: Iterable[Mapping[str, Any]], stays: list[Stay]
) -> list[Sighting]:
    """Birds with a direction. An estimated one keeps a visit going, no more."""
    starts = [stay.start for stay in stays]
    located = [
        row for row in birds if row["ptz_pan"] is not None and row["bbox_x"] is not None
    ]
    directions = box_directions(
        view,
        [(r["ptz_pan"], r["ptz_tilt"], r["ptz_zoom"] or 1.0) for r in located],
        [(r["bbox_x"], r["bbox_y"], r["bbox_w"], r["bbox_h"]) for r in located],
    )
    found = []
    for row, direction in zip(located, directions, strict=True):
        epoch = photo_epoch(row["timestamp"])
        stay = None
        if row["ptz_position_state"] == "known":
            index = bisect_right(starts, epoch) - 1
            if index >= 0 and epoch <= stays[index].end + 0.01:
                stay = stays[index]
        found.append(
            Sighting(
                epoch,
                row["species_key"],
                direction,
                int(row["detection_id"]),
                stay,
            )
        )
    return found


def visits_of(sightings: Iterable[Sighting]) -> list[Visit]:
    """Group photos, oldest first, into visits to a spot."""
    visits: list[Visit] = []
    going: list[Visit] = []
    for seen in sightings:
        going = [v for v in going if seen.epoch - v.last.epoch <= VISIT_GAP_SECONDS]
        near = [
            v
            for v in going
            if (
                seen.species == v.species
                or UNKNOWN_SPECIES_KEY in (seen.species, v.species)
            )
            and angle(seen.direction, v.last.direction) <= SAME_VISIT_DEG
        ]
        if near:
            visit = max(near, key=lambda v: (v.species == seen.species, v.last.epoch))
            visit.last = seen
            if visit.species == UNKNOWN_SPECIES_KEY:
                visit.species = seen.species
        else:
            visit = Visit(seen.species, seen)
            visits.append(visit)
            going.append(visit)
        if visit.counted is None and seen.stay is not None:
            visit.counted = seen
    return visits


Poses = dict[tuple[float, float, float], float]


def watched_poses(stays: Iterable[Stay]) -> Poses:
    """Seconds per view, views that nearly agree taken together."""
    seconds: Counter[tuple[float, float, float]] = Counter()
    for stay in stays:
        if stay.counting > 0:
            pan, tilt, zoom = stay.pose
            seconds[
                round(pan / COVER_STEP_DEG) * COVER_STEP_DEG,
                round(tilt / COVER_STEP_DEG) * COVER_STEP_DEG,
                round(zoom, 1),
            ] += stay.counting
    return dict(seconds)


def watched_hours(view: MapView, grid: Grid, poses: Poses) -> np.ndarray:
    """Hours every spot was watched; one half in the picture counts half."""
    pan, tilt = grid.samples(view)
    hours = np.zeros((grid.rows, grid.columns))
    for pose, seconds in poses.items():
        share = points_in_view(view, pose, pan, tilt).mean(axis=(2, 3))
        hours += share * seconds / 3600.0
    return hours


def hours_at(
    view: MapView, poses: Poses, places: Mapping[Any, list[tuple[float, float]]]
) -> dict[Any, float]:
    """Hours in which the very places were in the picture where birds were seen.

    A spot at the edge of the picture is only partly visible. Its birds sit in the
    visible part, so the share of the whole spot would make them look too many.
    """
    if not places:
        return {}
    chosen = []
    for directions in places.values():
        step = max(1, math.ceil(len(directions) / WATCH_SAMPLES))
        chosen.append(directions[::step])
    pan, tilt = np.array([d for group in chosen for d in group]).T
    seconds = np.zeros(len(pan))
    for pose, watched in poses.items():
        # Views are rounded: a bird at the very edge must not fall out of its own.
        seconds += watched * points_in_view(view, pose, pan, tilt, COVER_STEP_DEG)
    ends = np.cumsum([len(group) for group in chosen])
    return {
        key: float(part.mean()) / 3600.0
        for key, part in zip(places, np.split(seconds, ends[:-1]), strict=True)
    }


@dataclass
class BirdMap:
    grid: Grid
    spots: dict[tuple[int, int], Spot]  # watched or with a bird, by column and row
    species: Counter[str]  # visits of every species, whatever the filter
    short_looks: int  # stays under a minute, left out

    def best(self, value: Callable[[Spot], float | None], count: int) -> list[Best]:
        """The highest spots, neighbours joined, without a single lucky visit."""
        left = {place: spot for place, spot in self.spots.items() if spot.visits}
        found: list[Best] = []
        while len(found) < count:
            joined = [
                best
                for column, row in {
                    (c - dc, r - dr) for c, r in left for dc in (0, 1) for dr in (0, 1)
                }
                if (best := _joined(left, column, row)).visits >= MIN_BEST_VISITS
                and value(best)
            ]
            if not joined:
                break
            top = max(
                joined,
                key=lambda b: (value(b), -b.columns * b.rows, -b.column, -b.row),
            )
            found.append(top)
            for column in range(top.column, top.column + top.columns):
                for row in range(top.row, top.row + top.rows):
                    left.pop((column, row), None)
        return found


def _joined(spots: Mapping[tuple[int, int], Spot], column: int, row: int) -> Best:
    """Two by two spots from this one on, cut to those with birds."""
    parts = {
        (c, r): spots[c, r]
        for c in (column, column + 1)
        for r in (row, row + 1)
        if (c, r) in spots
    }
    columns, rows = [c for c, _ in parts], [r for _, r in parts]
    weights = [max(1, len(spot.minutes)) for spot in parts.values()]
    best = Best(
        visits=sum(spot.visits for spot in parts.values()),
        hours=sum(
            spot.hours * weight
            for spot, weight in zip(parts.values(), weights, strict=True)
        )
        / sum(weights),
        column=min(columns),
        row=min(rows),
        columns=max(columns) - min(columns) + 1,
        rows=max(rows) - min(rows) + 1,
    )
    for spot in parts.values():
        best.minutes |= spot.minutes
        best.species += spot.species
    return best


def bird_map(
    view: MapView,
    intervals: Iterable[Mapping[str, Any]],
    birds: Iterable[Mapping[str, Any]],
    *,
    since: float | None = None,
    species: str | None = None,
) -> BirdMap:
    grid = Grid.of(view)
    stays = stays_of(intervals, since)
    poses = watched_poses(stays)
    hours = watched_hours(view, grid, poses)
    spots: dict[tuple[int, int], Spot] = {}
    for row, column in np.argwhere(hours > 0):
        place = int(column), int(row)
        if grid.original(view, place) == place:
            spots[place] = Spot(hours=float(hours[row, column]))
    sightings = sightings_of(view, birds, stays)
    places: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for seen in sightings:
        if seen.minute is None:
            continue
        place = grid.spot(view, seen.direction)
        places.setdefault(place, []).append(seen.direction)
        if not species or seen.species == species:
            spots.setdefault(place, Spot()).minutes.add(seen.minute)
    for place, watched in hours_at(view, poses, places).items():
        spots.setdefault(place, Spot()).hours = watched
    found: Counter[str] = Counter()
    for visit in visits_of(sightings):
        if visit.counted is None:
            continue
        found[visit.species] += 1
        if species and visit.species != species:
            continue
        spot = spots.setdefault(grid.spot(view, visit.counted.direction), Spot())
        spot.visits += 1
        spot.species[visit.species] += 1
    short = sum(1 for stay in stays if stay.watched > 0 and not stay.slices)
    return BirdMap(grid, spots, found, short)


def birds_at(
    view: MapView,
    birds: Iterable[Mapping[str, Any]],
    spot: tuple[int, int],
    size: tuple[int, int] = (1, 1),
) -> list[int]:
    """Detections with a measured position in these spots, newest first."""
    grid = Grid.of(view)
    column, row = grid.original(view, spot)
    found = []
    for seen in sightings_of(
        view, (b for b in birds if b["ptz_position_state"] == "known"), []
    ):
        c, r = grid.spot(view, seen.direction)
        if 0 <= c - column < size[0] and 0 <= r - row < size[1]:
            found.append(seen.detection_id)
    return found[::-1]
