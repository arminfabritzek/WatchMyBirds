"""Fair bird statistics on the camera map."""

from __future__ import annotations

import itertools
import random
import sqlite3
from bisect import bisect_left
from dataclasses import replace
from datetime import UTC, datetime

import pytest

pytest.importorskip("image_guided_ptz")

from image_guided_ptz.places import OverviewGeometry

from core.ptz_map_geometry import MapView
from core.ptz_map_stats import (
    MIN_BEST_VISITS,
    Grid,
    bird_map,
    birds_at,
    photo_epoch,
    stays_of,
)

VIEW = MapView(721.6, 800, 448, OverviewGeometry(-90.0, 20.0, 10.0, 1800, 600, 6, []))
HOUR = 3600.0
T0 = datetime(2026, 5, 4, 6, 0).timestamp()
LEFT, RIGHT = (-55.0, -5.0, 1.0), (45.0, -5.0, 1.0)  # views that do not overlap
MIDDLE = (0.48, 0.48, 0.04, 0.04)


def iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).isoformat()


def interval(pose, start, seconds, *, following=0, state="known", watched=None):
    return {
        "started_at": iso(start),
        "ended_at": iso(start + seconds),
        "pan": pose[0],
        "tilt": pose[1],
        "zoom": pose[2],
        "state": state,
        "detector_seconds": seconds if watched is None else watched,
        "following": following,
    }


_ids = iter(range(1, 10**9))


def bird(pose, at, *, species="Parus_major", box=MIDDLE, state="known"):
    stamp = datetime.fromtimestamp(at).strftime("%Y%m%d_%H%M%S_%f")
    return {
        "filename": f"{stamp}.jpg",
        "timestamp": stamp,
        "ptz_pan": pose[0],
        "ptz_tilt": pose[1],
        "ptz_zoom": pose[2],
        "ptz_position_state": state,
        "detection_id": next(_ids),
        "bbox_x": box[0],
        "bbox_y": box[1],
        "bbox_w": box[2],
        "bbox_h": box[3],
        "species_key": species,
    }


def spot_of(result, pose):
    return result.spots[result.grid.spot(VIEW, pose[:2])]


class Garden:
    """Birds come to every spot equally often, whether the camera looks or not."""

    def __init__(self, hours: float, per_hour: float, seed: int) -> None:
        self.random = random.Random(seed)
        self.end = T0 + hours * HOUR
        self.presence = {pose: self._visits(per_hour) for pose in (LEFT, RIGHT)}

    def _visits(self, per_hour: float) -> list[tuple[float, float]]:
        found, at = [], T0
        while (at := at + self.random.expovariate(per_hour / HOUR)) < self.end:
            found.append((at, at + self.random.uniform(20, 240)))
        return found

    def photos(self, pose, start, end) -> list[dict]:
        """What the station photographs of the birds while it looks there."""
        visits, found = self.presence[pose], []
        # Nobody stays longer than 240 s.
        index = bisect_left(visits, (start - 240, 0))
        for first, last in itertools.takewhile(
            lambda v: v[0] < end, itertools.islice(visits, index, None)
        ):
            at = max(first, start) + self.random.uniform(0.5, 4)
            while at < min(last, end):
                found.append(bird(pose, at))
                at += self.random.uniform(15, 40)
        return found


def patrolled(garden: Garden, every: float, stay: float):
    """The camera rests at LEFT and looks at RIGHT for a short time only."""
    intervals, birds, at = [], [], T0
    while at < garden.end:
        for pose, seconds in ((LEFT, every - stay), (RIGHT, stay)):
            intervals.append(interval(pose, at, seconds))
            birds += garden.photos(pose, at, at + seconds)
            at += seconds + 20  # the drive
    return intervals, sorted(birds, key=lambda row: row["timestamp"])


@pytest.mark.parametrize("per_hour", [0.5, 2.0, 10.0, 40.0])
@pytest.mark.parametrize("stay", [60.0, 120.0, 300.0])
def test_same_bird_rate_with_very_unequal_watch_time_gives_equal_results(
    per_hour, stay
):
    """Quiet and busy spots, short and long looks: always the same answer."""
    garden = Garden(min(6000, 6000 / per_hour + 400), per_hour, seed=7)
    result = bird_map(VIEW, *patrolled(garden, every=900.0, stay=stay))
    home, visited = spot_of(result, LEFT), spot_of(result, RIGHT)
    if stay == 60:
        assert home.hours > 12 * visited.hours, "the watch time must be very unequal"
    assert home.rate == pytest.approx(visited.rate, rel=0.15)


def test_a_busier_spot_always_reads_higher():
    rates = []
    for per_hour in (0.5, 2.0, 5.0, 10.0, 20.0, 40.0):
        garden = Garden(300, per_hour, seed=3)
        result = bird_map(VIEW, *patrolled(garden, every=900.0, stay=60.0))
        rates.append(spot_of(result, LEFT).rate)
    assert rates == sorted(rates) and rates[-1] > 40


def test_a_minute_counts_once_and_the_rest_of_a_stay_not_at_all():
    intervals = [interval(LEFT, T0, 150)]
    birds = [bird(LEFT, T0 + at) for at in (1, 20, 40, 130)]
    birds.append(bird(LEFT, T0 + 41, species="Corvus_corone"))
    spot = spot_of(bird_map(VIEW, intervals, birds), LEFT)
    assert len(spot.minutes) == 1 and spot.hours == pytest.approx(2 / 60)
    assert spot.rate == pytest.approx(30)
    for species in ("Parus_major", "Corvus_corone"):
        one = spot_of(bird_map(VIEW, intervals, birds, species=species), LEFT)
        assert len(one.minutes) == 1 and one.hours == spot.hours


def test_looks_under_a_minute_are_left_out_and_reported():
    # A view starts once the picture rests, so a stop of one minute is stored shorter.
    intervals = [interval(LEFT, T0, 45), interval(LEFT, T0 + 900, 57.5)]
    birds = [bird(LEFT, T0 + 5), bird(LEFT, T0 + 910)]
    result = bird_map(VIEW, intervals, birds)
    spot = spot_of(result, LEFT)
    assert result.short_looks == 1
    assert (len(spot.minutes), spot.visits) == (1, 2)
    assert spot.hours == pytest.approx(57.5 / HOUR)
    assert spot.rate == 60


def test_time_without_a_detector_is_not_watched():
    """Night within one long stay."""
    intervals = [interval(LEFT, T0, 10 * HOUR, watched=5 * HOUR)]
    spot = spot_of(bird_map(VIEW, intervals, [bird(LEFT, T0 + 90)]), LEFT)
    assert spot.hours == pytest.approx(5)


@pytest.mark.parametrize("edge", [0.03, 0.10, 0.5, 0.97])
def test_feeder_at_the_edge_of_the_picture_reads_like_one_in_the_middle(edge):
    """Its spot is only partly in the picture, but the feeder always is."""
    box = (edge - 0.02, 0.48, 0.04, 0.04)
    intervals = [interval(LEFT, T0, 10 * HOUR)]
    birds = [bird(LEFT, T0 + 600 * k + 5, box=box) for k in range(60)]
    [spot] = [s for s in bird_map(VIEW, intervals, birds).spots.values() if s.visits]
    assert spot.hours == pytest.approx(10)
    assert spot.rate == pytest.approx(6)


def test_spot_seen_by_two_views_counts_the_hours_of_both():
    close = (LEFT[0], LEFT[1], 4.0)
    away = (LEFT[0] + 20, LEFT[1], 4.0)  # the zoomed picture misses the feeder
    intervals = [
        interval(LEFT, T0, HOUR),
        interval(close, T0 + 2 * HOUR, HOUR),
        interval(away, T0 + 4 * HOUR, HOUR),
    ]
    birds = [bird(LEFT, T0 + 30), bird(close, T0 + 2 * HOUR + 30)]
    spot = spot_of(bird_map(VIEW, intervals, birds), LEFT)
    assert spot.hours == pytest.approx(2) and len(spot.minutes) == 2


def test_empty_spot_half_in_the_picture_is_half_watched():
    result = bird_map(VIEW, [interval(LEFT, T0, 10 * HOUR)], [])
    hours = {round(spot.hours, 2) for spot in result.spots.values()}
    assert max(hours) == 10 and any(0 < value < 9 for value in hours)
    zoomed = bird_map(VIEW, [interval((*LEFT[:2], 3.0), T0, 10 * HOUR)], [])
    assert len(zoomed.spots) < len(result.spots) / 3


def test_spot_is_about_five_degrees_wide_on_every_map():
    for width in (900, 1760, 4220):
        view = replace(
            VIEW, overview=OverviewGeometry(-130.0, 20.0, 8.0, width, 640, 86, [])
        )
        assert width / 8.0 / Grid.of(view).columns == pytest.approx(5, abs=0.2)


def test_photo_after_a_stay_belongs_to_no_stay():
    intervals = [interval(LEFT, T0, 600), interval(LEFT, T0 + HOUR, 600)]
    result = bird_map(VIEW, intervals, [bird(LEFT, T0 + 1200)])
    assert not any(spot.visits or spot.minutes for spot in result.spots.values())


def test_bird_hopping_beside_the_feeder_is_one_visit():
    """5 degrees to the side, within the visit."""
    beside = (MIDDLE[0] + 0.08, *MIDDLE[1:])
    birds = [bird(LEFT, T0 + 100), bird(LEFT, T0 + 140, box=beside)]
    result = bird_map(VIEW, [interval(LEFT, T0, HOUR)], birds)
    assert result.species == {"Parus_major": 1}


def visits(pose, count, *, start=T0, box=MIDDLE):
    return [bird(pose, start + 400 * k + 5, box=box) for k in range(count)]


def test_best_spots_need_more_than_a_lucky_visit():
    intervals = [interval(LEFT, T0, 2 * HOUR), interval(RIGHT, T0 + 3 * HOUR, 2 * HOUR)]
    birds = visits(LEFT, MIN_BEST_VISITS) + visits(
        RIGHT, MIN_BEST_VISITS - 1, start=T0 + 3 * HOUR
    )
    result = bird_map(VIEW, intervals, birds)
    [best] = result.best(lambda spot: spot.rate, 5)
    assert best.visits == MIN_BEST_VISITS
    assert (best.column, best.row) == result.grid.spot(VIEW, LEFT[:2])


def test_feeder_on_the_corner_of_four_spots_is_one_best_spot():
    grid = Grid.of(VIEW)
    column, row = grid.spot(VIEW, LEFT[:2])
    corner = (*VIEW.from_fraction(column / grid.columns, row / grid.rows), 1.0)
    birds = []
    for index in range(20):
        dx, dy = (0.02, 0.02, -0.02, -0.02)[index % 4], (0.03, -0.03)[index % 2]
        box = (MIDDLE[0] + dx, MIDDLE[1] + dy, *MIDDLE[2:])
        birds += [bird(corner, T0 + 400 * index + 5, box=box)]
    result = bird_map(VIEW, [interval(corner, T0, 3 * HOUR)], birds)
    parts = [spot for spot in result.spots.values() if spot.visits]
    assert len(parts) > 1
    [best] = result.best(lambda spot: spot.rate, 5)
    assert (best.visits, len(best.minutes)) == (20, 20)
    assert best.rate == pytest.approx(20 / 3)
    ids = birds_at(VIEW, birds, (best.column, best.row), size=(best.columns, best.rows))
    assert len(ids) == 20


def test_seam_of_a_full_turn_shows_one_feeder_not_two():
    view = MapView(
        721.6, 800, 448, OverviewGeometry(-211.0, 20.0, 10.0, 4220, 600, 20, [])
    )
    one, other = (-179.0, -5.0, 1.0), (179.0, -5.0, 1.0)
    intervals = [interval(one, T0, HOUR), interval(other, T0 + 2 * HOUR, HOUR)]
    birds = [bird(one, T0 + 30), bird(other, T0 + 2 * HOUR + 30)]
    result = bird_map(view, intervals, birds)
    grid = result.grid
    assert grid.spot(view, (170.0, -5.0)) == grid.spot(view, (-190.0, -5.0))
    assert max(column for column, _ in result.spots) * 5 <= 361
    for spot in (s for s in result.spots.values() if s.visits):
        assert spot.hours == pytest.approx(2)
    middle = grid.middle(view, (grid.columns - 1, 3))
    copy = grid.original(view, (grid.columns - 1, 3))
    assert middle[0] - grid.middle(view, copy)[0] == pytest.approx(360, abs=5)


def test_following_creates_no_hotspot():
    """The bird is first seen at the edge of the overview, then the camera
    follows it and takes many photos somewhere else."""
    close = (-20.0, -5.0, 1.0)
    edge = (0.94, 0.48, 0.04, 0.04)
    intervals, birds = [], []
    for hour in range(10):
        start = T0 + hour * HOUR
        intervals += [
            interval(LEFT, start, 1800),
            interval(close, start + 1810, 900, following=1),
            interval(LEFT, start + 2720, 800),
        ]
        birds.append(bird(LEFT, start + 1795, box=edge))
        birds += [bird(close, start + 1815 + 20 * i) for i in range(40)]
    result = bird_map(VIEW, intervals, birds)
    assert sum(spot.visits for spot in result.spots.values()) == 10
    [(_, spot)] = [item for item in result.spots.items() if item[1].visits]
    assert len(spot.minutes) == 10
    assert spot.hours == pytest.approx(10 * (1800 + 780) / HOUR)
    unseen = result.spots.get(result.grid.spot(VIEW, (5.0, -5.0)))
    assert unseen is None, "time while following is not watch time"


def test_estimated_position_keeps_a_visit_going_but_is_never_counted():
    intervals = [
        interval(LEFT, T0, HOUR),
        interval(RIGHT, T0 + 2 * HOUR, HOUR, state="estimated"),
    ]
    birds = [
        bird(LEFT, T0 + 100),
        bird(LEFT, T0 + 250, state="estimated"),
        bird(LEFT, T0 + 400),
        bird(RIGHT, T0 + 2 * HOUR + 60, state="estimated"),
    ]
    result = bird_map(VIEW, intervals, birds)
    assert sum(spot.visits for spot in result.spots.values()) == 1
    assert result.grid.spot(VIEW, RIGHT[:2]) not in result.spots


def test_photos_without_a_position_are_not_guessed():
    lost = {**bird(LEFT, T0 + 60, state="unknown"), "ptz_pan": None}
    result = bird_map(VIEW, [interval(LEFT, T0, HOUR)], [lost])
    assert not any(spot.visits for spot in result.spots.values())


def test_a_new_bird_after_a_pause_and_another_species_are_visits_of_their_own():
    birds = [
        bird(LEFT, T0 + 100),
        bird(LEFT, T0 + 160),
        bird(LEFT, T0 + 165, species="Corvus_corone"),
        bird(LEFT, T0 + 170, species="Unknown_species"),
        bird(LEFT, T0 + 700),
    ]
    result = bird_map(VIEW, [interval(LEFT, T0, HOUR)], birds)
    assert result.species == {"Parus_major": 2, "Corvus_corone": 1}
    crows = bird_map(VIEW, [interval(LEFT, T0, HOUR)], birds, species="Corvus_corone")
    assert spot_of(crows, LEFT).visits == 1
    assert crows.species == result.species, "the choice of species stays complete"


@pytest.mark.parametrize("minimum", [0.5, 1.0, 2.0, 4.0])
def test_ranking_does_not_depend_on_the_minimum_watch_time(minimum):
    rng = random.Random(3)
    poses = {(-60.0, -5.0, 1.0): 0.5, (0.0, -5.0, 1.0): 3.0, (60.0, -5.0, 1.0): 1.2}
    intervals, birds = [], []
    at = T0
    for _ in range(12):
        for pose, per_hour in poses.items():
            intervals.append(interval(pose, at, 2 * HOUR))
            birds += [
                bird(pose, at + 20 + rng.random() * 7000)
                for _ in range(round(2 * per_hour))
            ]
            at += 2 * HOUR + 60
    birds.sort(key=lambda row: row["timestamp"])
    result = bird_map(VIEW, intervals, birds)
    compared = {
        place: spot.rate
        for place, spot in result.spots.items()
        if spot.hours >= minimum and spot.visits
    }
    ranked = sorted(compared, key=compared.get, reverse=True)
    assert ranked == [
        result.grid.spot(VIEW, pose[:2])
        for pose in sorted(poses, key=poses.get, reverse=True)
    ]


def test_period_cuts_a_long_view_and_joins_short_interruptions():
    day = 24 * HOUR
    [stay] = stays_of(
        [interval(LEFT, T0, 10 * day, watched=5 * day)], since=T0 + 8 * day
    )
    assert stay.watched == pytest.approx(day)
    parts = [interval(LEFT, T0, 100), interval((-54.8, -5, 1), T0 + 108, 100)]
    assert len(stays_of(parts)) == 1
    parts[1] = interval(LEFT, T0 + 200, 100)
    assert len(stays_of(parts)) == 2


def test_dead_detector_and_empty_station_give_nothing():
    assert bird_map(VIEW, [], []).spots == {}
    assert bird_map(VIEW, [interval(LEFT, T0, HOUR, watched=0)], []).spots == {}


def test_photos_of_a_spot_come_newest_first():
    birds = [bird(LEFT, T0 + 10), bird(RIGHT, T0 + 20), bird(LEFT, T0 + 30)]
    spot = Grid.of(VIEW).spot(VIEW, LEFT[:2])
    assert birds_at(VIEW, birds, spot) == [
        birds[2]["detection_id"],
        birds[0]["detection_id"],
    ]


def test_photo_time_is_read_as_local_time():
    assert photo_epoch("20260504_060000_250000") == pytest.approx(T0 + 0.25)


def test_two_maps_stay_separate_and_hidden_birds_do_not_count(tmp_path):
    from utils.db.connection import _init_schema
    from utils.db.ptz_views import fetch_map_birds, fetch_view_intervals

    conn = sqlite3.connect(tmp_path / "images.db")
    conn.row_factory = sqlite3.Row
    _init_schema(conn)
    for number, (map_id, decision, status) in enumerate(
        [
            ("old", "confirmed", "active"),
            ("new", "confirmed", "active"),
            ("new", "uncertain", "active"),
            ("new", "confirmed", "rejected"),
        ]
    ):
        row = bird(LEFT, T0 + number)
        conn.execute(
            "INSERT INTO images (filename, timestamp, ptz_map_id, ptz_pan, ptz_tilt, "
            "ptz_zoom, ptz_position_state) VALUES (?, ?, ?, -55, -5, 1, 'known')",
            (row["filename"], row["timestamp"], map_id),
        )
        conn.execute(
            "INSERT INTO detections (detection_id, image_filename, bbox_x, bbox_y, "
            "bbox_w, bbox_h, od_class_name, decision_state, status) "
            "VALUES (?, ?, .4, .4, .1, .1, 'bird', ?, ?)",
            (number + 1, row["filename"], decision, status),
        )
        conn.execute(
            "INSERT INTO classifications (detection_id, cls_class_name, "
            "cls_confidence, rank) VALUES (?, 'Parus_major', .9, 1)",
            (number + 1,),
        )
    assert [b["detection_id"] for b in fetch_map_birds(conn, "old")] == [1]
    assert [b["detection_id"] for b in fetch_map_birds(conn, "new")] == [2]
    assert fetch_map_birds(conn, "new", since=T0 + HOUR) == []
    assert fetch_view_intervals(conn, "new") == []
    conn.close()
