"""False-alarm areas: when one is suggested, what it does, what stops it."""

from __future__ import annotations

import math
import random
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

places = pytest.importorskip("image_guided_ptz.places")

from core.ptz_map_alarms import AreaRefused, FalseAlarmAreas
from core.ptz_map_geometry import MapView
from core.ptz_map_regions import (
    SUGGEST_SHARE,
    Answer,
    Region,
    suggest,
    wilson_lower_bound,
)
from utils.db.connection import _init_schema
from utils.db.ptz_regions import (
    fetch_regions,
    fetch_unanswered_birds,
    merge_regions,
)

NOW = datetime(2026, 6, 1, 12, tzinfo=UTC)
VIEW = MapView(
    721.6, 800, 448, places.OverviewGeometry(-90.0, 20.0, 10.0, 1800, 600, 6, [])
)
HOME = (0.0, -8.0, 1.0)
LEAF = (0.45, 0.45, 0.05, 0.08)


def answers(no_bird: int, birds: int = 0, *, days: int = 5, at=(0.0, 0.0), size=5.0):
    return [
        Answer(
            at,
            size,
            index >= no_bird,
            f"202605{index % days + 10}",
            "2026-05-20",
            index,
        )
        for index in range(no_bird + birds)
    ]


# ------------------------------------------------------------------ the rule
def test_wilson_bound_matches_known_values():
    assert wilson_lower_bound(0, 0) == 0
    assert wilson_lower_bound(10, 10) == pytest.approx(0.7225, abs=1e-3)
    assert wilson_lower_bound(50, 100) == pytest.approx(0.4038, abs=1e-3)


@pytest.mark.parametrize(("birds", "needed"), [(0, 22), (1, 33), (2, 43)])
def test_number_of_answers_needed(birds, needed):
    assert not suggest(answers(needed - 1, birds))
    [found] = suggest(answers(needed, birds))
    assert (found.no_bird, found.birds) == (needed, birds)


def test_two_days_are_not_a_habit():
    assert not suggest(answers(60, days=2))
    assert suggest(answers(60, days=3))


@pytest.mark.parametrize("share", [0.75, 0.80, SUGGEST_SHARE, 0.90])
def test_result_holds_over_the_range_of_thresholds(share):
    """A leaf is found and a feeder is not, whatever the exact threshold."""
    rng = random.Random(3)

    def around(pan, tilt, wrong, count):
        return [
            Answer(
                (pan + rng.gauss(0, 0.7), tilt + rng.gauss(0, 0.7)),
                5 * rng.uniform(0.8, 1.25),
                rng.random() > wrong,
                f"202605{rng.randrange(10, 28)}",
                "2026-05-28",
                index,
            )
            for index in range(count)
        ]

    leaf = around(-20, -5, 0.99, 120)
    feeder = around(15, -10, 0.30, 300)
    mixed = around(40, -10, 0.60, 300)
    found = suggest(leaf + feeder + mixed, share=share)
    assert found and all(abs(s.region.pan + 20) < 4 for s in found)


def test_only_the_same_spot_and_size_count_together():
    spread = [
        answer
        for index in range(20)
        for answer in answers(1, at=(index * 7.0 - 70, 0.0))
    ]
    assert not suggest(spread)
    assert not suggest(answers(20, size=3.0) + answers(20, size=12.0))
    region = Region(0, 0, 5.0)
    assert region.contains((2.0, 1.0), 6.0)
    assert not region.contains((0.0, 0.0), 15.0), "a large bird before the leaf"
    assert region.contains((2.9, 0.0), 5.0) and not region.contains((3.1, 0.0), 5.0)


def scattered(spread: float, count: int, middle=(0.0, 0.0)) -> list[Answer]:
    rng = random.Random(1)
    found = []
    while len(found) < count:
        x, y = rng.uniform(-spread, spread), rng.uniform(-spread, spread)
        if math.hypot(x, y) <= spread:
            at = (middle[0] + x, middle[1] + y)
            found += [
                replace(a, day=f"202605{len(found) % 9 + 10}")
                for a in answers(1, at=at)
            ]
    return found


def test_swaying_branch_is_one_question():
    [found] = suggest(scattered(7.0, 150))
    assert found.region.radius_deg == 8.0 and found.no_bird > 130


@pytest.mark.parametrize("seed", range(20))
def test_leftovers_around_an_area_are_no_second_question(seed):
    """Neither beside the first suggestion nor after the owner's Yes or No."""
    rng = random.Random(seed)
    leaf = [
        replace(
            answer,
            direction=(rng.gauss(0, 1.5), rng.gauss(0, 1.5)),
            size_deg=5 * rng.lognormvariate(0, 0.15),
        )
        for answer in answers(400)
    ]
    [found] = suggest(leaf)
    assert suggest(leaf, [found.region]) == []


def test_other_causes_are_still_asked_about():
    """Away from a decided area, or of a clearly different size."""
    known = [Region(0.0, 0.0, 5.0)]
    assert not suggest(answers(40, at=(4.0, 0.0)), known)
    assert suggest(answers(40, at=(7.0, 0.0)), known)
    assert suggest(answers(40, at=(4.0, 0.0), size=12.0), known)


def test_narrow_cause_keeps_a_narrow_area():
    """A few stray false alarms around do not widen it."""
    [found] = suggest(answers(40) + scattered(8.0, 8))
    assert found.region.radius_deg == 3.0


def test_birds_without_an_answer_speak_against_an_area():
    """A feeder: some doubtful photos answered, many good ones never looked at."""
    good = [replace(a, answered_at=None) for a in answers(0, 12)]
    assert suggest(answers(30))
    assert not suggest(answers(30) + good)
    [found] = suggest(answers(60) + good[:2] + answers(0, 1))
    assert (found.no_bird, found.birds, found.unanswered) == (60, 1, 2)


def test_decided_areas_are_not_asked_again():
    [found] = suggest(answers(30))
    assert not suggest(answers(30), [found.region])


# ------------------------------------------------------------- with storage
class Site:
    def __init__(self, path, map_id="m1"):
        self.path = path
        self.now = NOW
        with self.connect() as conn:
            _init_schema(conn)
        self.areas = self.load(map_id)
        self.count = 0

    def load(self, map_id):
        return FalseAlarmAreas(
            map_id=map_id,
            view=VIEW,
            connect=self.connect,
            wall=lambda: self.now.timestamp(),
        )

    def connect(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return closing(conn)

    def answer(self, value, taken, **fields):
        """A photo and the owner's answer to it; returns the subject."""
        self.count += 1
        stamp = taken.strftime("%Y%m%d_%H%M%S_") + f"{self.count:06d}"
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO images (filename, timestamp, ptz_map_id, ptz_pan, "
                "ptz_tilt, ptz_zoom, ptz_position_state) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    f"{stamp}.jpg",
                    stamp,
                    fields.get("map_id", "m1"),
                    *fields.get("pose", HOME),
                    fields.get("state", "known"),
                ),
            )
            detection = conn.execute(
                "INSERT INTO detections (image_filename, bbox_x, bbox_y, bbox_w, "
                "bbox_h, od_class_name, status) VALUES (?, ?, ?, ?, ?, ?, 'active')",
                (f"{stamp}.jpg", *LEAF, fields.get("od", "bird")),
            ).lastrowid
            subject = conn.execute(
                "INSERT INTO label_subjects (scope, image_filename, detection_id, "
                "created_at) VALUES ('object', ?, ?, ?)",
                (f"{stamp}.jpg", detection, taken.isoformat()),
            ).lastrowid
            conn.commit()
        self.fact(subject, value)
        return subject

    def fact(self, subject, value, supersedes=None):
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO human_label_facts (schema_version, subject_id, fact_type, "
                "assertion_state, answer_value, context, source_kind, installation_id, app_version, created_at, "
                "supersedes_fact_id) VALUES "
                "(1, ?, 'bird_presence', ?, ?, 'normal_correction', 'test', 'i', '1', ?, ?)",
                (
                    subject,
                    "asserted" if value else "retracted",
                    value,
                    self.now.isoformat(),
                    supersedes,
                ),
            )
            conn.commit()

    def leaf(self, count=30, **fields):
        return [
            self.answer("absent", self.now - timedelta(days=1 + k % 5), **fields)
            for k in range(count)
        ]

    def accept(self):
        [suggestion] = self.areas.overview()["suggestions"]
        self.areas.decide(suggestion["key"], True)

    @property
    def states(self):
        return [area["state"] for area in self.areas.overview()["areas"]]


@pytest.fixture
def site(tmp_path):
    return Site(tmp_path / "images.db")


def test_new_station_has_nothing(site):
    site.areas.sync()
    assert site.areas.overview() == {"suggestions": [], "areas": []}
    assert site.areas.counts == {"suggested": 0, "paused": 0}
    assert not site.areas.any_active and not site.areas.covers(HOME, LEAF)


def test_suggestion_does_nothing_before_the_owner_agrees(site):
    site.leaf()
    site.areas.sync()
    assert site.areas.counts["suggested"] == 1
    assert not site.areas.covers(HOME, LEAF)
    site.accept()
    assert site.areas.covers(HOME, LEAF)
    assert not site.areas.covers(HOME, (0.1, 0.1, 0.05, 0.08))
    assert not site.areas.covers(HOME, (0.3, 0.3, 0.3, 0.4))
    assert site.areas.overview()["suggestions"] == []


def test_area_is_found_from_another_view_and_zoom(site):
    site.leaf()
    site.accept()
    [area] = site.areas.overview()["areas"]
    pan, tilt = VIEW.from_fraction(area["x"], area["y"])
    assert site.areas.covers((pan, tilt, 2.0), (0.45, 0.42, 0.10, 0.16))


def test_dismissed_suggestion_stays_dismissed_and_can_be_switched_on(site):
    site.leaf()
    [suggestion] = site.areas.overview()["suggestions"]
    site.areas.decide(suggestion["key"], False)
    site.leaf(20)
    result = site.areas.overview()
    assert result["suggestions"] == [] and site.states == ["off"]
    assert not site.areas.covers(HOME, LEAF)
    site.areas.switch(result["areas"][0]["id"], True)
    assert site.areas.covers(HOME, LEAF)


def test_confirmed_bird_pauses_until_the_owner_resumes(site):
    site.answer("present", site.now - timedelta(days=2))
    site.leaf(40)
    site.accept()
    site.areas.sync()
    assert site.states == ["active"], "an answer from before the decision"

    site.now += timedelta(hours=1)
    site.answer("present", site.now)
    site.areas.sync()
    assert site.states == ["paused"] and site.areas.counts["paused"] == 1
    assert not site.areas.covers(HOME, LEAF)

    site.now += timedelta(hours=1)
    site.areas.switch(site.areas.overview()["areas"][0]["id"], True)
    site.areas.sync()
    assert site.states == ["active"] and site.areas.covers(HOME, LEAF)


@pytest.mark.parametrize(
    "fields",
    [
        {"state": "estimated"},
        {"state": "pending"},
        {"state": "unknown"},
        {"map_id": "older"},
        {"od": "squirrel"},
    ],
)
def test_answers_that_are_no_evidence(site, fields):
    site.leaf(40, **fields)
    assert site.areas.overview()["suggestions"] == []


def test_undone_and_changed_answers_no_longer_count(site):
    subjects = site.leaf(22)
    site.areas.sync()
    assert site.areas.counts["suggested"] == 1
    site.fact(subjects[0], None, supersedes=1)
    site.areas.sync()
    assert site.areas.counts["suggested"] == 0


def test_old_answers_expire_and_a_quiet_area_is_pointed_out(site):
    site.leaf()
    site.accept()
    assert site.areas.overview()["areas"][0]["stale"] is False
    site.now += timedelta(days=190)
    [area] = site.areas.overview()["areas"]
    assert area["stale"] is True and area["state"] == "active"
    site.leaf(1)
    assert site.areas.overview()["areas"][0]["stale"] is False
    late = Site(site.path.with_name("late.db"))
    late.leaf()
    late.now += timedelta(days=190)
    assert late.areas.overview()["suggestions"] == []


def test_replaced_map_starts_without_areas_and_the_old_one_keeps_its_own(site):
    site.leaf()
    site.accept()
    area = site.areas.overview()["areas"][0]["id"]
    other = site.load("m2")
    assert other.overview() == {"suggestions": [], "areas": []}
    with pytest.raises(AreaRefused, match="area_gone"):
        other.switch(area, False)
    again = site.load("m1")
    again.sync()
    assert again.covers(HOME, LEAF)


def test_page_cannot_invent_an_area(site):
    site.leaf(5)
    with pytest.raises(AreaRefused, match="suggestion_gone"):
        site.areas.decide(1, True)
    with site.connect() as conn:
        assert fetch_regions(conn, "m1") == []


def test_hits_are_counted_from_the_stored_reason(site):
    site.leaf()
    site.accept()
    with site.connect() as conn:
        conn.execute(
            "UPDATE detections SET decision_reasons = '[\"FALSE_POSITIVE_REGION\"]' "
            "WHERE detection_id <= 3"
        )
        conn.commit()
    assert site.areas.overview()["areas"][0]["hits"] == 3


def test_restore_adds_areas_but_never_changes_a_decision(site, tmp_path):
    site.leaf()
    site.accept()
    target = Site(tmp_path / "new.db")
    with target.connect() as conn:
        conn.execute("ATTACH ? AS backup", (str(site.path),))
        assert merge_regions(conn) == 1
        conn.execute("UPDATE main.detection_regions SET state = 'off'")
        assert merge_regions(conn) == 0
        assert [row["state"] for row in fetch_regions(conn, "m1")] == ["off"]
        conn.execute("DROP TABLE backup.detection_regions")
        assert merge_regions(conn) == 0
        conn.commit()


def add_unanswered(site, count, *, days=1, status="active", state="confirmed"):
    with site.connect() as conn:
        for _ in range(count):
            site.count += 1
            taken = site.now - timedelta(days=days)
            stamp = taken.strftime("%Y%m%d_%H%M%S_") + f"{site.count:06d}"
            conn.execute(
                "INSERT INTO images (filename, timestamp, ptz_map_id, ptz_pan, "
                "ptz_tilt, ptz_zoom, ptz_position_state) "
                "VALUES (?, ?, 'm1', ?, ?, ?, 'known')",
                (f"{stamp}.jpg", stamp, *HOME),
            )
            conn.execute(
                "INSERT INTO detections (image_filename, bbox_x, bbox_y, bbox_w, "
                "bbox_h, od_class_name, decision_state, status) "
                "VALUES (?, ?, ?, ?, ?, 'bird', ?, ?)",
                (f"{stamp}.jpg", *LEAF, state, status),
            )
        conn.commit()


def test_unanswered_birds_count_against_a_suggestion_and_are_shown(site):
    site.leaf(40)
    # None of these says that a bird was here lately.
    add_unanswered(site, 30, days=200)
    add_unanswered(site, 30, status="rejected")
    add_unanswered(site, 30, state="uncertain")
    [suggestion] = site.areas.overview()["suggestions"]
    assert suggestion["unanswered"] == 0
    add_unanswered(site, 1)
    [suggestion] = site.areas.overview()["suggestions"]
    assert suggestion["unanswered"] == 1
    add_unanswered(site, 10)
    assert site.areas.overview()["suggestions"] == []


def test_unanswered_bird_never_pauses_an_area(site):
    site.leaf()
    site.accept()
    site.now += timedelta(hours=1)
    add_unanswered(site, 3, days=0)
    assert site.states == ["active"] and site.areas.covers(HOME, LEAF)


def test_wide_area_keeps_its_size(site):
    rng = random.Random(2)
    for index in range(150):
        pose = (rng.uniform(-6, 6), -8 + rng.uniform(-3, 3), 1.0)
        site.answer("absent", site.now - timedelta(days=1 + index % 5), pose=pose)
    site.accept()
    [area] = site.areas.overview()["areas"]
    again = site.load("m1")
    again.sync()
    assert area["radius_x"] * 180 > 3.5
    assert again.covers((0.0, -8.0, 1.0), LEAF)


def test_unanswered_birds_are_looked_up_by_index(site):
    """A busy year took 15 s when every photo scanned all answers."""
    statements = []
    with site.connect() as conn:
        conn.set_trace_callback(statements.append)
        fetch_unanswered_birds(conn, "m1", "20260101")
        conn.set_trace_callback(None)
        plan = [row[3] for row in conn.execute(f"EXPLAIN QUERY PLAN {statements[0]}")]
    assert not [step for step in plan if step.startswith("SCAN")], plan
