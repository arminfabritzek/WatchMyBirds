"""A hand-drawn box stays unchecked until the person checks it."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from core.canonical_dataset import _manual_object_readiness
from core.human_label_core import BBox, HumanLabelError, LabelProvenance
from core.manual_object_core import (
    ManualObjectDraft,
    create_manual_object,
    update_manual_object,
)
from utils.db.connection import _init_schema
from utils.restore import _merge_manual_objects

FILENAME = "20261217_101629_000001.jpg"


def _provenance(ref: str = "test") -> LabelProvenance:
    return LabelProvenance(
        installation_id="station-test",
        app_version="test",
        context="normal_correction",
        source_kind="watchmybirds_ui",
        source_ref=ref,
        created_at="2026-12-17T10:00:00+00:00",
    )


@pytest.fixture
def case(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, Path]]:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    _init_schema(conn)
    conn.execute(
        "INSERT INTO images(filename, timestamp) VALUES (?, ?)",
        (FILENAME, "20261217_101629"),
    )
    original = tmp_path / FILENAME
    original.write_bytes(b"original")
    yield conn, original
    conn.close()


def _draw(conn: sqlite3.Connection, original: Path) -> dict[str, object]:
    obj, created = create_manual_object(
        conn,
        ManualObjectDraft(FILENAME, BBox(0.4, 0.4, 0.2, 0.2), None, "quick-draw-001"),
        _provenance(),
        original_path=original,
        locale="DE",
    )
    assert created
    return obj


def _update(
    conn: sqlite3.Connection, original: Path, obj: dict[str, object], **changes
) -> dict[str, object]:
    result, _ = update_manual_object(
        conn,
        manual_object_id=int(obj["manual_object_id"]),
        image_filename=FILENAME,
        expected_revision=int(obj["revision"]),
        provenance=_provenance(),
        locale="DE",
        original_path=original,
        **changes,
    )
    return result


def _last_revision(conn: sqlite3.Connection) -> sqlite3.Row:
    return conn.execute(
        "SELECT * FROM manual_object_revisions ORDER BY manual_revision_id DESC"
    ).fetchone()


def test_a_newly_drawn_box_is_unchecked(case) -> None:
    conn, original = case
    obj = _draw(conn, original)

    assert obj["human_bbox_verdict"] is None
    assert _last_revision(conn)["bbox_verdict"] is None


def test_checking_the_box_is_its_own_audited_revision(case) -> None:
    conn, original = case
    obj = _draw(conn, original)

    checked = _update(
        conn, original, obj, bbox_verdict_supplied=True, bbox_verdict="suitable"
    )

    assert checked["human_bbox_verdict"] == "suitable"
    assert checked["revision"] == 2
    revision = _last_revision(conn)
    assert json.loads(revision["asserted_facts"]) == ["bbox_quality"]
    assert revision["bbox_verdict"] == "suitable"


def test_re_adjusting_a_checked_box_records_the_check_again(case) -> None:
    """The stored value stays the same, but the check is about the new box."""
    conn, original = case
    obj = _draw(conn, original)
    obj = _update(
        conn, original, obj, bbox_verdict_supplied=True, bbox_verdict="suitable"
    )

    _update(
        conn,
        original,
        obj,
        bbox=BBox(0.3, 0.3, 0.2, 0.2),
        bbox_verdict_supplied=True,
        bbox_verdict="suitable",
    )

    assert json.loads(_last_revision(conn)["asserted_facts"]) == [
        "bbox_geometry",
        "bbox_quality",
    ]


def test_adjusting_the_box_with_a_check_confirms_it(case) -> None:
    conn, original = case
    obj = _draw(conn, original)

    adjusted = _update(
        conn,
        original,
        obj,
        bbox=BBox(0.41, 0.42, 0.18, 0.2),
        bbox_verdict_supplied=True,
        bbox_verdict="suitable",
    )

    assert adjusted["human_bbox_verdict"] == "suitable"
    assert json.loads(_last_revision(conn)["asserted_facts"]) == [
        "bbox_geometry",
        "bbox_quality",
    ]


def test_a_new_geometry_without_a_check_is_unchecked_again(case) -> None:
    """The earlier check was about a different box."""
    conn, original = case
    obj = _draw(conn, original)
    obj = _update(
        conn, original, obj, bbox_verdict_supplied=True, bbox_verdict="suitable"
    )

    moved = _update(conn, original, obj, bbox=BBox(0.1, 0.1, 0.2, 0.2))

    assert moved["human_bbox_verdict"] is None


def test_a_species_change_keeps_the_box_check(case) -> None:
    conn, original = case
    obj = _draw(conn, original)
    obj = _update(
        conn, original, obj, bbox_verdict_supplied=True, bbox_verdict="suitable"
    )

    renamed = _update(
        conn, original, obj, species_supplied=True, species_key="Parus_major"
    )

    assert renamed["human_bbox_verdict"] == "suitable"


def test_the_check_can_be_taken_back(case) -> None:
    conn, original = case
    obj = _draw(conn, original)
    obj = _update(
        conn, original, obj, bbox_verdict_supplied=True, bbox_verdict="unsuitable"
    )

    cleared = _update(conn, original, obj, bbox_verdict_supplied=True)

    assert cleared["human_bbox_verdict"] is None
    assert cleared["revision"] == 3


def test_an_unknown_verdict_is_refused(case) -> None:
    conn, original = case
    obj = _draw(conn, original)

    with pytest.raises(HumanLabelError):
        _update(conn, original, obj, bbox_verdict_supplied=True, bbox_verdict="ok")


@pytest.mark.parametrize(
    ("verdict", "species_state", "od", "cls"),
    [
        (None, "identified", ["bbox_quality_unknown"], []),
        ("unsuitable", "identified", ["bbox_unsuitable"], []),
        ("suitable", "identified", [], []),
        ("suitable", "unknown", [], ["species_unknown"]),
    ],
)
def test_a_hand_drawn_box_trains_only_after_its_check(
    verdict: str | None, species_state: str, od: list[str], cls: list[str]
) -> None:
    """The box waits for its check; the species answer counts at once."""
    manual = {
        "bbox_verdict": verdict,
        "species_state": species_state,
        "species_key": "Parus_major" if species_state == "identified" else None,
    }

    assert _manual_object_readiness(manual) == {"od": od, "cls": cls}


_OLD_MANUAL_OBJECTS = """
CREATE TABLE manual_objects (
    manual_object_id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_filename TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    bbox_x REAL NOT NULL, bbox_y REAL NOT NULL,
    bbox_w REAL NOT NULL, bbox_h REAL NOT NULL,
    species_key TEXT, species_state TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
)"""
_OLD_MANUAL_REVISIONS = """
CREATE TABLE manual_object_revisions (
    manual_revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    manual_object_id INTEGER NOT NULL, revision INTEGER NOT NULL,
    operation TEXT NOT NULL, asserted_facts TEXT NOT NULL,
    bbox_x REAL NOT NULL, bbox_y REAL NOT NULL,
    bbox_w REAL NOT NULL, bbox_h REAL NOT NULL,
    species_key TEXT, species_state TEXT NOT NULL, context TEXT NOT NULL,
    source_kind TEXT NOT NULL, source_ref TEXT, installation_id TEXT NOT NULL,
    app_version TEXT NOT NULL, created_at TEXT NOT NULL
)"""


def _old_manual_rows(conn: sqlite3.Connection) -> None:
    conn.execute(
        """INSERT INTO manual_objects(image_filename,bbox_x,bbox_y,bbox_w,bbox_h,
           species_key,species_state,created_at,updated_at)
           VALUES (?,0.4,0.4,0.2,0.2,'Parus_major','identified','t0','t0')""",
        (FILENAME,),
    )
    conn.execute(
        """INSERT INTO manual_object_revisions(manual_object_id,revision,operation,
           asserted_facts,bbox_x,bbox_y,bbox_w,bbox_h,species_key,species_state,
           context,source_kind,installation_id,app_version,created_at)
           VALUES (1,1,'create','[]',0.4,0.4,0.2,0.2,'Parus_major','identified',
                   'normal_correction','watchmybirds_ui','old-station','0.5.18','t0')"""
    )


def test_an_upgraded_station_keeps_its_drawn_boxes_unchecked() -> None:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(_OLD_MANUAL_OBJECTS)
    conn.execute(_OLD_MANUAL_REVISIONS)
    _old_manual_rows(conn)

    _init_schema(conn)

    row = conn.execute("SELECT * FROM manual_objects").fetchone()
    assert "bbox_verdict" in row.keys()
    assert row["bbox_verdict"] is None
    assert "bbox_verdict" in _last_revision(conn).keys()


def test_restoring_an_older_backup_leaves_its_boxes_unchecked(
    case, tmp_path: Path
) -> None:
    conn, _ = case
    backup_path = tmp_path / "backup.db"
    backup = sqlite3.connect(backup_path)
    backup.execute(_OLD_MANUAL_OBJECTS)
    backup.execute(_OLD_MANUAL_REVISIONS)
    _old_manual_rows(backup)
    backup.commit()
    backup.close()
    conn.execute("ATTACH DATABASE ? AS backup", (str(backup_path),))

    mapping = _merge_manual_objects(conn, image_mapping={FILENAME: FILENAME})

    assert len(mapping) == 1
    row = conn.execute("SELECT * FROM manual_objects").fetchone()
    assert row["bbox_verdict"] is None
    assert _last_revision(conn)["bbox_verdict"] is None
