"""False-alarm areas of the camera map and the owner's answers they rest on."""

from __future__ import annotations

import sqlite3
from typing import Any

# Stored only when the area alone kept a bird from being counted.
AREA_REASON = "FALSE_POSITIVE_REGION"


def init_ptz_region_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS detection_regions (
            region_id INTEGER PRIMARY KEY AUTOINCREMENT,
            map_id TEXT NOT NULL,
            pan REAL NOT NULL,
            tilt REAL NOT NULL,
            size_deg REAL NOT NULL CHECK(size_deg > 0),
            radius_deg REAL NOT NULL CHECK(radius_deg > 0),
            state TEXT NOT NULL CHECK(state IN ('active', 'paused', 'off')),
            changed_at TEXT NOT NULL,
            no_bird_answers INTEGER NOT NULL,
            bird_answers INTEGER NOT NULL,
            example_detection_id INTEGER,
            UNIQUE(map_id, pan, tilt, size_deg)
        )
        """
    )


def held_by_area(decision_reasons: str | None) -> bool:
    """Whether nothing but a false-alarm area keeps this bird in Review."""
    return decision_reasons == f'["{AREA_REASON}"]'


def _dicts(cursor: sqlite3.Cursor) -> list[dict[str, Any]]:
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


def fetch_regions(conn: sqlite3.Connection, map_id: str) -> list[dict[str, Any]]:
    return _dicts(
        conn.execute(
            "SELECT * FROM detection_regions WHERE map_id = ? ORDER BY region_id",
            (map_id,),
        )
    )


def add_region(conn: sqlite3.Connection, region: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT OR IGNORE INTO detection_regions (
            map_id, pan, tilt, size_deg, radius_deg, state, changed_at,
            no_bird_answers, bird_answers, example_detection_id
        ) VALUES (
            :map_id, :pan, :tilt, :size_deg, :radius_deg, :state, :changed_at,
            :no_bird_answers, :bird_answers, :example_detection_id
        )
        """,
        region,
    )
    conn.commit()


def set_region_state(
    conn: sqlite3.Connection, map_id: str, region_id: int, state: str, changed_at: str
) -> bool:
    cursor = conn.execute(
        "UPDATE detection_regions SET state = ?, changed_at = ? "
        "WHERE region_id = ? AND map_id = ?",
        (state, changed_at, region_id, map_id),
    )
    conn.commit()
    return cursor.rowcount > 0


def last_answer_id(conn: sqlite3.Connection) -> int:
    """Grows with every answer and every undone answer."""
    return int(
        conn.execute(
            "SELECT COALESCE(MAX(fact_id), 0) FROM human_label_facts"
        ).fetchone()[0]
    )


_VIEW = """d.detection_id, d.od_class_name, d.bbox_x, d.bbox_y, d.bbox_w, d.bbox_h,
    d.thumbnail_path, i.timestamp, i.ptz_pan, i.ptz_tilt, i.ptz_zoom"""


def fetch_presence_answers(
    conn: sqlite3.Connection, map_id: str
) -> list[dict[str, Any]]:
    """The owner's current "bird" and "no bird" answers with a measured position.

    Visitors' answers live in a table of their own, and moving a photo to the
    trash is no answer, so neither appears here.
    """
    return _dicts(
        conn.execute(
            f"""
            SELECT {_VIEW}, f.answer_value, f.created_at
              FROM images i
              CROSS JOIN detections d ON d.image_filename = i.filename
              CROSS JOIN label_subjects s
                ON s.detection_id = d.detection_id AND s.scope = 'object'
              CROSS JOIN human_label_facts f ON f.subject_id = s.subject_id
             WHERE i.ptz_map_id = ? AND i.ptz_position_state = 'known'
               AND i.ptz_pan IS NOT NULL
               AND f.fact_type = 'bird_presence' AND f.assertion_state = 'asserted'
               AND NOT EXISTS (
                   SELECT 1 FROM human_label_facts later
                    WHERE later.supersedes_fact_id = f.fact_id
               )
             ORDER BY i.timestamp, d.detection_id
            """,
            (map_id,),
        )
    )


def fetch_unanswered_birds(
    conn: sqlite3.Connection, map_id: str, since: str
) -> list[dict[str, Any]]:
    """Birds that count without the owner ever having answered, from ``since``."""
    # Join order and scope lead to the index; else every photo scans all answers.
    return _dicts(
        conn.execute(
            f"""
            SELECT {_VIEW}
              FROM images i
              CROSS JOIN detections d ON d.image_filename = i.filename
             WHERE i.ptz_map_id = ? AND i.ptz_position_state = 'known'
               AND i.ptz_pan IS NOT NULL AND i.timestamp >= ?
               AND d.status = 'active' AND d.decision_state = 'confirmed'
               AND COALESCE(d.od_class_name, 'bird') = 'bird'
               AND NOT EXISTS (
                   SELECT 1 FROM label_subjects s
                     CROSS JOIN human_label_facts f ON f.subject_id = s.subject_id
                    WHERE s.detection_id = d.detection_id AND s.scope = 'object'
               )
            """,
            (map_id, since),
        )
    )


def fetch_region_hits(conn: sqlite3.Connection, map_id: str) -> list[dict[str, Any]]:
    """Detections an active area sent to Review."""
    return _dicts(
        conn.execute(
            f"""
            SELECT {_VIEW}
              FROM images i
              CROSS JOIN detections d ON d.image_filename = i.filename
             WHERE i.ptz_map_id = ? AND i.ptz_position_state = 'known'
               AND i.ptz_pan IS NOT NULL
               AND d.decision_reasons LIKE '%FALSE_POSITIVE_REGION%'
            """,
            (map_id,),
        )
    )


def merge_regions(conn: sqlite3.Connection) -> int:
    """Copy areas from an attached ``backup`` database; what is here stays."""
    exists = conn.execute(
        "SELECT 1 FROM backup.sqlite_master "
        "WHERE type = 'table' AND name = 'detection_regions'"
    ).fetchone()
    if not exists:
        return 0
    # Detections get new ids in a restore; the example picture is only a hint.
    return conn.execute(
        """
        INSERT OR IGNORE INTO main.detection_regions (
            map_id, pan, tilt, size_deg, radius_deg, state, changed_at,
            no_bird_answers, bird_answers, example_detection_id
        )
        SELECT map_id, pan, tilt, size_deg, radius_deg, state, changed_at,
               no_bird_answers, bird_answers, NULL
          FROM backup.detection_regions
        """
    ).rowcount


def fetch_thumbnails(
    conn: sqlite3.Connection, detection_ids: list[int]
) -> dict[int, str]:
    if not detection_ids:
        return {}
    marks = ",".join("?" for _ in detection_ids)
    return dict(
        conn.execute(
            "SELECT detection_id, thumbnail_path FROM detections "
            f"WHERE thumbnail_path IS NOT NULL AND detection_id IN ({marks})",
            detection_ids,
        ).fetchall()
    )
