"""Where the camera looked: map position per photo and per watched view.

Positions are only comparable within one camera map, so every row carries the
map id (a hash of the map file). Rows of an older map stay, but never mix.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from typing import Any

PHOTO_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S_%f"

# ``pending``: the photo's view was not located yet when it was saved.
POSITION_STATES = ("known", "estimated", "unknown", "pending")


def init_ptz_view_schema(conn: sqlite3.Connection) -> None:
    from utils.db.connection import _ensure_column_on_table

    _ensure_column_on_table(conn, "images", "ptz_map_id", "TEXT")
    _ensure_column_on_table(conn, "images", "ptz_position_state", "TEXT")
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_images_ptz_map
        ON images(ptz_map_id, ptz_position_state, timestamp)
        WHERE ptz_map_id IS NOT NULL
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ptz_view_intervals (
            interval_id INTEGER PRIMARY KEY AUTOINCREMENT,
            map_id TEXT NOT NULL,
            started_at TEXT NOT NULL,
            ended_at TEXT NOT NULL,
            pan REAL,
            tilt REAL,
            zoom REAL,
            state TEXT NOT NULL CHECK(state IN ('known', 'estimated', 'unknown')),
            detector_seconds REAL NOT NULL DEFAULT 0 CHECK(detector_seconds >= 0),
            following INTEGER NOT NULL DEFAULT 0 CHECK(following IN (0, 1)),
            UNIQUE(map_id, started_at)
        )
        """
    )


def _utc_iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).isoformat()


def _photo_timestamp(epoch: float) -> str:
    # Photo names and timestamps use the station's local time.
    return datetime.fromtimestamp(epoch).strftime(PHOTO_TIMESTAMP_FORMAT)


def save_view_interval(
    conn: sqlite3.Connection,
    *,
    map_id: str,
    started: float,
    ended: float,
    pose: tuple[float, float, float] | None,
    state: str,
    detector_seconds: float,
    following: bool,
) -> None:
    """Insert or extend the interval that began at ``started``."""
    pan, tilt, zoom = pose or (None, None, None)
    conn.execute(
        """
        INSERT INTO ptz_view_intervals (
            map_id, started_at, ended_at, pan, tilt, zoom, state,
            detector_seconds, following
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(map_id, started_at) DO UPDATE SET
            ended_at = excluded.ended_at,
            pan = excluded.pan,
            tilt = excluded.tilt,
            zoom = excluded.zoom,
            state = excluded.state,
            detector_seconds = excluded.detector_seconds,
            following = excluded.following
        """,
        (
            map_id,
            _utc_iso(started),
            _utc_iso(ended),
            pan,
            tilt,
            zoom,
            state,
            max(0.0, detector_seconds),
            int(following),
        ),
    )
    conn.commit()


def resolve_pending_photos(
    conn: sqlite3.Connection,
    *,
    map_id: str,
    started: float,
    ended: float,
    pose: tuple[float, float, float] | None,
    state: str,
    measured_at: float | None,
) -> int:
    """Give the photos of one still view the position measured after they were saved."""
    pan, tilt, zoom = pose or (None, None, None)
    cursor = conn.execute(
        """
        UPDATE images
           SET ptz_pan = ?, ptz_tilt = ?, ptz_zoom = ?,
               ptz_position_at = ?, ptz_position_state = ?
         WHERE ptz_map_id = ? AND ptz_position_state = 'pending'
           AND timestamp >= ? AND timestamp <= ?
        """,
        (
            pan,
            tilt,
            zoom,
            _utc_iso(measured_at) if measured_at is not None else None,
            state,
            map_id,
            _photo_timestamp(started),
            _photo_timestamp(ended),
        ),
    )
    conn.commit()
    return cursor.rowcount


def expire_pending_photos(conn: sqlite3.Connection, *, before: float) -> int:
    """Photos nobody can locate any more (app restart, view long gone)."""
    cursor = conn.execute(
        """
        UPDATE images SET ptz_position_state = 'unknown'
         WHERE ptz_map_id IS NOT NULL AND ptz_position_state = 'pending'
           AND timestamp < ?
        """,
        (_photo_timestamp(before),),
    )
    conn.commit()
    return cursor.rowcount


def merge_view_intervals(conn: sqlite3.Connection) -> int:
    """Copy intervals from an attached ``backup`` database; repeats add nothing."""
    exists = conn.execute(
        "SELECT 1 FROM backup.sqlite_master "
        "WHERE type = 'table' AND name = 'ptz_view_intervals'"
    ).fetchone()
    if not exists:
        return 0
    columns = (
        "map_id, started_at, ended_at, pan, tilt, zoom, state, "
        "detector_seconds, following"
    )
    cursor = conn.execute(
        f"INSERT OR IGNORE INTO main.ptz_view_intervals ({columns}) "
        f"SELECT {columns} FROM backup.ptz_view_intervals"
    )
    return cursor.rowcount


def fetch_view_intervals(
    conn: sqlite3.Connection, map_id: str, since: float | None = None
) -> list[dict[str, Any]]:
    """Watched views of one map, oldest first; with ``since`` those that ended later."""
    cursor = conn.execute(
        "SELECT * FROM ptz_view_intervals WHERE map_id = ? AND ended_at >= ? "
        "ORDER BY started_at",
        (map_id, "" if since is None else _utc_iso(since)),
    )
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


def fetch_map_birds(
    conn: sqlite3.Connection, map_id: str, since: float | None = None
) -> list[dict[str, Any]]:
    """Birds the station shows, photographed with this map in use, oldest first.

    Hand-drawn birds are left out: the detector missed them, so they say nothing
    about how often it finds birds at a spot.
    """
    from utils.db.browse import browse_source

    states = ", ".join(f"'{state}'" for state in POSITION_STATES)
    cursor = conn.execute(
        f"""
        SELECT i.filename, i.timestamp, i.ptz_pan, i.ptz_tilt, i.ptz_zoom,
               i.ptz_position_state, d.detection_id,
               d.bbox_x, d.bbox_y, d.bbox_w, d.bbox_h, o.species_key
          FROM images i
          CROSS JOIN {browse_source(conn)} o ON o.image_filename = i.filename
          CROSS JOIN detections d ON d.detection_id = o.detection_id
         WHERE i.ptz_map_id = ? AND i.ptz_position_state IN ({states})
           AND i.timestamp >= ? AND o.active AND (o.admitted OR o.unknown_bird)
         ORDER BY i.timestamp, d.detection_id
        """,
        (map_id, "" if since is None else _photo_timestamp(since)),
    )
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]
