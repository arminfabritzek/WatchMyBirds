"""Nightly Best of Species snapshot: species statistics and photo keys only."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from config import get_config
from utils.db.connection import closing_connection
from utils.db.detections import fetch_species_board_snapshot
from utils.path_manager import PathManager

VERSION = 1
FRAMES_PER_SPECIES = 20
VISITED_SPECIES = 12


def snapshot_path() -> Path:
    return PathManager(
        str(get_config()["OUTPUT_DIR"])
    ).get_species_board_snapshot_path()


def _database_identity() -> int | None:
    # A restored or recovered database is a new file whose photo keys name
    # other photos, so its snapshot must not be reused.
    try:
        path = PathManager(str(get_config()["OUTPUT_DIR"])).get_database_path()
        return path.stat().st_ino
    except OSError:
        return None


def build(conn: sqlite3.Connection) -> dict[str, Any]:
    return {
        "version": VERSION,
        "created_at": datetime.now(tz=UTC).isoformat(),
        "database": _database_identity(),
        "species": fetch_species_board_snapshot(
            conn,
            frames_per_species=FRAMES_PER_SPECIES,
            visited_limit=VISITED_SPECIES,
        ),
    }


def refresh(path: Path | None = None) -> dict[str, int]:
    """Rebuild and store the snapshot; return its size for the job status."""
    with closing_connection() as conn:
        payload = build(conn)
    save(payload, path)
    return {
        "species": len(payload["species"]),
        "photos": sum(len(entry["frames"]) for entry in payload["species"]),
    }


def save(payload: dict[str, Any], path: Path | None = None) -> None:
    """Replace the snapshot atomically so readers never see partial JSON."""
    path = path or snapshot_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as stream:
            temporary = stream.name
            json.dump(payload, stream, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def load(path: Path | None = None) -> dict[str, Any] | None:
    """Return the stored snapshot, or None when missing, damaged or outdated."""
    try:
        payload = json.loads((path or snapshot_path()).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        not isinstance(payload, dict)
        or payload.get("version") != VERSION
        or payload.get("database") != _database_identity()
    ):
        return None
    species = payload.get("species")
    if not isinstance(species, list) or not all(map(_valid_entry, species)):
        return None
    return payload


def _valid_entry(entry: object) -> bool:
    return (
        isinstance(entry, dict)
        and isinstance(entry.get("species_key"), str)
        and isinstance(entry.get("visit_count"), int)
        and isinstance(entry.get("visit_rank"), int)
        and isinstance(entry.get("confirmed"), bool)
        and isinstance(entry.get("last_seen_timestamp"), str)
        and isinstance(entry.get("frames"), list)
        and all(isinstance(key, str) for key in entry["frames"])
    )
