from __future__ import annotations

import os
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from config import get_config
from core.ptz_map_setup import install_setup
from core.storage_accounting import CATEGORIES, _category
from core.storage_pressure import StoragePressure
from core.technical_storage import SAMPLE_LIMITS, prune_samples, prune_temporary_files
from utils.db.connection import _retire_reject_audit
from utils.path_manager import PathManager


@pytest.mark.parametrize("table", list(SAMPLE_LIMITS))
def test_samples_have_age_and_count_bounds(table: str) -> None:
    key, timestamp, maximum = SAMPLE_LIMITS[table]
    conn = sqlite3.connect(":memory:")
    conn.execute(f"CREATE TABLE {table} ({key} INTEGER PRIMARY KEY, {timestamp} TEXT)")
    now = datetime.now(UTC)
    conn.executemany(
        f"INSERT INTO {table} VALUES (?,?)",
        [
            (1, (now - timedelta(days=91)).isoformat()),
            (2, now.isoformat()),
            (maximum + 3, now.isoformat()),
        ],
    )
    assert prune_samples(conn, table, now) == 2
    assert conn.execute(f"SELECT {key} FROM {table}").fetchall() == [(maximum + 3,)]


def test_disposable_cleanup_keeps_recent_files_media_and_symlinks(
    tmp_path: Path,
) -> None:
    root = tmp_path / "output"
    root.mkdir()
    now = datetime.now(UTC).timestamp()
    old = root / "restore_tmp" / "old.zip"
    recent = root / "restore_tmp" / "recent.zip"
    old.parent.mkdir()
    for path in (old, recent):
        path.write_bytes(b"temporary")
    os.utime(old, (now - 3 * 86400,) * 2)
    media = root / "originals" / "photo.jpg"
    media.parent.mkdir()
    media.write_bytes(b"original")
    outside = tmp_path / "outside"
    outside.write_bytes(b"untouched")
    os.utime(outside, (now - 3 * 86400,) * 2)
    (old.parent / "link.zip").symlink_to(outside)
    assert prune_temporary_files(PathManager(str(root)), now) == 1
    assert not old.exists()
    assert recent.exists() and media.exists() and outside.read_bytes() == b"untouched"


def test_reject_notes_are_retired_once_without_dropping_table() -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE _migration_state(key TEXT PRIMARY KEY, applied_at TEXT)")
    conn.execute("CREATE TABLE reject_audit(audit_id INTEGER PRIMARY KEY)")
    conn.execute("INSERT INTO reject_audit VALUES (1)")
    conn.commit()
    _retire_reject_audit(conn)
    assert conn.execute("SELECT COUNT(*) FROM reject_audit").fetchone()[0] == 0
    conn.execute("INSERT INTO reject_audit VALUES (2)")
    conn.commit()
    _retire_reject_audit(conn)
    assert conn.execute("SELECT COUNT(*) FROM reject_audit").fetchone()[0] == 1


def test_storage_pressure_takes_the_oldest_visit_pictures_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "ptz_map"
    pictures = [
        root / "key" / setup / "visits" / f"2026-05-0{i}" / "a.jpg"
        for i, setup in enumerate(("setup_replaced_1", "setup", "setup"), 1)
    ]
    others = [
        root / "inbox/setup/visits/2026-05-01/a.jpg",
        root / "key/setup/places/a.jpg",
        tmp_path / "originals/2026-05-01/bird.jpg",
        tmp_path / "clips/2026-05-01/20260501_120000_000000.mp4",
    ]
    for age, path in enumerate((*pictures, *others)):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"x" * 1000)
        os.utime(path, (1_000_000 + age,) * 2)
    monkeypatch.setitem(get_config(), "OUTPUT_DIR", str(tmp_path))

    def free() -> int:
        return 5000 - sum(path.stat().st_size for path in pictures if path.exists())

    guard = StoragePressure(
        str(tmp_path),
        free_bytes=free,
        settings_provider=lambda: {"AUTOMATIC_DELETION_ENABLED": False},
    )
    guard.recover(4000)

    assert [path.exists() for path in pictures] == [False, False, True]
    assert not pictures[0].parent.exists()
    assert all(path.exists() for path in others)
    assert not guard.status()["paused"]


def test_replaced_map_keeps_no_pictures_and_logs_longer_than_14_days(
    tmp_path: Path,
) -> None:
    """They are not filtered for people."""
    camera = tmp_path / "ptz_map" / "key"
    written = (
        "visits/2026-05-01/a.jpg",
        "patrol_runs/a.json",
        "places/log/a.json",
        "stage_reports/1/a.json",
    )
    for name in (*written, "map/map.json", "places/feeder.jpg"):
        path = camera / "setup" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        os.utime(path, (1_000_000,) * 2)
    prepared = camera / "setup_new_1"
    prepared.mkdir()
    install_setup(prepared, camera / "setup")
    (replaced,) = camera.glob("setup_replaced_*")

    prune_temporary_files(PathManager(str(tmp_path)), 1_000_000 + 13 * 86400)
    assert all((replaced / name).exists() for name in written)
    prune_temporary_files(PathManager(str(tmp_path)), 1_000_000 + 14 * 86400)
    assert not any((replaced / name).exists() for name in written)
    assert (replaced / "map/map.json").exists()
    assert (replaced / "places/feeder.jpg").exists()


def test_camera_map_has_its_own_line_in_the_storage_overview() -> None:
    assert _category(Path("ptz_map/key/setup/visits/2026-05-01/a.jpg")) == "camera_map"
    page = Path(__file__).parents[1] / "templates" / "storage.html"
    text = page.read_text()
    assert [key for key in CATEGORIES if f"{key}:'" not in text] == []
