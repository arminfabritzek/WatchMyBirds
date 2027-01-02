"""A camera map survives backup and restore, on the same and on a new station."""

from __future__ import annotations

import io
import json
import sqlite3
import tarfile
from pathlib import Path

import pytest

from config import get_config
from core.ptz_map_setup import SetupError, inbox_folder, inspect_setup, list_inbox
from utils import backup, restore
from utils.camera_storage import CameraStorage
from utils.db.connection import _init_schema
from utils.db.ptz_regions import add_region, fetch_regions
from utils.db.ptz_views import fetch_view_intervals, save_view_interval
from utils.path_manager import PathManager


def make_setup(folder: Path, note: str = "") -> Path:
    """Files of a setup without the package; enough for everything on disk."""
    for name in ("map/keyframes", "views", "places/log", "visits", "stage_reports"):
        (folder / name).mkdir(parents=True)
    keyframe = {"image": "keyframes/kf_000.jpg", "captured_utc": "2026-05-01T10:00"}
    (folder / "map" / "map.json").write_text(
        json.dumps({"keyframes": [keyframe], "note": note})
    )
    view = {"reference": "views/home.jpg", "wide_pose": [0, 0], "start_zoom": 1.0}
    (folder / "home.json").write_text(json.dumps({"views": {"home": view}}))
    (folder / "calibration.yaml").write_text("axes: {}\n")
    (folder / "places.json").write_text(json.dumps({"places": [{"name": "Feeder"}]}))
    for name in (
        "map/keyframes/kf_000.jpg",
        "views/home.jpg",
        "places/feeder.jpg",
        "places/log/run.json",
        "visits/visit.jpg",
        "stage_reports/report.json",
    ):
        (folder / name).write_bytes(name.encode())
    return folder


class Site:
    def __init__(self, base: Path) -> None:
        self.paths = PathManager(str(base))
        self.database = base / "images.db"
        base.mkdir(exist_ok=True)
        with sqlite3.connect(self.database) as conn:
            _init_schema(conn)
        self.cameras = CameraStorage(str(base / "cameras.yaml"))
        self.cameras.add_camera(ip="192.0.2.10")

    def use(self, monkeypatch) -> Site:
        # A restore also writes settings, through the shared config: without this it
        # opens the database of the checkout, which another test run may hold.
        monkeypatch.setitem(get_config(), "OUTPUT_DIR", str(self.database.parent))
        for module in (backup, restore):
            monkeypatch.setattr(module, "get_path_manager", lambda: self.paths)
            monkeypatch.setattr(module, "get_db_path", lambda: str(self.database))
        monkeypatch.setattr(
            "utils.camera_storage.get_camera_storage", lambda: self.cameras
        )
        return self

    def archive(self, **options) -> bytes:
        chunks = backup.stream_backup_archive(include_settings=False, **options)
        return b"".join(chunks)

    def restore(self, data: bytes) -> dict:
        path = self.paths.get_restore_tmp_dir() / "backup.tar.gz"
        path.write_bytes(data)
        return list(restore.restore_from_archive(path))[-1]


@pytest.fixture
def old(tmp_path, monkeypatch) -> Site:
    site = Site(tmp_path / "old").use(monkeypatch)
    key = site.cameras.ensure_ptz_map_key(0)
    make_setup(site.paths.get_ptz_map_setup_dir(key))
    with sqlite3.connect(site.database) as conn:
        save_view_interval(
            conn,
            map_id="abc",
            started=1000.0,
            ended=1060.0,
            pose=(1.0, 2.0, 1.0),
            state="known",
            detector_seconds=55.0,
            following=False,
        )
    return site


def files_below(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file()
    }


def test_new_station_gets_the_map_offered_in_the_inbox(old, tmp_path, monkeypatch):
    data = old.archive()
    new = Site(tmp_path / "new").use(monkeypatch)
    for _ in range(2):
        result = new.restore(data)
        assert result["error"] is None, result
    offered = list_inbox(new.paths)
    assert len(offered) == 1 and offered[0]["problem"] is None
    files = files_below(inbox_folder(new.paths, offered[0]["name"]))
    assert "places/feeder.jpg" in files
    assert not [name for name in files if "visit" in name or "log" in name]
    with sqlite3.connect(new.database) as conn:
        intervals = fetch_view_intervals(conn, "abc")
    assert [row["detector_seconds"] for row in intervals] == [55.0]


def test_same_station_gets_a_lost_map_back_in_place(old):
    data = old.archive()
    key = old.cameras.ensure_ptz_map_key(0)
    setup_dir = old.paths.get_ptz_map_setup_dir(key)
    before = inspect_setup(setup_dir)
    assert old.restore(data)["error"] is None
    assert list_inbox(old.paths) == [], "the map in use is not offered again"
    setup_dir.rename(setup_dir.with_name("lost"))
    assert old.restore(data)["error"] is None
    assert inspect_setup(setup_dir).map_id == before.map_id


def test_different_map_never_replaces_the_one_in_use(old, tmp_path, monkeypatch):
    data = old.archive()
    key = old.cameras.ensure_ptz_map_key(0)
    setup_dir = old.paths.get_ptz_map_setup_dir(key)
    setup_dir.rename(setup_dir.with_name("older"))
    newer = inspect_setup(make_setup(setup_dir, note="newer")).map_id
    assert old.restore(data)["error"] is None
    assert inspect_setup(setup_dir).map_id == newer
    assert len(list_inbox(old.paths)) == 1


def test_map_can_be_left_out_and_other_archives_do_not_change(old, tmp_path):
    import io
    import tarfile

    def names(data: bytes) -> list[str]:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            return archive.getnames()

    assert any(name.startswith("ptz_map/") for name in names(old.archive()))
    assert names(old.archive(include_ptz_map=False)) == ["images.db"]
    assert backup.get_backup_stats()["ptz_map_size_bytes"] > 0


def test_backup_of_an_older_version_has_no_view_table(old, tmp_path, monkeypatch):
    with sqlite3.connect(old.database) as conn:
        conn.execute("DROP TABLE ptz_view_intervals")
        conn.execute("DROP TABLE detection_regions")
    data = old.archive(include_ptz_map=False)
    new = Site(tmp_path / "new").use(monkeypatch)
    assert new.restore(data)["error"] is None


def test_incomplete_and_escaping_folders_are_refused(tmp_path):
    paths = PathManager(str(tmp_path))
    inbox = paths.get_ptz_map_inbox_dir()
    broken = make_setup(inbox / "broken")
    (broken / "map" / "keyframes" / "kf_000.jpg").unlink()
    escaping = make_setup(inbox / "escaping")
    text = (escaping / "home.json").read_text()
    (tmp_path / "secret.jpg").write_bytes(b"x")
    (escaping / "home.json").write_text(
        text.replace("views/home.jpg", "../../../secret.jpg")
    )
    garbage = make_setup(inbox / "garbage")
    (garbage / "map" / "map.json").write_text("[1, 2")
    (inbox / "link").symlink_to(broken)
    problems = {entry["name"]: entry["problem"] for entry in list_inbox(paths)}
    assert problems == {
        "broken": "incomplete",
        "escaping": "incomplete",
        "garbage": "unreadable",
    }
    for name in ("..", "link", "broken/..", ""):
        with pytest.raises(SetupError, match="missing"):
            inbox_folder(paths, name)


def test_false_alarm_areas_come_back_with_a_backup(old, tmp_path, monkeypatch):
    with sqlite3.connect(old.database) as conn:
        add_region(
            conn,
            {
                "map_id": "abc",
                "pan": 1.0,
                "tilt": 2.0,
                "size_deg": 4.0,
                "radius_deg": 5.0,
                "state": "paused",
                "changed_at": "2026-06-01T12:00:00+00:00",
                "no_bird_answers": 20,
                "bird_answers": 1,
                "example_detection_id": 7,
            },
        )
    data = old.archive()
    new = Site(tmp_path / "new").use(monkeypatch)
    for _ in range(2):
        assert new.restore(data)["error"] is None
    with sqlite3.connect(new.database) as conn:
        [region] = fetch_regions(conn, "abc")
    assert (region["state"], region["pan"]) == ("paused", 1.0)
    assert region["radius_deg"] == 5.0
    assert region["example_detection_id"] is None, "detections get new ids"


def test_map_of_a_deleted_camera_is_not_in_the_backup(old):
    key = old.cameras.ensure_ptz_map_key(0)
    old.cameras.add_camera(ip="192.0.2.11")
    second = old.cameras.ensure_ptz_map_key(1)
    make_setup(old.paths.get_ptz_map_setup_dir(second), note="second")
    old.cameras.delete_camera(0)
    keys = {name.split("/")[1] for _, name in backup.ptz_map_files(old.paths)}
    assert keys == {second}
    assert old.paths.get_ptz_map_setup_dir(key).is_dir(), "nothing is deleted"


@pytest.mark.parametrize(
    ("text", "maps"),
    [
        ("cameras:\n", 0),
        ("cameras:\n- only text\n", 0),
        ("cameras: [\n", 0),
        ("- ip: 192.0.2.10\n", 0),
        ("cameras:\n- ptz_map_key: abc\n- ptz_map_key: {key}\n", 1),
    ],
)
def test_damaged_camera_list_does_not_keep_photos_out(old, text, maps):
    key = old.cameras.ensure_ptz_map_key(0)
    photo = old.paths.originals_dir / "2026-05-01" / "bird.jpg"
    photo.parent.mkdir(parents=True)
    photo.write_bytes(b"bird")
    Path(old.cameras.storage_path).write_text(text.replace("{key}", key))
    with tarfile.open(fileobj=io.BytesIO(old.archive())) as archive:
        names = archive.getnames()
    assert "originals/2026-05-01/bird.jpg" in names
    found = {name.split("/")[1] for name in names if name.startswith("ptz_map/")}
    assert found == ({key} if maps else set())
