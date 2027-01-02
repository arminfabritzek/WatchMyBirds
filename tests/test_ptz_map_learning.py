"""Automatic map improvement: shown only if the package can learn."""

from __future__ import annotations

import shutil

import pytest

pytest.importorskip("image_guided_ptz")

from core.ptz_map_setup import copy_setup
from tests.test_ptz_map_web import CSRF, log_out
from tests.test_ptz_map_web import client as client
from tests.test_ptz_map_web import setup as setup
from tests.test_ptz_map_web import station as station

PAGE = "/camera-map/learning"


class Learning:
    """The documented interface of the package (docs/map-learning.md there)."""

    def __init__(self, picture) -> None:
        self.enabled = False
        self.entries = ["v2", "v1"]
        self.picture = picture

    def map_learning(self):
        return {
            "enabled": self.enabled,
            "learned": [
                {
                    "id": name,
                    "kind": "place" if name == "v2" else "view",
                    "place": "nest-box" if name == "v2" else None,
                    "learned_utc": "2026-12-23T10:00:00+00:00",
                    "uses": 1,
                }
                for name in self.entries
            ],
            "waiting": 1,
            "bytes": 2_000_000,
            "limits": {"entries": 96, "per_spot": 4, "bytes": 1},
            "history": [
                {"utc": "2026-12-23T10:00:00+00:00", "action": "learned", "id": "v1"},
                {"utc": "2026-12-23T10:00:00+00:00", "action": "of a later version"},
            ],
        }

    def list_places(self):
        return [{"slug": "nest-box", "name": "Nest box"}]

    def set_map_learning(self, on):
        self.enabled = on
        return self.map_learning()

    def undo_learned(self, name):
        if name not in self.entries:
            raise KeyError(name)
        self.entries.remove(name)
        return [{"id": name}]

    def undo_all_learned(self):
        gone, self.entries = self.entries, []
        return [{"id": name} for name in gone]

    def learned_image(self, name):
        return self.picture


@pytest.fixture
def learning(station, setup, monkeypatch):
    station.offer(setup)
    station.map.use_setup(0, "garden")
    folder = station.map._map.setup_dir
    picture = folder / "learned" / "v1.jpg"
    picture.parent.mkdir()
    picture.write_bytes(b"jpeg")
    learning = Learning(picture)
    monkeypatch.setattr(station.map, "measuring_controller", lambda: (learning, folder))
    return learning


def test_without_the_ability_there_is_no_page_and_no_link(
    client, station, setup, monkeypatch
):
    station.offer(setup)
    station.map.use_setup(0, "garden")
    monkeypatch.setattr(station.map, "measuring_controller", lambda: (object(), None))
    assert client.get(PAGE).status_code == 302
    assert PAGE not in client.get("/camera-map/setup").get_data(as_text=True)


def test_switch_undo_and_undo_all(client, learning):
    assert PAGE in client.get("/camera-map/setup").get_data(as_text=True)
    page = client.get(PAGE).get_data(as_text=True)
    assert "It is off." in page and "Take back" in page
    assert "Another look of “Nest box”" in page
    assert "Pictures that were added with its help go, too" in page
    client.post(f"{PAGE}/on", headers=CSRF)
    assert learning.enabled
    client.post(f"{PAGE}/undo", headers=CSRF, data={"id": "v1"})
    assert learning.entries == ["v2"]
    again = client.post(
        f"{PAGE}/undo", headers=CSRF, data={"id": "v1"}, follow_redirects=True
    )
    assert "already taken back" in again.get_data(as_text=True)
    client.post(f"{PAGE}/undo-all", headers=CSRF)
    assert learning.entries == []
    client.post(f"{PAGE}/off", headers=CSRF)
    assert not learning.enabled


def test_only_listed_pictures_and_only_for_logged_in_users(client, learning):
    assert client.get(f"{PAGE}/v1.jpg").data == b"jpeg"
    assert client.get(f"{PAGE}/v9.jpg").status_code == 404
    assert client.post(f"{PAGE}/on").status_code in (400, 403)
    log_out(client)
    for path in (PAGE, f"{PAGE}/v1.jpg"):
        assert client.get(path).status_code in (302, 401)
    assert client.post(f"{PAGE}/on", headers=CSRF).status_code in (302, 401, 403)
    assert not learning.enabled


def test_no_file_outside_the_map_is_shown(client, station, learning, tmp_path):
    outside = tmp_path / "private.jpg"
    outside.write_bytes(b"private")
    learning.picture = outside
    assert client.get(f"{PAGE}/v1.jpg").status_code == 404
    link = station.map._map.setup_dir / "learned" / "v2.jpg"
    link.symlink_to(outside)
    learning.picture = link
    assert client.get(f"{PAGE}/v1.jpg").status_code == 404


def test_with_a_package_that_can_learn(client, station, setup):
    from image_guided_ptz.api import PlaceController

    if not hasattr(PlaceController, "map_learning"):
        pytest.skip("this package version cannot learn")
    station.offer(setup)
    station.map.use_setup(0, "garden")
    page = client.get(PAGE).get_data(as_text=True)
    assert "It is off." in page and "Nothing learned yet." in page
    client.post(f"{PAGE}/on", headers=CSRF)
    page = client.get(PAGE).get_data(as_text=True)
    assert "It is on." in page and "Switched on" in page
    client.post(f"{PAGE}/undo-all", headers=CSRF)
    client.post(f"{PAGE}/off", headers=CSRF)
    assert "It is off." in client.get(PAGE).get_data(as_text=True)


def test_what_was_learned_goes_with_the_setup(setup, tmp_path):
    """Into backups, and into the copy whose zoom is measured again."""
    source = tmp_path / "source"
    shutil.copytree(setup, source)
    (source / "learned").mkdir()
    (source / "learned" / "learned.json").write_text("{}")
    copy_setup(source, tmp_path / "copy")
    assert (tmp_path / "copy" / "learned" / "learned.json").read_text() == "{}"
