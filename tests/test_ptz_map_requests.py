"""What the page may ask of the camera map: zooming in on a drawn area."""

from __future__ import annotations

import pytest

pytest.importorskip("image_guided_ptz")

from tests.test_ptz_map_web import CSRF
from tests.test_ptz_map_web import client as client  # fixtures
from tests.test_ptz_map_web import setup as setup
from tests.test_ptz_map_web import station as station


def test_the_route_takes_an_area_or_a_point(client, station, setup):
    station.offer(setup)
    station.map.use_setup(0, "garden")
    asked: list[tuple] = []
    station.map.zoom_to = lambda *args: asked.append(args)
    url = "/api/v1/ptz-map/go"
    good = {"map_id": "m", "area": [0.4, 0.4, 0.5, 0.5]}
    assert client.post(url, json=good, headers=CSRF).status_code == 200
    assert asked == [("m", (0.4, 0.4, 0.5, 0.5))]
    for area in ([0.4, 0.4, 0.4, 0.5], [0, 0, 2, 1], [1, 2], "all", [0, 0, True, 1]):
        body = {"map_id": "m", "area": area}
        assert client.post(url, json=body, headers=CSRF).status_code == 400, area
    assert client.post(url, json=good).status_code == 403, "CSRF"
    assert len(asked) == 1


def test_the_route_chooses_where_the_camera_waits(client, station, setup):
    station.offer(setup)
    station.map.use_setup(0, "garden")
    chosen: list[object] = []
    station.map.choose_waiting_place = lambda *args: chosen.append(args)
    station.map.wait_at_current_view = lambda map_id: chosen.append(("view", map_id))
    url = "/api/v1/ptz-map/waiting-place"
    for body in (
        {"place": "feeder", "map_id": "m"},
        {"place": None, "map_id": "m"},
        {"current_view": True, "map_id": "m"},
    ):
        assert client.post(url, json=body, headers=CSRF).status_code == 200, body
    assert chosen == [("m", "feeder"), ("m", None), ("view", "m")]
    for body in (
        {},
        {"place": "feeder"},
        {"place": 7, "map_id": "m"},
        {"current_view": True},
        {"map_id": "m"},
    ):
        assert client.post(url, json=body, headers=CSRF).status_code == 400, body
    assert client.post(url, json={"place": None}).status_code == 403, "CSRF"
    assert len(chosen) == 3
    page = client.get("/camera-map").get_data(as_text=True)
    assert 'id="cameraMapWaiting"' in page and 'id="cameraMapZoom"' in page
