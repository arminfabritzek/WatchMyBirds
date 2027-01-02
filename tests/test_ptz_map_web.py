"""Routes and page of the camera map: who sees it and what it says."""

from __future__ import annotations

import os
import shutil
from contextlib import nullcontext
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("image_guided_ptz")

from tests.ptz_map_sim import build_setup
from tests.test_ptz_map_contract import Station
from web.web_interface import create_web_interface

CSRF = {"X-CSRF-Token": "token"}


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    return build_setup(tmp_path_factory.mktemp("web") / "setup")


@pytest.fixture
def station(tmp_path, monkeypatch):
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "output"))
    from tests.conftest import reset_config_in_place

    reset_config_in_place()
    return Station(tmp_path, 5)


@pytest.fixture
def client(station):
    manager = MagicMock()
    manager.frame_lock = nullcontext()
    manager.latest_raw_timestamp = 0.0
    manager.last_good_frame_timestamp = 0.0
    manager._first_frame_received = False
    manager.ptz_map = station.map
    with (
        patch(
            "web.services.auth_service.should_require_password_setup",
            return_value=False,
        ),
        patch("web.services.auth_service.is_default_password", return_value=False),
    ):
        app = create_web_interface(manager)
        app.config["TESTING"] = True
        with app.test_client() as client:
            with client.session_transaction() as session:
                session["authenticated"] = True
                session["_csrf_token"] = "token"
            yield client
        app.extensions["training_export_jobs"].close()


def log_out(client) -> None:
    with client.session_transaction() as session:
        session.pop("authenticated")


def test_station_without_a_map_shows_no_card_and_asks_for_nothing(client):
    page = client.get("/").get_data(as_text=True)
    assert "cameraRow" not in page and "camera_row.js" not in page
    assert "camera_status.js" not in page and "stream-wrapper--row" not in page
    old_link = client.get("/camera-map")
    assert old_link.status_code == 302
    assert old_link.headers["Location"].endswith("/camera-map/setup")
    status = client.get("/api/v1/ptz-map/status").get_json()
    assert status["available"] is False
    assert client.get("/api/v1/ptz-map/overview.jpg").status_code == 404


def test_map_is_taken_over_in_settings_and_gets_its_page(client, station, setup):
    station.offer(setup)
    (station.paths.get_ptz_map_inbox_dir() / "holiday pictures").mkdir()
    waiting = client.get("/api/v1/ptz-map/setups").get_json()
    assert waiting["camera_id"] == 0
    by_name = {entry["name"]: entry for entry in waiting["waiting"]}
    assert by_name["garden"]["keyframes"] == 6
    assert "not a complete setup" in by_name["holiday pictures"]["problem_text"]

    url = "/api/v1/ptz-map/setups/use"
    body = {"camera_id": 0, "name": "garden"}
    assert client.post(url, json=body).status_code == 403, "CSRF"
    assert client.post(url, json={"name": "garden"}, headers=CSRF).status_code == 400
    outside = client.post(url, json={**body, "name": "../../../etc"}, headers=CSRF)
    assert outside.status_code == 409
    assert client.post(url, json=body, headers=CSRF).status_code == 200

    station.run(40)
    live = client.get("/").get_data(as_text=True)
    assert 'id="cameraRow"' in live and "stream-wrapper--row" in live
    for moved in (
        'id="cameraMap"',
        'id="cameraMapBirds"',
        "camera_map",
        "overview.jpg",
    ):
        assert moved not in live, moved
    page = client.get("/camera-map").get_data(as_text=True)
    order = [
        page.index(part)
        for part in (
            'id="go2rtc-frame"',
            'id="cameraMapPicture"',
            'id="cameraMapStop"',
            'id="cameraMapPlaces"',
            'id="cameraMapBirds"',
            'href="/camera-map/setup"',
            'href="/camera-map/learning"',
        )
    ]
    assert order == sorted(order)
    assert page.count('data-fallback-src="/video_feed"') == 1, "one live picture"
    assert 'id="cameraRow"' not in page
    assert "<details" in page.split('id="cameraMapBirds"')[0][-60:]
    assert " open" not in page.split('id="cameraMapBirds"')[1].split(">")[0], "closed"
    status = client.get("/api/v1/ptz-map/status").get_json()
    assert status["position"]["state"] == "known"
    seen = datetime.fromisoformat(status["position"]["seen_at"])
    assert seen.tzinfo is not None
    picture = client.get("/api/v1/ptz-map/overview.jpg")
    assert picture.mimetype == "image/jpeg"
    assert "private" in picture.headers["Cache-Control"]
    assert client.get("/api/v1/ptz-map/setups").get_json()["waiting"][0]["in_use"]


def test_visitors_learn_nothing_about_the_map(client, station, setup):
    station.offer(setup)
    station.map.use_setup(0, "garden")
    log_out(client)
    page = client.get("/").get_data(as_text=True)
    assert "cameraRow" not in page and "stream-wrapper--row" not in page
    assert client.get("/camera-map").status_code in (302, 401)
    assert client.get("/gallery/map-spot?map=x").status_code in (302, 401)
    for path in ("status", "overview.jpg", "setups", "birds", "areas"):
        response = client.get(f"/api/v1/ptz-map/{path}")
        assert response.status_code in (302, 401), path


def test_position_texts_tell_the_reason(client, station, setup):
    station.offer(setup)
    station.map.use_setup(0, "garden")
    station.blank = True
    station.run(10)
    position = client.get("/api/v1/ptz-map/status").get_json()["position"]
    assert position["text"] == "Position unknown: this view is not on the map"


def test_missing_package_leaves_the_page_running(client, station, setup, monkeypatch):
    from core import ptz_map_core
    from core.ptz_map_rig import MapUnavailable

    station.offer(setup)
    key = station.storage.ensure_ptz_map_key(0)
    shutil.copytree(setup, station.paths.get_ptz_map_setup_dir(key))

    def missing(_work_dir):
        raise MapUnavailable("ModuleNotFoundError")

    monkeypatch.setattr(ptz_map_core, "load_package", missing)
    station.run(3)
    assert client.get("/").status_code == 200
    answer = client.get("/api/v1/ptz-map/setups").get_json()
    assert "not installed" in answer["problem_text"]
    refused = client.post(
        "/api/v1/ptz-map/setups/use",
        json={"camera_id": 0, "name": "garden"},
        headers=CSRF,
    )
    assert refused.status_code == 409
    assert "not installed" in refused.get_json()["message"]


def test_app_imports_no_map_package_by_itself(tmp_path):
    """A station without the package must start; only a map may load it."""
    import subprocess
    import sys

    code = (
        "import sys, core.ptz_map_core, core.ptz_map_setup, "
        "web.blueprints.ptz_map; "
        "sys.exit(any(m.startswith('image_guided_ptz') for m in sys.modules))"
    )
    env = {**os.environ, "OUTPUT_DIR": str(tmp_path)}
    env.pop("WATCHMYBIRDS_CONFIG", None)
    done = subprocess.run([sys.executable, "-c", code], check=False, env=env)
    assert done.returncode == 0


def test_click_drives_reports_and_stops(client, station, setup, monkeypatch):
    from core import ptz_core, ptz_owner

    ptz_owner.reset_for_tests()
    monkeypatch.setattr(ptz_core, "_get_cached_client", lambda _id: station.link)
    station.offer(setup)
    station.map.use_setup(0, "garden")
    station.live = True
    map_id = station.map.status()["map"]["id"]
    url = "/api/v1/ptz-map"
    spot = {"map_id": map_id, "x": 0.7, "y": 0.5}

    assert client.post(f"{url}/go", json=spot).status_code == 403, "CSRF"
    for bad in ({}, {**spot, "x": "left"}, {**spot, "y": True}):
        assert client.post(f"{url}/go", json=bad, headers=CSRF).status_code == 400
    outside = client.post(f"{url}/go", json={**spot, "y": 7}, headers=CSRF)
    assert outside.status_code == 409
    assert outside.get_json()["message"] == "Outside the map"

    started = client.post(f"{url}/go", json=spot, headers=CSRF).get_json()
    assert started["drive"]["target"] == [0.7, 0.5]
    station.map._map.driver.wait(60)
    done = client.get(f"{url}/status").get_json()
    assert done["drive"]["text"] == "Arrived"
    assert done["position"]["state"] == "known"

    setup_job = ptz_owner.acquire(0, ptz_owner.Owner.SETUP, "Secret detail")
    for path, body in (
        (f"{url}/go", spot),
        ("/api/v1/cameras/0/ptz/move", {"pan": 1.0, "duration_ms": 100}),
    ):
        busy = client.post(path, json=body, headers=CSRF)
        assert busy.status_code == 409
        assert "in use" in busy.get_json()["message"]
        assert "Secret" not in busy.get_data(as_text=True)
    setup_job.release()

    assert client.post(f"{url}/home", headers=CSRF).status_code == 200
    station.map._map.driver.wait(60)
    assert client.get(f"{url}/status").get_json()["drive"]["text"] == "At Home"
    assert client.post(f"{url}/stop", headers=CSRF).status_code == 200

    log_out(client)
    before = list(station.link.log)
    for action in ("go", "home", "stop"):
        answer = client.post(f"{url}/{action}", json=spot, headers=CSRF)
        assert answer.status_code in (302, 401)
    assert station.link.log == before


def test_every_outcome_and_refusal_has_a_text():
    import inspect
    import re

    from core import ptz_map_drive
    from core.ptz_map_drive import MapDriver
    from web.services import ptz_map_service as service

    source = inspect.getsource(ptz_map_drive)
    returned = set(re.findall(r'return "(\w+)"', source))
    returned |= set(re.findall(r'"(\w+)" if .* else "\w+"', source))
    returned |= set(re.findall(r'if .* else "(\w+)"', source))
    returned -= set(service.PHASE_TEXTS)
    assert {"arrived", "stopped", "camera_error"} <= returned
    assert returned <= set(service.OUTCOME_TEXTS)
    assert service._drive_text(
        {"active": True, "phase": "moving", "seconds": 61}
    ).endswith("small computers.")
    steps = set(
        re.findall(r'step = "(\w+)"', inspect.getsource(MapDriver._follow_step))
    )
    assert steps == set(service.FOLLOW_STEPS)
    assert set(service.FOLLOW_OUTCOME_TEXTS) <= set(service.OUTCOME_TEXTS)


def test_places_and_patrol_over_the_page(client, station, setup, monkeypatch):
    from core import ptz_core, ptz_owner

    ptz_owner.reset_for_tests()
    monkeypatch.setattr(ptz_core, "_get_cached_client", lambda _id: station.link)
    station.offer(setup)
    station.map.use_setup(0, "garden")
    station.live = True
    driver = station.map._map.driver
    url = "/api/v1/ptz-map"
    place = {
        "map_id": station.map.status()["map"]["id"],
        "name": "<b>Futterhaus</b>",
        "area": [0.6, 0.4, 0.75, 0.6],
        "interval_min": 60,
        "dwell_s": 30,
        "from": "08:00",
        "to": "16:30",
    }
    assert client.post(f"{url}/places", json=place).status_code == 403, "CSRF"
    for wrong in (
        {"area": [0.6, 0.4, 0.6, 0.6]},
        {"area": [0.6, 0.4, 1.6, 0.6]},
        {"area": "all"},
        {"interval_min": 1},
        {"interval_min": True},
        {"dwell_s": 9999},
        {"from": "8 o'clock"},
        {"to": "08:00"},
        {"to": ""},
        {"name": None},
    ):
        answer = client.post(f"{url}/places", json={**place, **wrong}, headers=CSRF)
        assert answer.status_code == 400, wrong
    nameless = client.post(f"{url}/places", json={**place, "name": " "}, headers=CSRF)
    assert nameless.status_code == 409
    assert "name" in nameless.get_json()["message"]

    saved = client.post(f"{url}/places", json=place, headers=CSRF)
    assert saved.status_code == 200
    assert driver.wait(60)
    state = client.get(f"{url}/status").get_json()
    assert state["drive"]["text"] == "Place saved"
    (listed,) = state["places"]
    assert listed["name"] == "<b>Futterhaus</b>"
    assert listed["window"] == ["08:00", "16:30"]
    live = client.get("/").get_data(as_text=True)
    assert f'data-place="{listed["id"]}"' in live and "<b>Futterhaus" not in live
    page = client.get("/camera-map").get_data(as_text=True)
    assert "camera_map_places.js" in page and "<b>Futterhaus" not in page
    assert '<option value="60" selected>1 minute</option>' in page
    assert "count for Minutes with a bird" in page

    one = f"{url}/places/{listed['id']}"
    changed = client.post(one, json={"interval_min": None}, headers=CSRF).get_json()
    assert changed["places"][0]["interval_min"] is None
    assert changed["places"][0]["window"] is None
    on = client.post(f"{url}/patrol", json={"enabled": True}, headers=CSRF).get_json()
    assert on["patrol"]["text"] == "No place has a visit interval yet"
    assert client.post(f"{url}/patrol", json={}, headers=CSRF).status_code == 400
    assert client.post(f"{one}/visit", headers=CSRF).status_code == 200
    assert driver.wait(60)
    assert client.get(f"{url}/status").get_json()["drive"]["text"] == "Arrived"
    assert client.delete(one, headers=CSRF).get_json()["places"] == []
    gone = client.post(f"{one}/visit", headers=CSRF)
    assert gone.get_json()["message"] == "This place no longer exists."

    log_out(client)
    for answer in (
        client.post(f"{url}/places", json=place, headers=CSRF),
        client.post(f"{url}/patrol", json={"enabled": True}, headers=CSRF),
        client.delete(one, headers=CSRF),
    ):
        assert answer.status_code in (302, 401)


def test_every_patrol_state_has_a_text():
    from web.services import ptz_map_service as service

    for reason in (*service.PATROL_TEXTS, "unsteady", "low_detail"):
        text = service._patrol_text({"state": "waiting", "reason": reason})
        assert text and "None" not in text
    names = {"tuer": "Tür"}
    for step in service.PATROL_STEPS:
        drive = {
            "active": True,
            "kind": "patrol",
            "phase": "moving",
            "seconds": 1,
            "step": step,
            "place": "tuer",
        }
        assert service._drive_text(drive, names).startswith("Patrol")


def add_bird(station, map_id, captured, *, box=(0.45, 0.45, 0.1, 0.1), **fields):
    """A confirmed bird on a photo taken while the camera looked at (0, -8)."""
    stamp = datetime.fromtimestamp(captured).strftime("%Y%m%d_%H%M%S_%f")
    with station.connect() as conn:
        conn.execute(
            "INSERT INTO images (filename, timestamp, ptz_map_id, ptz_pan, ptz_tilt, "
            "ptz_zoom, ptz_position_state) VALUES (?, ?, ?, ?, ?, 1, ?)",
            (
                f"{stamp}.jpg",
                stamp,
                map_id,
                fields.get("pan", 0),
                -8,
                fields.get("state", "known"),
            ),
        )
        detection_id = conn.execute(
            "INSERT INTO detections (image_filename, bbox_x, bbox_y, bbox_w, bbox_h, "
            "od_class_name, od_confidence, score, decision_state, status) "
            "VALUES (?, ?, ?, ?, ?, 'bird', .9, .9, ?, 'active')",
            (f"{stamp}.jpg", *box, fields.get("decision", "confirmed")),
        ).lastrowid
        conn.execute(
            "INSERT INTO classifications (detection_id, cls_class_name, "
            "cls_confidence, rank) VALUES (?, 'Parus_major', .9, 1)",
            (detection_id,),
        )
        conn.commit()
    return detection_id


def test_bird_statistics_over_the_page(client, station, setup, monkeypatch):
    from core import gallery_core

    monkeypatch.setattr(gallery_core, "closing_connection", station.connect)
    birds = "/api/v1/ptz-map/birds"
    assert client.get(birds).get_json() == {"status": "success", "available": False}
    station.offer(setup)
    station.map.use_setup(0, "garden")
    monkeypatch.setattr(station.map, "_wall", lambda: 1.7e9 + station.now)
    station.run(120)  # an open view is stored every minute
    empty = client.get(birds).get_json()
    assert all(spot["rate"] is None for spot in empty["spots"]), "under an hour"
    assert empty["available"] and empty["spots"] and empty["species"] == []

    map_id = empty["map_id"]
    seen = add_bird(station, map_id, 1.7e9 + station.now)
    add_bird(station, map_id, 1.7e9 + station.now + 1, state="unknown")
    station.run(3600)
    result = client.get(birds + "?period=7").get_json()
    [spot] = [spot for spot in result["spots"] if spot["visits"]]
    assert (spot["visits"], spot["minutes"]) == (1, 1)
    assert spot["rate"] == pytest.approx(1.0, abs=0.05)
    assert result["best"] == {"rate": [], "visits": []}, "one visit proves nothing"
    assert result["photos"] == {"total": 2, "estimated": 0, "without": 1}
    assert result["species"][0]["key"] == "Parus_major"

    assert 'id="cameraMapBirds"' in client.get("/camera-map").get_data(as_text=True)
    where = {"map": map_id, "column": spot["column"], "row": spot["row"]}
    page = client.get("/gallery/map-spot", query_string=where)
    assert page.status_code == 200
    assert f'data-detection-id="{seen}"' in page.get_data(as_text=True)
    other = client.get("/gallery/map-spot", query_string={**where, "row": 0})
    assert "No photos of birds at this spot" in other.get_data(as_text=True)
    wide = {**where, "row": spot["row"] - 1, "columns": 2, "rows": 2}
    page = client.get("/gallery/map-spot", query_string=wide).get_data(as_text=True)
    assert f'data-detection-id="{seen}"' in page
    old = client.get("/gallery/map-spot", query_string={**where, "map": "old"})
    assert old.status_code == 302, "a link from before the map was replaced"


def test_false_alarm_area_from_answers_to_review(client, station, setup, monkeypatch):
    from core.human_label_core import HumanAnswer, LabelProvenance, record_human_answer

    areas = "/api/v1/ptz-map/areas"
    assert client.get(areas).get_json() == {"status": "success", "available": False}
    monkeypatch.setattr(station.map, "_wall", lambda: 1.7e9 + station.now)
    station.offer(setup)
    station.map.use_setup(0, "garden")
    station.run(10)
    leaf = (0.2, 0.2, 0.05, 0.05)
    captured = 1.7e9 + station.now
    assert not station.map.is_false_alarm_area(captured, leaf)

    map_id = station.map.status()["map"]["id"]

    def answer(value, when):
        detection = add_bird(station, map_id, when, box=leaf)
        with station.connect() as conn:
            name = conn.execute(
                "SELECT image_filename FROM detections WHERE detection_id = ?",
                (detection,),
            ).fetchone()[0]
            record_human_answer(
                conn,
                HumanAnswer(name, detection, object_bird_presence=value),
                LabelProvenance(
                    "station",
                    "test",
                    "normal_correction",
                    "watchmybirds_ui",
                    created_at=datetime.fromtimestamp(
                        1.7e9 + station.now, UTC
                    ).isoformat(),
                ),
            )
            conn.commit()

    for index in range(22):
        answer("absent", captured - 86400 * (1 + index % 4) - index)
    page = client.get("/camera-map").get_data(as_text=True)
    assert 'id="mapAreas"' in page and 'href="/admin/review"' in page
    station.run(65)  # answers are read once a minute
    assert "1 question for you" in client.get("/camera-map").get_data(as_text=True)
    [suggestion] = client.get(areas).get_json()["suggestions"]
    assert suggestion["no_bird"] == 22 and 0 < suggestion["x"] < 1

    accept = f"{areas}/suggestions/{suggestion['key']}"
    assert client.post(accept, json={"accept": True}).status_code in (400, 403)
    assert client.post(accept, json={}, headers=CSRF).status_code == 400
    [area] = client.post(accept, json={"accept": True}, headers=CSRF).get_json()[
        "areas"
    ]
    assert area["state"] == "active"
    again = client.post(accept, json={"accept": True}, headers=CSRF)
    assert again.status_code == 409 and again.get_json()["message"]

    now = 1.7e9 + station.now
    assert station.map.is_false_alarm_area(now, leaf)
    assert not station.map.is_false_alarm_area(now, (0.7, 0.7, 0.05, 0.05))
    assert not station.map.is_false_alarm_area(1.0, leaf), "position not known"
    tracker = station.map._map.tracker
    state, position = tracker.position_at(now)
    assert state == "known"
    for doubtful in ("estimated", "pending", "unknown"):
        with patch.object(tracker, "position_at", return_value=(doubtful, position)):
            assert not station.map.is_false_alarm_area(now, leaf), doubtful

    sent = add_bird(station, map_id, now, box=leaf, decision="uncertain")
    with station.connect() as conn:
        conn.execute(
            "UPDATE detections SET decision_reasons = ? WHERE detection_id = ?",
            ('["FALSE_POSITIVE_REGION"]', sent),
        )
        conn.commit()
        warning, admitted = conn.execute(
            "SELECT warning, admitted FROM current_observations WHERE detection_id = ?",
            (sent,),
        ).fetchone()
    assert warning.startswith("False-alarm area on the camera map") and not admitted
    assert client.get(areas).get_json()["areas"][0]["hits"] == 1

    station.run(5)
    answer("present", 1.7e9 + station.now)
    station.run(65)
    assert client.get(areas).get_json()["areas"][0]["state"] == "paused"
    assert not station.map.is_false_alarm_area(1.7e9 + station.now, leaf)

    one = f"{areas}/{area['id']}"
    off = client.post(one, json={"on": False}, headers=CSRF).get_json()
    assert off["areas"][0]["state"] == "off"
    assert (
        client.post(f"{areas}/999", json={"on": True}, headers=CSRF).status_code == 409
    )


def test_unreadable_answers_never_stop_the_live_position(station, setup, monkeypatch):
    station.offer(setup)
    station.map.use_setup(0, "garden")
    monkeypatch.setattr(
        station.map.alarms, "sync", MagicMock(side_effect=OSError("disk"))
    )
    station.run(10)
    assert station.map.status()["position"]["state"] == "known"


def test_stay_is_one_minute_unless_chosen():
    """A shorter stop gives no minutes to compare spots with."""
    from web.services import ptz_map_service as service

    assert service.parse_schedule({})["dwell_s"] == 60
    assert service.parse_schedule({"dwell_s": 10})["dwell_s"] == 10
