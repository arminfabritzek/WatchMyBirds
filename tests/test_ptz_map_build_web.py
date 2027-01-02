"""The page that creates the camera map: who may use it and what it says."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("image_guided_ptz")

from core import ptz_map_build
from core.ptz_tracking_core import AutoPtzController
from tests.test_ptz_map_build import Build, stages
from tests.test_ptz_map_build import setup as setup
from tests.test_ptz_map_web import CSRF, log_out
from tests.test_ptz_map_web import client as client
from web.services import ptz_map_build_service as service

FORM = {"_csrf_token": "token"}


@pytest.fixture
def build(tmp_path, monkeypatch, setup):
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "output"))
    from tests.conftest import reset_config_in_place

    reset_config_in_place()
    build = Build(tmp_path, monkeypatch, setup)
    yield build
    build.builder.shutdown()


@pytest.fixture
def station(build):
    return build.station


def text_of(client, path: str = "/camera-map/setup") -> str:
    response = client.get(path)
    assert response.status_code == 200
    return " ".join(response.get_data(as_text=True).split())


def press(client, action: str, **form: str):
    return client.post(f"/camera-map/{action}", data=FORM | form)


def test_only_logged_in_users_with_a_token(client, build):
    assert client.post("/camera-map/start").status_code in (400, 403)
    log_out(client)
    for path in ("", "/setup", "/progress", "/view.jpg", "/start.jpg"):
        assert client.get(f"/camera-map{path}").status_code in (302, 401)
    assert press(client, "start").status_code in (302, 401, 403)
    assert not build.builder.running
    assert build.builder.status()["job"] is None


def test_page_explains_before_it_starts(client):
    page = text_of(client)
    for text in ("about 1 hour", "wide view", "Zoom out completely", "daylight"):
        assert text in page
    assert 'action="/camera-map/start"' in page


def test_from_the_start_button_to_the_map_on_live(client, build):
    build.plan(build.first, {"exit": 0, "sleep": 60})
    assert press(client, "start").status_code == 303
    build.wait_for_command()
    page = text_of(client)
    assert "mapBuildProgress" in page and 'action="/camera-map/stop"' in page
    progress = client.get("/camera-map/progress?state=running")
    assert "HX-Refresh" not in progress.headers
    assert client.get("/camera-map/start.jpg").mimetype == "image/jpeg"
    press(client, "stop")
    build.end()
    # The rest of the page belongs to the state, so htmx loads it again.
    assert client.get("/camera-map/progress?state=running").headers["HX-Refresh"]
    page = text_of(client)
    assert "Stopped." in page and "Start picture" in page

    build.plan(build.last())
    press(client, "continue")
    assert build.end()["state"] == "done"
    assert "The camera map is ready." in text_of(client)
    assert 'id="cameraMap"' in text_of(client, "/camera-map")
    assert 'id="cameraRow"' in text_of(client, "/")


def test_live_says_that_a_setup_runs(client, build):
    build.run(build.first, build.last())
    build.plan({"exit": 0, "sleep": 60})
    build.builder.start()
    build.wait_for_command()
    page = text_of(client, "/")
    assert "A new camera map is being created" in page
    assert "Stop camera now" in page and 'action="/camera-map/stop"' in page
    assert 'href="/camera-map/setup"' in page
    press(client, "stop")
    assert build.end()["reason"] == "stopped"
    page = text_of(client, "/")
    assert "waits for you" in page and "Stop camera now" not in page


def test_refused_start_says_why_and_what_to_do(client, build):
    build.login["password"] = ""
    press(client, "start")
    build.end()
    page = text_of(client)
    assert "User name or password of the camera is missing" in page
    assert "Nothing was changed" in page


def test_failure_offers_its_own_next_step(client, build):
    failed = stages(["bringup", "calibrate", "range", "map"], home={"status": "failed"})
    build.run(build.first, {"exit": 1, "home_usable": False, "stages": failed})
    assert ">Use this view<" in text_of(client)
    failed = stages(["bringup"], calibrate={"status": "failed"})
    build.run(build.first, {"exit": 1, "stages": failed}, start_over=True)
    page = text_of(client)
    assert "did not work: measure how fast it turns" in page
    assert "Try again" in page
    press(client, "discard")
    assert "about 1 hour" in text_of(client)
    assert not (build.folder / "job.json").exists()


def test_button_of_an_old_page_does_nothing(client, build):
    page = client.post("/camera-map/continue", data=FORM, follow_redirects=True)
    assert service.REQUESTS["nothing"] in page.get_data(as_text=True)
    press(client, "no-such-action")
    assert not build.builder.running


def test_station_without_a_ptz_camera_is_told_what_it_needs(client, build):
    build.builder._camera_provider = lambda: None
    page = text_of(client)
    assert "ONVIF PTZ" in page
    assert 'action="/camera-map/start"' not in page


def test_fixed_camera_is_not_told_to_update(client, build, monkeypatch):
    """Without the package, too: an update would not help this station."""
    monkeypatch.setattr(ptz_map_build, "package_installed", lambda: False)
    assert "is not installed here" in text_of(client)
    build.builder._camera_provider = lambda: None
    page = text_of(client)
    assert "needs a camera that can be turned" in page
    assert "is not installed here" not in page


def test_every_reason_of_the_setup_has_a_text():
    source = Path(ptz_map_build.__file__).read_text("utf-8")
    import re

    used = {
        state: set(re.findall(rf'_Ended\("{state}", "(\w+)"', source))
        for state in ("paused", "failed")
    }
    assert used["paused"] and used["failed"]
    refused = set(re.findall(r'BuildRefused\("(\w+)"', source))
    assert refused <= set(service.REQUESTS)
    assert used["paused"] | {"user", "stopped", "camera_away"} == set(service.PAUSED)
    computed = {
        "cannot_pan",
        "cannot_tilt",
        "cannot_pan_tilt",
        "selfcheck",
        "map_unreliable",
        "step",
        "interrupted",
        "internal",
        "map_changed",
        "map_unreadable",
    }
    used["failed"].discard("cannot_")  # completed with the axes below
    assert used["failed"] | computed == set(service.FAILED)
    checks = Path(ptz_map_build.__file__).with_name("ptz_map_build_check.py")
    codes = set(re.findall(r'CheckFailed\("(\w+)"', source + checks.read_text("utf-8")))
    codes |= {"login", "no_answer", "not_onvif", "restarted", "stopped_early"}
    # What can end a running setup can also happen in the first check.
    codes |= {"camera_away", "camera_removed", "interrupted", "internal"}
    assert codes == set(service.REFUSED)


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0, "about 1 minute"),
        (300, "about 5 minutes"),
        (2930, "about 50 minutes"),
        (3600, "about 1 h"),
        (4500, "about 1 h 15 min"),
    ],
)
def test_time_left_is_rounded(seconds, text):
    assert service._duration(seconds) == text


def test_start_over_needs_its_own_button(client, build):
    build.plan(build.first, {"exit": 0, "sleep": 60})
    press(client, "start")
    build.wait_for_calls(2)
    press(client, "stop")
    build.end()
    assert 'name="start_over" value="1"' in text_of(client)
    build.plan(build.first, build.last())
    page = client.post("/camera-map/start", data=FORM, follow_redirects=True)
    assert "An unfinished setup is waiting" in page.get_data(as_text=True)
    assert build.job["state"] == "paused"
    press(client, "start", start_over="1")
    assert build.end()["state"] == "done"


def test_pause_says_whether_the_camera_finds_its_way_back(client, build):
    build.plan(build.first, {"exit": 0, "sleep": 60})
    press(client, "start")
    build.wait_for_calls(2)
    press(client, "pause")
    build.end()
    assert "The camera cannot find its way back alone yet" in text_of(client)
    build.plan({**build.last(), "sleep": 60})
    press(client, "continue")
    build.wait_for_calls(3)
    press(client, "pause")
    build.end()
    assert "finds the way back itself" in text_of(client)


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("switch", [True, False])
def test_unfinished_setup_says_that_no_bird_is_followed(client, build, switch, enabled):
    station = build.station
    ptz = {"enabled": enabled, "follow_with_map": switch}
    station.storage.update_ptz_config(0, {**station.active_camera()["ptz"], **ptz})
    follower = AutoPtzController(
        camera_provider=station.active_camera, worker_enabled=False
    )
    follower.use_map(station.map.follow)
    note = "birds are not followed until you finish or discard this setup"
    build.plan(build.first, {"exit": 0, "sleep": 60})
    press(client, "start")
    build.wait_for_calls(2)
    assert note not in text_of(client)
    press(client, "stop")
    build.end()
    assert (note in text_of(client)) is (switch and enabled)
    press(client, "discard")
    assert note not in text_of(client)


def test_zoom_can_be_measured_after_a_refused_try(client, build):
    zoom = {"status": "done", "summary": {"complete": False, "valid_up_to": 2.2}}
    build.run(build.first, {**build.last(5), "stages": stages(zoom=zoom)})
    assert "up to 2.2" in text_of(client)
    build.login["password"] = ""
    press(client, "zoom")
    assert build.end()["state"] == "refused"
    page = text_of(client)
    assert "up to 2.2" in page and 'action="/camera-map/zoom"' in page


@pytest.mark.parametrize("release", [True, False])
def test_release_of_an_arrow_is_told_from_a_stop(client, monkeypatch, release):
    seen = []
    monkeypatch.setattr(
        "core.ptz_core.stop", lambda _id, *, release: seen.append(release)
    )
    body = {"release": True} if release else None
    client.post("/api/v1/cameras/0/ptz/stop", json=body, headers=CSRF)
    assert seen == [release]
