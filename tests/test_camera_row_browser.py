"""The row below the live picture and the camera page, with a made-up camera map."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from typing import Any

import pytest
from flask import Flask

from config import get_config
from tests.browser_helpers import open_browser, submit_login
from tests.test_index_blueprint import local_db_app as local_db_app
from tests.test_live_picture_browser import FORMATS, WINDOWS, jpeg, served
from tests.test_live_picture_browser import camera as camera  # a fixture

pytestmark = pytest.mark.browser

ENGINES = pytest.mark.parametrize("engine", ["chromium", "firefox", "webkit"])
LONG = "Feeder by the old apple tree at the far end of the garden"
ROW = """() => {
    const visible = b => !b.hidden && getComputedStyle(b).display !== 'none';
    return [...document.querySelectorAll('#cameraRow button')].filter(visible).map(
        b => b.textContent.replace('⌂', '').trim()
            + (b.hasAttribute('data-going') ? ' >' : '')
            + (b.hasAttribute('aria-current') ? ' *' : ''));
}"""


def place(key: str, name: str, x: float = 0.5, **more: Any) -> dict[str, Any]:
    return {
        "id": key,
        "name": name,
        "x": x,
        "y": 0.5,
        "zoom": 1.0,
        "interval_min": None,
        "window": None,
        "dwell_s": 60,
        "last_attempt": None,
        "last_ok": None,
        "visits": 0,
        "reached": 0,
        "blocked": None,
        "blocked_text": None,
        **more,
    }


def drive(key: str = "d1", **more: Any) -> dict[str, Any]:
    return {
        "id": key,
        "kind": "visit",
        "active": True,
        "target": None,
        "phase": "moving",
        "outcome": None,
        "waiting": None,
        "seconds": 1.0,
        "to_home": False,
        "to_place": None,
        "still_there": False,
        "failed": False,
        "text": "Moving…",
        **more,
    }


class Camera:
    """Answers as the camera map does, without a camera."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, str]] = []
        self.refuse = ""
        self.state: dict[str, Any] = {
            "available": True,
            "problem": None,
            "setup": "",
            "setup_running": False,
            "camera_id": 0,
            "map": {"id": "m1", "width": 1400, "height": 560},
            "position": {
                "state": "known",
                "reason": "",
                "text": "",
                "seen_at": "2026-12-29T10:00:00+00:00",
                "pan": 0.0,
                "tilt": 0.0,
                "zoom": 1.0,
                "outline": [[0.3, 0.2], [0.6, 0.2], [0.6, 0.7], [0.3, 0.7]],
            },
            "at_home": True,
            "at_place": None,
            "drive": None,
            "follows_birds": False,
            "places": [place("a", "A", 0.2), place("b", "B", 0.4), place("c", "Nest")],
            "waiting_place": None,
            "home_chosen": True,
            "presets_of_earlier_homes": None,
            "patrol": {"enabled": False, "text": "Off", "next_at": None},
            "close_ups": True,
            "false_alarms": {"suggested": 0, "paused": 0},
        }

    def now(self, *_args: Any) -> dict[str, Any]:
        return copy.deepcopy(self.state)

    def answer(self, route: Any) -> None:
        request = route.request
        action = request.url.split("/api/v1/ptz-map/")[1].split("?")[0]
        if action == "overview.jpg":
            route.fulfill(content_type="image/jpeg", body=jpeg((1400, 560)))
            return
        if request.method != "GET":
            self.asked.append((action, request.post_data or ""))
            if self.refuse:
                body = {"status": "error", "message": self.refuse}
                route.fulfill(status=409, json=body)
                return
        if action in ("birds", "areas"):
            self.asked.append((action, ""))
            route.fulfill(json={"available": False})
            return
        route.fulfill(json={"status": "success", **self.now()})


@pytest.fixture
def ptz(monkeypatch: pytest.MonkeyPatch, camera: Any) -> Iterator[Camera]:
    from web.services import ptz_map_service

    camera(FORMATS["16:9"])
    made = Camera()
    monkeypatch.setattr(ptz_map_service, "status", made.now)
    monkeypatch.setitem(get_config(), "STREAM_SOURCE_MODE", "direct")
    yield made


def open_page(
    browser: Any,
    base: str,
    ptz: Camera,
    window: tuple[int, int] = (1280, 720),
    path: str = "/",
    logged_in: bool = True,
) -> Any:
    context = browser.new_context(
        viewport={"width": window[0], "height": window[1]}, has_touch=window[0] < 500
    )
    page = context.new_page()
    page.errors = []
    page.on("pageerror", lambda error: page.errors.append(str(error)))
    page.route("**/api/v1/ptz-map/**", ptz.answer)
    page.route(
        "**/video_feed*",
        lambda route: route.fulfill(
            content_type="image/jpeg", body=jpeg(FORMATS["16:9"])
        ),
    )
    if logged_in:
        page.goto(base + "/login", wait_until="load")
        submit_login(page)
    page.goto(base + path, wait_until="load")
    return page


def shows(page: Any, *row: str) -> None:
    """Wait for the row: the status comes from the page's own request."""
    wanted = json.dumps(json.dumps(row, separators=(",", ":")))
    page.wait_for_function(
        f"() => JSON.stringify(({ROW})()) === {wanted}", timeout=5000
    )


def asked(page: Any, ptz: Camera, action: str) -> str:
    """Wait until the newest request is this one; what was sent with it."""
    for _ in range(50):
        if ptz.asked and ptz.asked[-1][0] == action:
            return ptz.asked[-1][1]
        page.wait_for_timeout(100)
    raise AssertionError(f"{action} was not asked for: {ptz.asked}")


def ask_again(page: Any) -> None:
    page.evaluate("window.wmCameraStatus.load()")


@ENGINES
def test_the_filled_button_is_where_the_camera_is(
    local_db_app: Flask, ptz: Camera, engine: str
) -> None:
    with served(local_db_app) as base, open_browser(engine) as browser:
        page = open_page(browser, base, ptz)
        shows(page, "Home *", "A", "B", "Nest")
        filled = "getComputedStyle(document.querySelector('%s')).backgroundColor"
        home = page.evaluate(filled % ".camera-row__home")
        other = page.evaluate(filled % "[data-place=a]")
        assert home != other

        ptz.state.update(at_home=False, at_place="b")
        ask_again(page)
        shows(page, "Home", "A", "B *", "Nest")
        page.wait_for_timeout(400)  # colours change softly
        assert page.evaluate(filled % "[data-place=b]") == home
        page.locator("[data-place=b]").hover()
        page.wait_for_timeout(400)
        assert page.evaluate(filled % "[data-place=b]") == home, "also under a mouse"

        ptz.state.update(at_place=None)
        ask_again(page)
        shows(page, "Home", "A", "B", "Nest")

        # The place chosen as Home has one button, and that says Home.
        ptz.state.update(at_home=True, at_place="b", waiting_place="b")
        ask_again(page)
        shows(page, "Home *", "A", "Nest")
        page.reload(wait_until="load")
        shows(page, "Home *", "A", "Nest")
        link = page.get_by_role("link", name="Camera map", exact=False)
        assert link.get_attribute("href") == "/camera-map"
        assert not page.errors


@ENGINES
def test_a_press_drives_and_stop_appears(
    local_db_app: Flask, ptz: Camera, engine: str
) -> None:
    with served(local_db_app) as base, open_browser(engine) as browser:
        page = open_page(browser, base, ptz)
        ptz.state.update(at_home=False, drive=drive(to_place="b"))
        page.get_by_role("button", name="B", exact=True).click()
        shows(page, "Home", "A", "B >", "Nest", "Stop")
        assert ptz.asked == [("places/b/visit", "{}")]
        assert "Driving to B" in page.locator("#cameraRowState").text_content()

        # With the keyboard; Safari gives a clicked button no focus.
        page.get_by_role("button", name="Stop", exact=True).focus()
        page.keyboard.press("Enter")
        asked(page, ptz, "stop")
        stopped = drive(active=False, outcome="stopped", text="Stopped")
        ptz.state.update(drive=stopped)
        shows(page, "Home", "A", "B", "Nest")
        assert page.evaluate("document.activeElement.textContent").endswith("Home")
        assert page.locator(".wm-toast").count() == 0, "a Stop is no fault"

        ptz.state.update(drive=drive("d2", kind="home", to_home=True))
        page.locator(".camera-row__home").click()
        asked(page, ptz, "home")
        shows(page, "Home >", "A", "B", "Nest", "Stop")
        there = drive("d2", kind="home", active=False, outcome="home", text="At Home")
        ptz.state.update(drive=there, at_home=True)
        shows(page, "Home *", "A", "B", "Nest")
        assert page.locator(".wm-toast").count() == 0
        assert not page.errors


@ENGINES
def test_only_what_went_wrong_is_said(
    local_db_app: Flask, ptz: Camera, engine: str
) -> None:
    trouble = "Not reached: too dark to find the way"
    failed = drive(active=False, outcome="dark", failed=True, text=trouble)
    with served(local_db_app) as base, open_browser(engine) as browser:
        ptz.state.update(at_home=False, drive=failed)
        page = open_page(browser, base, ptz)
        page.wait_for_timeout(300)
        assert page.locator(".wm-toast").count() == 0, "history is not news"

        ptz.state.update(drive=drive("d2", to_place="a"))
        page.get_by_role("button", name="A", exact=True).click()
        shows(page, "Home", "A >", "B", "Nest", "Stop")
        ptz.state.update(drive={**failed, "id": "d2"})
        shows(page, "Home", "A", "B", "Nest")
        toast = page.locator(".wm-toast")
        toast.wait_for()
        assert trouble in toast.text_content()
        box = toast.bounding_box()
        assert box["y"] >= 0 and box["y"] + box["height"] <= 720, "in sight"

        said = page.locator("#cameraRowState")
        ptz.state["position"].update(state="unknown", reason="waiting")
        page.wait_for_timeout(1500)
        assert said.text_content() == trouble, "read aloud, and not wiped away"

        ptz.refuse = "The camera is in use by another task."
        page.get_by_role("button", name="B", exact=True).click()
        page.get_by_text(ptz.refuse).first.wait_for()
        shows(page, "Home", "A", "B", "Nest")
        assert not page.errors


@ENGINES
def test_picture_and_row_fit_into_the_window(
    local_db_app: Flask, ptz: Camera, camera: Any, engine: str
) -> None:
    measure = """() => {
        const box = s => document.querySelector(s).getBoundingClientRect();
        const picture = box('.stream-container'), row = box('#cameraRow');
        const next = box('#last24hSummarySection');
        const tabs = parseFloat(getComputedStyle(document.body).paddingBottom);
        return {
            picture: [picture.left, picture.right], row: [row.left, row.right],
            gap: row.top - picture.bottom, end: innerHeight - tabs - row.bottom,
            next: next.top - row.bottom, blocks: next.width, width: picture.width,
            overflow: document.documentElement.scrollWidth - innerWidth,
            targets: Math.min(...[...document.querySelectorAll('#cameraRow button, #cameraRow a')]
                .filter(b => !b.hidden).map(b => b.getBoundingClientRect().height)),
        };
    }"""
    with served(local_db_app) as base, open_browser(engine) as browser:
        for size in FORMATS.values():
            camera(size)
            for window in WINDOWS:
                if window == (844, 390):
                    continue  # no room for both beside each other
                page = open_page(browser, base, ptz, window)
                seen = page.evaluate(measure)
                case = f"{size} at {window}: {seen}"
                assert seen["row"] == pytest.approx(seen["picture"], abs=1), case
                assert 0 <= seen["gap"] <= 8 and 0 <= seen["next"] <= 12, case
                assert seen["end"] >= 0 and seen["overflow"] <= 0, case
                wide = seen["width"] == pytest.approx(seen["blocks"], abs=1)
                assert wide or seen["end"] <= 14, case
                assert seen["targets"] >= 44, case
                page.context.close()


@ENGINES
def test_many_places_scroll_and_home_and_stop_stay(
    local_db_app: Flask, ptz: Camera, engine: str
) -> None:
    names = [LONG, "Nest box", "Pond", "Hedge", "Compost", "Roof", "Lawn", "Fence"]
    ptz.state["places"] = [place(f"p{i}", n) for i, n in enumerate(names)]
    ptz.state.update(at_home=False, drive=drive(to_place="p6"))
    inside = """selector => {
        const b = document.querySelector(selector).getBoundingClientRect();
        const top = document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2);
        return b.left >= 0 && b.right <= innerWidth + 1
            && document.querySelector(selector).contains(top);
    }"""
    with served(local_db_app) as base, open_browser(engine) as browser:
        for window in ((390, 844), (1280, 720)):
            page = open_page(browser, base, ptz, window)
            overflow = "document.documentElement.scrollWidth - innerWidth"
            assert page.evaluate(overflow) <= 0
            for part in (".camera-row__home", "#cameraRowStop", "[data-place=p6]"):
                assert page.evaluate(inside, part), (window, part)
            page.evaluate("""() => {
                for (const s of ['#cameraRow', '#cameraRowPlaces'])
                    document.querySelector(s).scrollLeft = 9999;
            }""")
            for part in (".camera-row__home", "#cameraRowStop", ".camera-row__map"):
                if part == ".camera-row__map" and window[0] == 390:
                    continue  # below Stop while the camera drives
                assert page.evaluate(inside, part), (window, part)
            page.context.close()


@ENGINES
def test_no_row_and_no_gap_without_a_map_or_a_login(
    local_db_app: Flask, ptz: Camera, engine: str
) -> None:
    measure = """() => {
        const box = s => document.querySelector(s).getBoundingClientRect();
        const picture = box('.stream-container');
        return [box('#last24hSummarySection').top - picture.bottom,
                innerHeight - picture.bottom];
    }"""
    with served(local_db_app) as base, open_browser(engine) as browser:
        for logged_in in (False, True):
            if logged_in:
                ptz.state = {
                    "available": False,
                    "problem": None,
                    "setup": "",
                    "setup_running": False,
                }
            page = open_page(browser, base, ptz, logged_in=logged_in)
            urls: list[str] = []
            page.on("request", lambda request, urls=urls: urls.append(request.url))
            page.reload(wait_until="load")
            page.wait_for_timeout(300)
            assert page.locator("#cameraRow").count() == 0
            gap, below = page.evaluate(measure)
            assert 0 <= gap <= 8 and 0 <= below <= 12
            assert not [url for url in urls if "ptz-map" in url or "camera_" in url]
            page.context.close()


@ENGINES
def test_camera_page_has_everything_and_one_live_picture(
    local_db_app: Flask, ptz: Camera, engine: str
) -> None:
    with served(local_db_app) as base, open_browser(engine) as browser:
        for window in ((1280, 720), (1512, 860), (390, 844)):
            ptz.asked.clear()
            page = open_page(browser, base, ptz, window, "/login")
            feeds: list[str] = []
            page.on(
                "request",
                lambda request, feeds=feeds: (
                    feeds.append(request.url) if "video_feed" in request.url else None
                ),
            )
            page.goto(base + "/camera-map", wait_until="load")
            page.wait_for_timeout(300)
            assert len(feeds) == 1, "one live picture"
            assert not ptz.asked, "the birds are asked for when they are opened"
            tops = page.evaluate("""() => ['.stream-container', '#cameraMapPicture',
                '#cameraMapHome', '#cameraMapPlaces', '#cameraMapBirds',
                '.camera-page__more'].map(s =>
                    document.querySelector(s).getBoundingClientRect().top)""")
            assert tops == sorted(tops)
            assert tops[2] + 44 <= window[1] + 60, "picture and map are seen together"
            overflow = "document.documentElement.scrollWidth - innerWidth"
            assert page.evaluate(overflow) <= 0
            assert not page.errors
            page.context.close()


@ENGINES
def test_camera_page_drives_by_click_rectangle_place_and_home(
    local_db_app: Flask, ptz: Camera, engine: str
) -> None:
    with served(local_db_app) as base, open_browser(engine) as browser:
        page = open_page(browser, base, ptz, (1280, 720), "/camera-map")
        picture = page.locator("#cameraMapPicture")
        box = picture.bounding_box()
        picture.click(position={"x": box["width"] * 0.7, "y": box["height"] * 0.5})
        body = asked(page, ptz, "go")
        assert json.loads(body)["map_id"] == "m1"
        assert json.loads(body)["x"] == pytest.approx(0.7, abs=0.02)

        left, top = box["x"], box["y"]
        ptz.asked.clear()
        page.mouse.move(left + box["width"] * 0.2, top + box["height"] * 0.3)
        page.mouse.down()
        page.mouse.move(left + box["width"] * 0.4, top + box["height"] * 0.7, steps=5)
        page.mouse.up()
        body = asked(page, ptz, "go")
        assert json.loads(body)["area"] == pytest.approx([0.2, 0.3, 0.4, 0.7], abs=0.02)

        ptz.state.update(drive=drive(kind="spot"), at_home=False)
        page.get_by_role("button", name="Go to B").click()
        page.wait_for_function(
            "() => !document.getElementById('cameraMapStop').disabled"
        )
        asked(page, ptz, "places/b/visit")
        page.locator("#cameraMapStop").click()
        asked(page, ptz, "stop")
        page.locator("#cameraMapHome").click()
        asked(page, ptz, "home")

        page.locator("#cameraMapBirds > summary").click()
        asked(page, ptz, "areas")
        assert "birds" in [action for action, _body in ptz.asked]
        assert not page.errors


@ENGINES
@pytest.mark.parametrize("path", ["/", "/camera-map"])
def test_moves_of_the_live_picture_are_noticed(
    local_db_app: Flask, ptz: Camera, engine: str, path: str
) -> None:
    """The home button of the picture works on both pages without a false alarm,
    and both look again soon."""
    here = ".camera-row__home[aria-current]"
    with served(local_db_app) as base, open_browser(engine) as browser:
        page = open_page(browser, base, ptz)
        auto = {"camera_id": 0, "home_on_map": True, "enabled": False}
        page.route(
            "**/api/v1/ptz/auto/status",
            lambda route: route.fulfill(json={"auto_ptz": auto}),
        )
        page.route(
            "**/api/v1/ptz/auto/return-overview",
            lambda route: route.fulfill(json={"status": "success", "message": ""}),
        )
        page.goto(base + path, wait_until="load")
        page.errors.clear()  # Safari counts requests ended by leaving a page
        page.wait_for_function("() => !document.getElementById('ptzDpadHome').disabled")
        page.evaluate("""() => {
            window.looks = 0;
            window.wmCameraStatus.onStatus(() => { window.looks += 1; });
        }""")
        ptz.state.update(at_home=False)
        with page.expect_response("**/return-overview"):
            page.evaluate("document.getElementById('ptzDpadHome').click()")
        page.wait_for_function("() => window.looks > 0", timeout=3000)
        assert page.locator(".wm-toast").count() == 0
        if path == "/":
            page.wait_for_function(f"() => !document.querySelector('{here}')")
        assert not page.errors


@ENGINES
def test_the_newest_press_counts(local_db_app: Flask, ptz: Camera, engine: str) -> None:
    """The answer to the first press comes after the second press."""
    with served(local_db_app) as base, open_browser(engine) as browser:
        page = open_page(browser, base, ptz)
        page.evaluate("""() => {
            const real = window.fetch;
            window.answers = [];
            window.fetch = (url, options) => String(url).includes('/visit')
                ? new Promise(done => window.answers.push(done)) : real(url, options);
        }""")
        page.locator("[data-place=a]").click()
        page.locator("[data-place=b]").click()
        shows(page, "Home", "A", "B >", "Nest", "Stop")
        answer = """([place, state]) => window.answers.shift()(new Response(
            JSON.stringify({status: 'success', ...state,
                drive: {...state.drive, to_place: place}})))"""
        state = {**ptz.now(), "at_home": False, "drive": drive()}
        page.evaluate(answer, ["a", state])
        page.wait_for_timeout(200)
        shows(page, "Home", "A", "B >", "Nest", "Stop")
        page.evaluate(answer, ["b", state])
        page.wait_for_timeout(200)
        shows(page, "Home", "A", "B >", "Nest", "Stop")

        # A slow answer to A after B was refused: the camera drives to A.
        page.locator("[data-place=a]").click()
        page.locator("[data-place=b]").click()
        refused = """message => window.answers.pop()(new Response(
            JSON.stringify({status: 'error', message}), {status: 409}))"""
        page.evaluate(refused, "Too dark")
        page.get_by_text("Too dark").first.wait_for()
        page.wait_for_timeout(5500)  # nothing is asked while an answer is missing
        ptz.state.update(at_home=False, drive=drive("d9", to_place="a"))
        page.evaluate(answer, ["a", state])
        page.wait_for_function(
            "() => document.querySelector('[data-place=a]').hasAttribute('data-going')",
            timeout=1500,
        )
        shows(page, "Home", "A >", "B", "Nest", "Stop")


@ENGINES
def test_a_press_after_the_login_expired_leads_to_the_login(
    local_db_app: Flask, ptz: Camera, engine: str
) -> None:
    with served(local_db_app) as base, open_browser(engine) as browser:
        page = open_page(browser, base, ptz)
        # Without its session a page is refused with an error page, not with JSON.
        page.route(
            "**/visit",
            lambda route: route.fulfill(
                status=403, content_type="text/html", body="<p>Bad Request</p>"
            ),
        )
        page.get_by_role("button", name="A", exact=True).click()
        page.get_by_text("Reload it and try again").first.wait_for()

        # As after a logout in another tab: the answer is the login page.
        page.evaluate("""() => {
            const real = window.fetch;
            window.fetch = (url, options) => String(url).includes('/visit')
                ? Promise.resolve({redirected: true, url: '/login?next=x'})
                : real(url, options);
        }""")
        page.get_by_role("button", name="B", exact=True).click()
        page.wait_for_url("**/login?next=*")


def test_old_addresses_of_the_map_on_live_lead_to_the_camera_page(
    local_db_app: Flask, ptz: Camera
) -> None:
    with served(local_db_app) as base, open_browser() as browser:
        page = open_page(browser, base, ptz)
        page.goto(base + "/login")
        page.goto(base + "/#cameraMapBirds", wait_until="load")
        page.wait_for_url("**/camera-map#cameraMapBirds")
        assert page.locator("#cameraMapBirds").get_attribute("open") is not None
