"""How large the live picture is: as wide as the blocks below, never too tall."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from threading import Thread
from typing import Any

import numpy as np
import pytest
from flask import Flask
from PIL import Image
from werkzeug.serving import make_server

from tests.browser_helpers import open_browser
from tests.test_index_blueprint import local_db_app as local_db_app

pytestmark = pytest.mark.browser

WINDOWS = [(390, 844), (844, 390), (1280, 720), (1512, 860), (1920, 1080), (2560, 1440)]
FORMATS = {"16:9": (640, 360), "4:3": (640, 480)}
MEASURE = """() => {
    const box = selector => document.querySelector(selector).getBoundingClientRect();
    const picture = box('.stream-container'), video = box('.stream-embed');
    const blocks = box('#last24hSummarySection');
    return {
        left: picture.left, right: picture.right, width: picture.width,
        bottom: picture.bottom + scrollY, height: picture.height,
        aspect: video.width / video.height,
        blocksLeft: blocks.left, blocksRight: blocks.right, blocksWidth: blocks.width,
        overflow: document.documentElement.scrollWidth - innerWidth,
        tabs: parseFloat(getComputedStyle(document.body).paddingBottom),
    };
}"""


@contextmanager
def served(app: Flask) -> Iterator[str]:
    server = make_server("127.0.0.1", 0, app, threaded=True)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)


def jpeg(size: tuple[int, int]) -> bytes:
    data = BytesIO()
    Image.new("RGB", size, (70, 100, 70)).save(data, format="JPEG")
    return data.getvalue()


@pytest.fixture
def camera(local_db_app: Flask, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The app with a frame the test chooses; None: the camera is not ready yet."""
    from web.blueprints import index

    monkeypatch.setitem(index.config, "STREAM_SOURCE_MODE", "direct")
    local_db_app.context_processor(lambda: {"local_development": False})

    def show(size: tuple[int, int] | None) -> None:
        frame = None if size is None else np.zeros((size[1], size[0], 3), np.uint8)
        monkeypatch.setattr(
            index._detection_manager, "get_display_frame", lambda: frame
        )

    show(None)
    return show


def open_live(browser: Any, base: str, window: tuple[int, int], picture: bytes) -> Any:
    page = browser.new_page(viewport={"width": window[0], "height": window[1]})
    page.route(
        "**/video_feed*",
        lambda route: route.fulfill(content_type="image/jpeg", body=picture),
    )
    page.goto(base + "/", wait_until="load")
    return page


@pytest.mark.parametrize("engine", ["chromium", "firefox", "webkit"])
def test_picture_fills_the_window_without_leaving_it(
    local_db_app: Flask, camera: Any, engine: str
) -> None:
    with served(local_db_app) as base, open_browser(engine) as browser:
        for name, size in FORMATS.items():
            camera(size)
            for window in WINDOWS:
                case = f"{name} at {window[0]}x{window[1]}"
                page = open_live(browser, base, window, jpeg(size))
                seen = page.evaluate(MEASURE)
                assert seen["overflow"] <= 0, case
                assert seen["aspect"] == pytest.approx(size[0] / size[1], abs=0.01)
                assert seen["left"] - seen["blocksLeft"] == pytest.approx(
                    seen["blocksRight"] - seen["right"], abs=1.5
                ), f"{case}: centred"
                room = window[1] - seen["tabs"] - seen["bottom"]
                full = seen["width"] == pytest.approx(seen["blocksWidth"], abs=1)
                if window != (844, 390):  # a phone held sideways has no room
                    assert room >= 0, f"{case}: the end is in the window"
                    assert full or room <= 12, f"{case}: neither wide nor tall"
                assert seen["height"] >= 200, case
                page.close()


@pytest.mark.parametrize("engine", ["chromium", "firefox", "webkit"])
def test_no_black_line_at_any_edge(
    local_db_app: Flask, camera: Any, engine: str
) -> None:
    """The video is scaled to whole pixels, so its shape differs a little from the
    frame of the camera; what is behind the picture is black."""
    camera((800, 448))
    with served(local_db_app) as base, open_browser(engine) as browser:
        for height in (720, 860, 1080):
            page = open_live(browser, base, (1512, height), jpeg((640, 358)))
            page.wait_for_timeout(400)  # the loading picture fades out
            shot = page.locator(".stream-container").screenshot()
            seen = np.asarray(Image.open(BytesIO(shot)).convert("L"))
            middle, centre = seen.shape[0] // 2, seen.shape[1] // 2
            for edge in (
                seen[:5, centre],
                seen[-5:, centre],
                seen[middle, :5],
                seen[middle, -5:],
            ):
                assert edge.min() > 60, (height, edge.tolist())
            page.close()


def test_nothing_moves_when_the_camera_format_is_known(
    local_db_app: Flask, camera: Any
) -> None:
    """The page opens in the right shape: from the server, or as it was last time."""
    watch = """
        window.sizes = new Set();
        new MutationObserver((_, self) => {
            const picture = document.querySelector('.stream-container');
            if (!picture) return;
            self.disconnect();
            new ResizeObserver(() => sizes.add(
                Math.round(picture.offsetWidth) + 'x' + Math.round(picture.offsetHeight)
            )).observe(picture);
        }).observe(document, {childList: true, subtree: true});
    """
    size = FORMATS["4:3"]
    with served(local_db_app) as base, open_browser() as browser:
        context = browser.new_context(viewport={"width": 1512, "height": 860})
        context.add_init_script(watch)
        context.route(
            "**/video_feed*",
            lambda route: route.fulfill(content_type="image/jpeg", body=jpeg(size)),
        )
        page = context.new_page()
        for frame in (size, None):
            camera(frame)
            page.goto(base + "/", wait_until="load")
            page.wait_for_timeout(300)
            assert len(page.evaluate("[...sizes]")) == 1, frame


@pytest.mark.parametrize("bar", ["visible", "hidden"])
def test_styles_alone_know_where_the_picture_begins(
    local_db_app: Flask, camera: Any, bar: str
) -> None:
    """A slow page is drawn before its script has measured: nothing may jump then."""
    camera(FORMATS["4:3"])
    with served(local_db_app) as base, open_browser() as browser:
        for width, height in WINDOWS:
            context = browser.new_context(viewport={"width": width, "height": height})
            context.add_init_script(f"localStorage.setItem('wmb-status-rail', '{bar}')")
            page = context.new_page()
            page.goto(base + "/", wait_until="load")
            page.wait_for_timeout(200)
            measured = page.evaluate(MEASURE)["height"]
            page.evaluate(
                "document.querySelector('.stream-wrapper')"
                ".style.removeProperty('--stream-top')"
            )
            styled = page.evaluate(MEASURE)["height"]
            assert styled == pytest.approx(measured, abs=0.6), (width, height)
            context.close()


def test_picture_makes_room_when_the_status_bar_appears(
    local_db_app: Flask, camera: Any
) -> None:
    camera(FORMATS["16:9"])
    with served(local_db_app) as base, open_browser() as browser:
        page = open_live(browser, base, (1512, 860), jpeg(FORMATS["16:9"]))
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        before = page.evaluate(MEASURE)
        page.locator("#appBarStatusRailToggle").click()
        page.wait_for_timeout(300)
        after = page.evaluate(MEASURE)
        assert after["height"] < before["height"]
        assert after["bottom"] <= 860
        assert not errors
