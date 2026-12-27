"""The large photo view must reach full size however late its photo arrives.

Regression: while a photo loaded, the image area was only as high as the
"Previous / Next" swipe text. That height became the photo's limit, and the
area was then measured from the photo it had just limited (43 x 24 px).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from threading import BoundedSemaphore, Thread
from typing import Any

import cv2
import numpy as np
import pytest
from flask import Flask
from werkzeug.serving import make_server

from tests.test_surface_routes_local_db import _seed_detection
from tests.test_surface_routes_local_db import local_db_app as local_db_app
from utils.db import closing_connection
from utils.path_manager import get_path_manager

BBOX = (0.40, 0.35, 0.15, 0.25)
SPECIES_URL = "/species/overview?species_key=Parus_major"
OPTIMIZED = "**/uploads/derivatives/optimized/**"
VIEWPORTS = {
    "desktop": {"width": 1280, "height": 900},
    "phone": {"width": 390, "height": 844},
}

MEASURE = """() => {
  const modal = document.querySelector('.gallery-modal.show');
  const rect = selector => {
    const r = modal.querySelector(selector).getBoundingClientRect();
    return {x: r.x, y: r.y, w: r.width, h: r.height};
  };
  const img = modal.querySelector('.wm-image-viewer__img');
  const viewer = modal.querySelector('.wm-image-viewer');
  return {
    id: modal.id,
    width: img.clientWidth, height: img.clientHeight,
    zoomed: viewer.classList.contains('wm-image-viewer--zoomed'),
    loading: viewer.classList.contains('wm-image-viewer--loading'),
    spinner: getComputedStyle(viewer, '::after').animationName,
    viewer: rect('.wm-image-viewer'), region: rect('.wm-modal__image'),
    toolbar: rect('.wm-bird-editor__toolbar'), photo: rect('.wm-image-viewer__img'),
    box: modal.querySelector('[data-editor-object-key]') && rect('[data-editor-object-key]'),
  };
}"""

SETTLED = """() => {
  const modal = document.querySelector('.gallery-modal.show');
  const img = modal && modal.querySelector('.wm-image-viewer__img');
  return img && img.complete && img.naturalWidth > 1
    && getComputedStyle(modal).opacity === '1'
    && !document.getAnimations().some(a => a.effect.target === img
      || a.effect.target?.contains?.(img));
}"""


def _seed_photos(app_config_dir: Path, count: int) -> None:
    paths = get_path_manager(str(app_config_dir))
    frame = np.full((1080, 1920, 3), 120, np.uint8)
    for index in range(count):
        stamp = f"20261014_10{index * 10:02d}00"
        filename = f"{stamp}_photo{index}.jpg"
        paths.ensure_date_structure(stamp[:8])
        webp = filename.replace(".jpg", ".webp")
        thumb = filename.replace(".jpg", "_crop_1.webp")
        cv2.imwrite(str(paths.get_original_path(filename)), frame)
        cv2.imwrite(str(paths.get_derivative_path(webp, "optimized")), frame)
        cv2.imwrite(str(paths.get_derivative_path(thumb, "thumb")), frame[:512, :512])
        with closing_connection() as conn:
            _seed_detection(
                conn,
                filename=filename,
                timestamp=stamp,
                species="Parus_major",
                decision_state="confirmed",
                bbox=BBOX,
            )


@pytest.fixture
def base_url(local_db_app: Flask, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    # The test server notices closed pages late; do not inherit their places.
    monkeypatch.setattr(
        "web.blueprints.live_stream._live_client_slots",
        BoundedSemaphore(8),
        raising=False,
    )
    server = make_server("127.0.0.1", 0, local_db_app, threaded=True)
    Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture(params=["chromium", "firefox", "webkit"])
def browser(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Any]:
    """Every engine that is installed; WebKit stands for Safari and iPhones."""
    api = pytest.importorskip("playwright.sync_api")
    # macOS 27 denies Firefox started from a terminal its usual data folder
    # (Mozilla bug 2060476). Other engines ignore these variables.
    data = str(tmp_path_factory.mktemp("firefox"))
    env = {**os.environ, "MOZ_APP_DATA": data, "MOZ_LOCAL_APP_DATA": data}
    with api.sync_playwright() as playwright:
        try:
            engine = getattr(playwright, request.param).launch(env=env)
        except api.Error as error:
            if "Executable doesn't exist" in str(error) or "dependencies" in str(error):
                pytest.skip(f"{request.param} for Playwright is unavailable")
            raise
        yield engine
        engine.close()


def _open_page(browser: Any, url: str, viewport: str, mode: str) -> Any:
    page = browser.new_page(viewport=VIEWPORTS[viewport])
    page.add_init_script(
        "if (!localStorage.wmb_modal_zoom_pref)"
        f" localStorage.wmb_modal_zoom_pref = '{mode}'"
    )
    page.goto(url)
    return page


def _open_first_photo(page: Any) -> None:
    page.locator('.wm-tile__button[data-bs-toggle="modal"]').first.click()
    page.wait_for_function(
        "() => { const m = document.querySelector('.gallery-modal.show');"
        " return m && getComputedStyle(m).opacity === '1'; }"
    )


def _set_mode(page: Any, mode: str) -> None:
    page.locator(
        f'.gallery-modal.show [data-action="set-smart-zoom"][data-view-mode="{mode}"]'
    ).click()


def _assert_full_size(page: Any, viewport: str) -> dict:
    page.wait_for_function(SETTLED)
    page.wait_for_timeout(100)
    m = page.evaluate(MEASURE)
    assert not m["loading"]
    # 16:9 photo: limited by the dialog's width on both test viewports.
    assert m["width"] > VIEWPORTS[viewport]["width"] * 0.85, m
    assert m["height"] == pytest.approx(m["width"] * 9 / 16, abs=2), m
    x, y, w, h = BBOX
    photo, box = m["photo"], m["box"]
    assert box["x"] == pytest.approx(photo["x"] + x * photo["w"], abs=2), m
    assert box["y"] == pytest.approx(photo["y"] + y * photo["h"], abs=2), m
    assert box["w"] == pytest.approx(w * photo["w"], abs=2), m
    assert box["h"] == pytest.approx(h * photo["h"], abs=2), m
    return m


@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("viewport", ["desktop", "phone"])
def test_delayed_photo_reaches_full_size(
    base_url: str, browser: Any, tmp_path: Path, viewport: str, count: int
) -> None:
    _seed_photos(tmp_path / "output", count)
    page = _open_page(browser, base_url + SPECIES_URL, viewport, "zoom")
    held: list[Any] = []
    page.route(OPTIMIZED, lambda route: held.append(route))
    _open_first_photo(page)
    page.wait_for_timeout(300)

    waiting = page.evaluate(MEASURE)
    assert held, "the photo request should still be waiting"
    assert waiting["loading"] and waiting["spinner"] == "spin"
    assert waiting["viewer"]["h"] >= 180, waiting
    assert (
        waiting["viewer"]["y"] + waiting["viewer"]["h"] <= waiting["toolbar"]["y"] + 1
    ), waiting

    for route in held:
        route.continue_()
    assert _assert_full_size(page, viewport)["zoomed"]
    _set_mode(page, "full")
    page.wait_for_function(
        "() => !document.querySelector('.gallery-modal.show .wm-image-viewer--zoomed')"
    )
    assert not _assert_full_size(page, viewport)["zoomed"]
    _set_mode(page, "zoom")
    assert _assert_full_size(page, viewport)["zoomed"]


@pytest.mark.parametrize("viewport", ["desktop", "phone"])
def test_previous_next_and_cached_photo_keep_full_size(
    base_url: str, browser: Any, tmp_path: Path, viewport: str
) -> None:
    _seed_photos(tmp_path / "output", 3)
    page = _open_page(browser, base_url + SPECIES_URL, viewport, "zoom")
    held: list[Any] = []
    page.route(OPTIMIZED, lambda route: held.append(route))
    _open_first_photo(page)
    seen = []
    # Next, next, then back to a photo that is already in the browser cache.
    for step in (None, ".next-btn", ".next-btn", ".prev-btn"):
        if step:
            before = page.evaluate(MEASURE)["id"]
            page.locator(f".gallery-modal.show {step}").click()
            page.wait_for_function(
                "id => { const m = document.querySelector('.gallery-modal.show');"
                " return m && m.id !== id && getComputedStyle(m).opacity === '1'; }",
                arg=before,
            )
        page.wait_for_timeout(200)
        while held:
            held.pop().continue_()
        seen.append(_assert_full_size(page, viewport)["id"])
    assert len(set(seen)) == 3 and seen[3] == seen[1]


def test_photo_grows_again_with_the_window(
    base_url: str, browser: Any, tmp_path: Path
) -> None:
    _seed_photos(tmp_path / "output", 2)
    page = _open_page(browser, base_url + SPECIES_URL, "desktop", "full")
    _open_first_photo(page)
    full = _assert_full_size(page, "desktop")
    page.set_viewport_size({"width": 1280, "height": 480})
    page.wait_for_function(
        "h => document.querySelector('.gallery-modal.show .wm-image-viewer__img')"
        ".clientHeight < h",
        arg=full["height"] - 50,
    )
    page.set_viewport_size(VIEWPORTS["desktop"])
    page.wait_for_timeout(200)
    assert _assert_full_size(page, "desktop")["height"] == full["height"]
