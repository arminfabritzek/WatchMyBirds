"""Thumbnails must load whatever other pages are open, and recover from failures.

Regression: every open page holds one live connection, and each held one of
eight server threads, also for 20 seconds after the page was closed.
"""

from __future__ import annotations

import http.client
import time
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from threading import BoundedSemaphore, Thread
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from flask import Flask

import main
from tests.test_photo_view_browser import (
    SPECIES_URL,
    VIEWPORTS,
    _open_first_photo,
    _seed_photos,
)
from tests.test_photo_view_browser import base_url as base_url
from tests.test_photo_view_browser import browser as browser
from tests.test_surface_routes_local_db import local_db_app as local_db_app
from utils.live_event_bus import LiveEventBus

THUMBS = "/uploads/derivatives/thumbs/"
OPTIMIZED = "/uploads/derivatives/optimized/"
THUMB_URL = "/uploads/derivatives/thumbs/2026-10-14/20261014_100000_photo0_crop_1.webp"
LIVE_URL = "/api/v1/stream/detections/sse"


@pytest.fixture
def waitress_port(
    local_db_app: Flask, monkeypatch: pytest.MonkeyPatch
) -> Iterator[int]:
    """The app on Waitress with exactly the options main() passes."""
    from waitress.server import create_server

    # Pages from earlier browser tests may still hold places in this process.
    monkeypatch.setattr(
        "web.blueprints.live_stream._live_client_slots",
        BoundedSemaphore(8),
        raising=False,
    )

    runtime = (local_db_app, MagicMock())
    with (
        patch.object(main, "_create_runtime", return_value=runtime),
        patch("waitress.serve") as serve,
        patch("signal.signal"),
    ):
        main.main()
    options = {**serve.call_args.kwargs, "host": "127.0.0.1", "port": 0}
    server = create_server(local_db_app, **options)

    def run() -> None:
        with suppress(OSError):  # the closed socket ends the loop
            server.run()

    Thread(target=run, daemon=True).start()
    yield server.effective_port
    server.close()


def _get(port: int, url: str, timeout: float = 3) -> tuple[int, float]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    started = time.monotonic()
    try:
        connection.request("GET", url)
        response = connection.getresponse()
        response.read()
        return response.status, time.monotonic() - started
    finally:
        connection.close()


def _open_live(port: int) -> tuple[Any, int]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    connection.request("GET", LIVE_URL)
    response = connection.getresponse()
    if response.status == 200:
        assert response.readline() == b"event: hello\n"
    return response, response.status


def test_open_pages_never_block_thumbnails(waitress_port: int, tmp_path: Path) -> None:
    _seed_photos(tmp_path / "output", 1)
    live = [_open_live(waitress_port) for _ in range(12)]
    statuses = [status for _, status in live]
    assert statuses.count(200) == 8 and statuses.count(503) == 4
    status, seconds = _get(waitress_port, THUMB_URL)
    assert status == 200 and seconds < 2

    # Closed pages give their places back without waiting for the next ping.
    for response, _ in live:
        response.close()
    deadline = time.monotonic() + 5
    status = 503
    while status != 200 and time.monotonic() < deadline:
        time.sleep(0.25)
        response, status = _open_live(waitress_port)
        response.close()
    assert status == 200


def test_stream_still_pings_and_ends_for_a_closed_client() -> None:
    bus = LiveEventBus()
    _, events = bus.subscribe()
    bus.publish({"type": "detection"})
    closed = [False]
    stream = bus.stream(events, keepalive_seconds=0.05, is_closed=lambda: closed[0])
    assert next(stream) == {"type": "detection"}
    assert next(stream) is None
    closed[0] = True
    assert list(stream) == []


def test_background_page_releases_its_live_connection(
    base_url: str, browser: Any
) -> None:
    page = browser.new_page()
    page.add_init_script("""
        window.liveSources = [];
        window.EventSource = class extends EventSource {
          constructor(url) { super(url); window.liveSources.push(this); }
        };
        window.pretendHidden = value => {
          Object.defineProperty(document, 'hidden', {value, configurable: true});
          document.dispatchEvent(new Event('visibilitychange'));
        };
    """)
    page.goto(base_url + "/species")
    open_count = "() => liveSources.filter(s => s.readyState !== 2).length"
    assert page.evaluate(open_count) == 1
    page.evaluate("pretendHidden(true)")
    assert page.evaluate(open_count) == 0
    page.evaluate("pretendHidden(false)")
    page.evaluate("pretendHidden(false)")
    assert page.evaluate(open_count) == 1


def _failing_page(
    browser: Any, path: str, failures: int, viewport: str = "desktop"
) -> tuple[Any, list[str]]:
    """A page with a fake clock whose first ``failures`` requests to path fail."""
    page = browser.new_page(viewport=VIEWPORTS[viewport])
    page.set_default_timeout(8000)
    page.clock.install()
    page.add_init_script(f"""
        window.settledPhotos = 0;
        for (const type of ['load', 'error']) document.addEventListener(type, event => {{
          if (String(event.target.src || '').includes('{path}')) settledPhotos += 1;
        }}, true);
    """)
    requests: list[str] = []

    def handle(route: Any) -> None:
        requests.append(route.request.url)
        if len(requests) <= failures:
            route.abort()
        else:
            route.continue_()

    page.route(f"**{path}**", handle)
    return page, requests


def _wait_for_answers(page: Any, requests: list[str], count: int) -> None:
    deadline = time.monotonic() + 8
    while len(requests) < count or page.evaluate("settledPhotos") < count:
        assert time.monotonic() < deadline, f"{len(requests)} of {count} requests"
        page.wait_for_timeout(20)


def _run_retries(page: Any, requests: list[str], first: int, total: int) -> None:
    """Skip the retry delays; exactly ``total`` requests must go out.

    The next delay starts only once the page has seen the last answer. Moving
    the clock earlier would skip nothing and silently lose a retry.
    """
    _wait_for_answers(page, requests, first)
    for count in range(first + 1, total + 1):
        page.clock.fast_forward(17000)
        _wait_for_answers(page, requests, count)
    for _ in range(2):
        page.clock.fast_forward(17000)
        page.wait_for_timeout(200)
    assert len(requests) == total


@pytest.mark.parametrize("viewport", ["desktop", "phone"])
def test_failed_thumbnail_is_retried(
    base_url: str, browser: Any, tmp_path: Path, viewport: str
) -> None:
    _seed_photos(tmp_path / "output", 1)
    page, requests = _failing_page(browser, THUMBS, 2, viewport)
    page.goto(base_url + SPECIES_URL)
    _run_retries(page, requests, first=1, total=3)
    image = page.locator(".wm-tile__image")
    assert image.evaluate("i => i.naturalWidth") == 512
    assert "/thumbs/" in image.get_attribute("src")
    assert len(requests) == 3


def test_thumbnail_shows_placeholder_after_limited_retries(
    base_url: str, browser: Any, tmp_path: Path
) -> None:
    _seed_photos(tmp_path / "output", 1)
    page, requests = _failing_page(browser, THUMBS, 1000)
    page.goto(base_url + SPECIES_URL)
    _run_retries(page, requests, first=1, total=4)
    image = page.locator(".wm-tile__image")
    assert len(requests) == 4
    assert image.get_attribute("src").startswith("data:image/svg+xml")
    assert image.evaluate("i => i.complete && i.naturalWidth > 0")


def test_failed_large_photo_says_so_and_reopening_tries_again(
    base_url: str, browser: Any, tmp_path: Path
) -> None:
    _seed_photos(tmp_path / "output", 1)
    page, requests = _failing_page(browser, OPTIMIZED, 4)
    page.goto(base_url + SPECIES_URL)
    _open_first_photo(page)
    _run_retries(page, requests, first=1, total=4)
    viewer = page.locator(".gallery-modal.show .wm-image-viewer")
    message = "v => getComputedStyle(v, '::after').content"
    assert len(requests) == 4
    assert viewer.evaluate(message) == '"Photo could not be loaded"'

    page.locator('.gallery-modal.show button[aria-label="Close"]').click()
    page.clock.fast_forward(1000)
    page.locator(".gallery-modal.show").wait_for(state="detached")
    _open_first_photo(page)
    page.wait_for_function(
        "() => document.querySelector('.gallery-modal.show .wm-image-viewer__img')"
        ".clientWidth > 1000"
    )
    assert len(requests) == 5


def test_large_photo_is_shown_when_a_retry_succeeds(
    base_url: str, browser: Any, tmp_path: Path
) -> None:
    _seed_photos(tmp_path / "output", 1)
    page, requests = _failing_page(browser, OPTIMIZED, 2)
    page.goto(base_url + SPECIES_URL)
    _open_first_photo(page)
    _run_retries(page, requests, first=1, total=3)
    viewer = page.locator(".gallery-modal.show .wm-image-viewer")
    image = viewer.locator(".wm-image-viewer__img")
    assert len(requests) == 3
    assert "wm-image-viewer--loading" not in viewer.get_attribute("class")
    assert image.evaluate("i => getComputedStyle(i).opacity") == "1"
    assert image.evaluate("i => i.clientWidth") > 1000


def test_retry_covers_originals_and_respects_own_fallbacks(
    base_url: str, browser: Any
) -> None:
    page, requests = _failing_page(browser, "/uploads/", 1000)
    page.goto(base_url + "/species")
    page.evaluate("""() => document.body.insertAdjacentHTML('afterbegin', `
      <div class="wm-image-viewer" id="viewer">
        <img class="wm-image-viewer__img" src="/uploads/originals/a.jpg"></div>
      <img id="own" data-no-retry src="/uploads/derivatives/thumbs/b.webp">`)""")
    _run_retries(page, requests, first=2, total=5)
    assert sum("a.jpg" in url for url in requests) == 4
    assert sum("b.webp" in url for url in requests) == 1
    assert page.locator("#own").get_attribute("src").endswith("b.webp")
    # A viewer that never had the loading state still says what happened.
    message = page.locator("#viewer").evaluate(
        "v => [getComputedStyle(v, '::after').content, v.clientHeight]"
    )
    assert message[0] == '"Photo could not be loaded"' and message[1] >= 180


def test_visitor_answer_photos_keep_their_own_error_handling() -> None:
    root = Path(__file__).resolve().parents[1]
    template = (root / "templates/review_visitor_answers.html").read_text()
    assert template.count("data-visitor-photo") == 2
    assert template.count("data-visitor-photo data-no-retry") == 2


def test_unchanged_crop_view_does_not_request_a_failed_photo(
    base_url: str, browser: Any, tmp_path: Path
) -> None:
    _seed_photos(tmp_path / "output", 1)
    page, requests = _failing_page(browser, THUMBS, 1000)
    page.goto(base_url + SPECIES_URL)
    _wait_for_answers(page, requests, 1)
    page.evaluate("setThumbView('crop')")
    page.wait_for_timeout(300)
    assert len(requests) == 1


def test_pending_retry_does_not_restart_a_reopened_photo(
    base_url: str, browser: Any, tmp_path: Path
) -> None:
    _seed_photos(tmp_path / "output", 1)
    page, requests = _failing_page(browser, OPTIMIZED, 1)
    page.goto(base_url + SPECIES_URL)
    _open_first_photo(page)
    _wait_for_answers(page, requests, 1)
    held: list[Any] = []

    def hold(route: Any) -> None:
        requests.append(route.request.url)
        held.append(route)

    page.route(f"**{OPTIMIZED}**", hold)
    page.locator('.gallery-modal.show button[aria-label="Close"]').click()
    page.locator(".gallery-modal.show").wait_for(state="detached")
    _open_first_photo(page)
    page.clock.fast_forward(4000)
    page.wait_for_timeout(300)
    assert len(requests) == 2
    for route in held:
        route.continue_()
    page.wait_for_function(
        "() => document.querySelector('.gallery-modal.show .wm-image-viewer__img')"
        ".clientWidth > 1000"
    )
