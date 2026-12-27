"""A video place comes back as soon as its page is gone, picture or not.

Regression: a place was released only when the generator ended. Without a camera
picture it never wrote, so it did not notice a closed page for 30 minutes. After
a HEAD request it never started, so the place was lost until the restart.
"""

from __future__ import annotations

import http.client
import socket
import time
from unittest.mock import MagicMock

import numpy as np
import pytest
from flask import Flask

from tests.test_live_connection_service import waitress_port as waitress_port
from tests.test_surface_routes_local_db import local_db_app as local_db_app
from web.blueprints import stream
from web.web_interface import create_web_interface

VIDEO_URL = "/video_feed"


@pytest.fixture
def camera(local_db_app: Flask, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """A camera without a picture until a test gives it one."""
    manager = MagicMock()
    manager.get_display_frame.return_value = None
    monkeypatch.setattr(stream, "_detection_manager", manager)
    return manager


def _open_feed(port: int) -> socket.socket:
    client = socket.create_connection(("127.0.0.1", port), timeout=3)
    client.sendall(f"GET {VIDEO_URL} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode())
    return client


def _is_refused(port: int, wait: float = 0.5) -> bool:
    """A refusal comes at once; an accepted feed without a picture stays silent."""
    with _open_feed(port) as client:
        client.settimeout(wait)
        try:
            return client.recv(64).startswith(b"HTTP/1.1 503")
        except TimeoutError:
            return False


def _seconds_until_free(port: int, limit: float = 5) -> float:
    started = time.monotonic()
    while _is_refused(port):
        assert time.monotonic() - started < limit, "the places never came back"
        time.sleep(0.05)
    return time.monotonic() - started


@pytest.mark.parametrize("picture", [False, True])
def test_closed_page_returns_its_place(
    waitress_port: int, camera: MagicMock, picture: bool
) -> None:
    if picture:
        camera.get_display_frame.return_value = np.zeros((48, 64, 3), np.uint8)
    feeds = [_open_feed(waitress_port) for _ in range(2)]
    if picture:
        assert all(feed.recv(12) == b"HTTP/1.1 200" for feed in feeds)
    time.sleep(0.3)
    assert _is_refused(waitress_port, wait=3)
    for feed in feeds:
        feed.close()
    if picture:
        # Any answer but 503 is a running feed.
        time.sleep(1.5)
        assert not _is_refused(waitress_port)
    else:
        # The accepted probe itself waits 0.5 seconds for a picture.
        assert _seconds_until_free(waitress_port) < 2


def test_head_requests_take_no_place(waitress_port: int, camera: MagicMock) -> None:
    for _ in range(3):
        connection = http.client.HTTPConnection("127.0.0.1", waitress_port, timeout=3)
        connection.request("HEAD", VIDEO_URL)
        assert connection.getresponse().status == 200
        connection.close()
    assert not _is_refused(waitress_port)


def test_each_app_has_its_own_video_places(
    local_db_app: Flask, camera: MagicMock
) -> None:
    camera.get_display_frame.return_value = np.zeros((48, 64, 3), np.uint8)
    client = local_db_app.test_client()
    feeds = [client.get(VIDEO_URL) for _ in range(2)]
    refused = client.get(VIDEO_URL)
    assert [feed.status_code for feed in feeds] == [200, 200]
    assert refused.status_code == 503 and refused.headers["Retry-After"] == "5"
    other = create_web_interface(camera).test_client().get(VIDEO_URL)
    assert other.status_code == 200
    for feed in (*feeds, other):
        feed.close()
