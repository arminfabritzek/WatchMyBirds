"""Each app limits its own live connections and gets every place back."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import suppress
from threading import Thread
from unittest.mock import MagicMock, patch

import pytest
from flask import Flask
from werkzeug.test import create_environ

import main
from tests.test_surface_routes_local_db import local_db_app as local_db_app
from web.services.live_connection_service import LiveConnections
from web.web_interface import create_web_interface

LIVE_URL = "/api/v1/stream/detections/sse"


@pytest.fixture
def waitress_port(local_db_app: Flask) -> Iterator[int]:
    """The app on Waitress with exactly the options main() passes."""
    from waitress.server import create_server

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


def test_limit_and_returned_place() -> None:
    connections = LiveConnections(limit=2)
    assert [connections.try_open() for _ in range(3)] == [True, True, False]
    connections.close()
    assert connections.try_open()
    assert not connections.try_open()


def test_client_that_leaves_before_the_first_byte_returns_its_place(
    local_db_app: Flask,
) -> None:
    connections = local_db_app.extensions["live_connections"]
    assert all(connections.try_open() for _ in range(7))
    statuses: list[str] = []
    # Called like a server does; the test client would read the first event.
    body = local_db_app.wsgi_app(
        create_environ(LIVE_URL), lambda status, *_: statuses.append(status)
    )
    refused = local_db_app.test_client().get(LIVE_URL)
    assert statuses == ["200 OK"] and refused.status_code == 503
    assert refused.headers["Retry-After"] == "60"
    body.close()
    assert connections.try_open()
    assert not connections.try_open()


def test_each_app_has_its_own_places(local_db_app: Flask) -> None:
    connections = local_db_app.extensions["live_connections"]
    while connections.try_open():
        pass
    assert local_db_app.test_client().get(LIVE_URL).status_code == 503
    other = create_web_interface(MagicMock()).test_client().get(LIVE_URL)
    assert other.status_code == 200
    other.close()
