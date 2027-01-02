"""A lost Stop is repeated until the camera confirms one, and then never again."""

from __future__ import annotations

import time

import pytest

from camera.ptz_client import camera_refused
from core import ptz_core, ptz_owner, ptz_stop_keeper

CAMERA = 0


class FlakyClient:
    """``fail`` holds the calls that do not get through."""

    def __init__(self) -> None:
        self.log: list[str] = []
        self.fail: set[str] = set()
        self.tries = 0
        self.error: Exception = ConnectionError("gone")

    def _call(self, name: str) -> None:
        if name in self.fail:
            self.tries += 1
            raise self.error
        self.log.append(name)

    def continuous_move(self, **_kwargs) -> None:
        self._call("move")

    def goto_preset(self, **_kwargs) -> None:
        self._call("preset")

    def stop(self, **_kwargs) -> None:
        self._call("stop")


def wait_until(condition, seconds: float = 3.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.005)
    return False


@pytest.fixture
def client(monkeypatch):
    ptz_owner.reset_for_tests()
    ptz_stop_keeper.reset_for_tests()
    monkeypatch.setattr(ptz_stop_keeper, "RETRY_SEC", 0.01)
    client = FlakyClient()
    monkeypatch.setattr(ptz_core, "_get_cached_client", lambda _camera_id: client)
    yield client
    ptz_stop_keeper.reset_for_tests()
    ptz_owner.reset_for_tests()


def lose_a_stop(client: FlakyClient) -> None:
    client.fail = {"move", "stop"}
    with pytest.raises(ConnectionError):
        ptz_core.continuous_move(CAMERA, pan=1.0, duration_ms=50)
    assert wait_until(lambda: client.tries >= 4)
    assert ptz_stop_keeper.lost(CAMERA)


def test_repeats_until_confirmed_and_then_keeps_quiet(client):
    lose_a_stop(client)
    client.fail = set()
    assert wait_until(lambda: not ptz_stop_keeper.lost(CAMERA))
    time.sleep(0.05)
    assert client.log == ["stop"]


def test_a_stop_button_that_did_not_get_through_is_repeated(client):
    client.fail = {"stop"}
    with pytest.raises(ConnectionError):
        ptz_core.stop(CAMERA)
    client.fail = set()
    assert wait_until(lambda: client.log == ["stop"])


def test_the_next_move_ends_the_repetition(client, monkeypatch):
    client.fail = {"move"}
    monkeypatch.setattr(ptz_stop_keeper, "_run", lambda *_args: None)
    with pytest.raises(ConnectionError):
        ptz_core.continuous_move(CAMERA, pan=1.0, duration_ms=50)
    client.fail = set()
    ptz_core.continuous_move(CAMERA, pan=1.0, duration_ms=50)
    assert not ptz_stop_keeper.lost(CAMERA)
    assert client.log == ["move"], "a move brings its own Stop"


def test_a_preset_waits_for_the_stop_of_the_old_move(client, monkeypatch):
    monkeypatch.setattr(ptz_stop_keeper, "_run", lambda *_args: None)
    client.fail = {"move"}
    with pytest.raises(ConnectionError):
        ptz_core.continuous_move(CAMERA, pan=1.0, duration_ms=50)
    client.fail = set()
    ptz_core.goto_preset(CAMERA, "1")
    ptz_core.goto_preset(CAMERA, "2")
    assert client.log == ["stop", "preset", "preset"]
    assert not ptz_stop_keeper.lost(CAMERA)


def test_a_camera_that_refuses_is_asked_slowly(client):
    client.error = RuntimeError("not authorized")
    asked: list[float] = []

    def send() -> None:
        asked.append(time.monotonic())
        raise client.error

    ptz_stop_keeper.keep_stopping(CAMERA, send, refused=lambda _exc: True)
    time.sleep(0.1)
    assert len(asked) == 1


def test_a_removed_camera_ends_the_repetition(client, monkeypatch):
    lose_a_stop(client)

    def gone(_camera_id):
        raise ptz_core.CameraNotFound("removed")

    monkeypatch.setattr(ptz_core, "_get_cached_client", gone)
    assert wait_until(lambda: not ptz_stop_keeper.lost(CAMERA))


def test_only_an_answer_counts_as_a_refusal():
    from onvif.exceptions import ONVIFError
    from zeep.exceptions import Fault

    def wrapped(error: Exception) -> Exception:
        try:
            try:
                raise error
            except Exception as err:
                raise ONVIFError(err)  # noqa: B904 - as the library does it
        except ONVIFError as err:
            return err

    assert camera_refused(wrapped(Fault("NotAuthorized")))
    assert not camera_refused(wrapped(ConnectionError("unreachable")))
