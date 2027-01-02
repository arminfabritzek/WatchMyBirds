"""Repeats a Stop that got lost until the camera confirms one.

Some cameras keep turning when the connection breaks and ignore the time limit
of a move. So a move whose Stop was not confirmed is not over: this keeps
sending Stop, for as long as the camera is away, and ends with the first Stop
anybody gets through.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

logger = logging.getLogger(__name__)

# An absent camera costs one attempt its own timeout (8 s); this is the pause after.
RETRY_SEC = 1.0
# A camera that answers "no" (a changed password, for example) is there but does
# not listen; asking quickly could make it lock the account.
REFUSED_RETRY_SEC = 30.0
REFUSED_RETRY_MAX_SEC = 600.0

_lost: dict[int, threading.Event] = {}  # set once a Stop was confirmed
_lock = threading.Lock()


def keep_stopping(
    camera_id: int,
    send: Callable[[], None],
    refused: Callable[[BaseException], bool] = lambda _exc: False,
) -> threading.Event:
    """Start repeating Stop, or join the repetition that already runs.

    ``send`` sends one Stop unless ``lost(camera_id)`` is over by then, and calls
    ``confirmed``. The returned event is set once the camera stands.
    """
    camera_id = int(camera_id)
    with _lock:
        stopped = _lost.get(camera_id)
        if stopped is None:
            stopped = _lost[camera_id] = threading.Event()
            threading.Thread(
                target=_run,
                args=(camera_id, stopped, send, refused),
                name="ptz-stop-keeper",
                daemon=True,
            ).start()
        return stopped


def lost(camera_id: int) -> bool:
    """The camera may still be moving because a Stop was not confirmed."""
    with _lock:
        return int(camera_id) in _lost


def confirmed(camera_id: int) -> None:
    """The camera accepted a Stop, no matter whose."""
    with _lock:
        stopped = _lost.pop(int(camera_id), None)
    if stopped is not None:
        stopped.set()


def _run(
    camera_id: int,
    stopped: threading.Event,
    send: Callable[[], None],
    refused: Callable[[BaseException], bool],
) -> None:
    attempts, refusals = 0, 0
    while not stopped.is_set():
        attempts += 1
        try:
            send()
        except Exception as exc:  # noqa: BLE001 - an absent camera is the reason to go on
            if attempts == 1:
                logger.warning(
                    "PTZ stop not confirmed, repeating it until it is (%s)",
                    type(exc).__name__,
                )
            pause = RETRY_SEC
            if refused(exc):
                pause = min(REFUSED_RETRY_SEC * 2**refusals, REFUSED_RETRY_MAX_SEC)
                refusals = min(refusals + 1, 10)
            stopped.wait(pause)
        else:
            # Normally set by now; if not, somebody else's Stop came first.
            stopped.wait(RETRY_SEC)
    if attempts > 1:
        logger.warning("PTZ stop confirmed after %s attempts", attempts)


def reset_for_tests() -> None:
    with _lock:
        waiting = list(_lost.values())
        _lost.clear()
    for stopped in waiting:
        stopped.set()
