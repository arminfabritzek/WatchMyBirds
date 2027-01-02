"""The setup command of ``image-guided-ptz`` as a child process of WatchMyBirds.

    python -m core.ptz_map_build_child setup --data-dir ... --max-seconds ...

Adds two things to the package's own command line, both for the case that the app
dies while the camera turns: the child ends when its parent is gone, and two of
them never drive one camera. The login comes in the environment, never as an
argument, because arguments are visible to every user of the computer.
"""

from __future__ import annotations

import fcntl
import os
import signal
import sys
import threading
import time

EXIT_NO_PACKAGE = 70
WAIT_FOR_OTHER_SEC = 60


def _end_with_parent() -> None:
    """The parent holds the other end of stdin; it closes when the parent dies."""

    def watch() -> None:
        while True:
            try:
                if not os.read(0, 1024):
                    break
            except OSError:
                break
        # The first signal stops the camera and starts the way back to the start
        # view, the next one stops that too: nobody watches over it any more.
        for _ in range(20):
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(1.0)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def _wait_for_other(home: str) -> object:
    """Until a child of an app that has just died is gone, too."""
    lock = open(os.path.join(home, "lock"), "w")  # noqa: SIM115 - held until exit
    for _ in range(WAIT_FOR_OTHER_SEC * 2):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return lock
        except BlockingIOError:
            time.sleep(0.5)
        except OSError:
            return lock  # a file system without locks
    raise SystemExit("another setup still uses the camera")


def main(argv: list[str]) -> int:
    _end_with_parent()
    lock = _wait_for_other(os.environ["IMAGE_GUIDED_PTZ_HOME"])
    try:
        from image_guided_ptz.cli import main as command
    except ImportError as exc:
        print(f"image-guided-ptz cannot be loaded: {exc}", file=sys.stderr)
        return EXIT_NO_PACKAGE
    try:
        return command(argv)
    finally:
        del lock


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
