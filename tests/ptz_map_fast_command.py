"""The setup command with a faster clock, for a simulated camera that is as fast.

python -m tests.ptz_map_fast_command 8 setup --data-dir ...

With the exact pictures of ``image_guided_ptz.testing`` the command has to know the
simulated garden: ``PTZ_MAP_TEST_GARDEN`` holds what differs from the usual one.
"""

from __future__ import annotations

import json
import os
import sys
import time

from core.ptz_map_build_child import main


def hurry(speed: float) -> None:
    import cv2

    cv2.setNumThreads(1)  # tests share the computer with others
    from image_guided_ptz.clock import RealClock

    RealClock.now = lambda _self: time.monotonic() * speed
    RealClock.sleep = lambda _self, seconds: time.sleep(max(0.0, seconds) / speed)


def know_the_garden(settings: str) -> None:
    from image_guided_ptz.drivers.simulated import SimWorld

    from tests.ptz_onvif_camera import garden_params

    SimWorld(garden_params(**json.loads(settings))).render(0.0, -8.0, 1.0)


if __name__ == "__main__":
    if garden := os.environ.get("PTZ_MAP_TEST_GARDEN"):
        know_the_garden(garden)
    hurry(float(sys.argv[1]))
    raise SystemExit(main(sys.argv[2:]))
