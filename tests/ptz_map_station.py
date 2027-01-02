"""WatchMyBirds with a simulated PTZ camera, in real time, to try the map by hand.

    OUTPUT_DIR=/tmp/map-station python -m tests.ptz_map_station --port 8060

Everything is the real app except the camera: the live picture, the arrows and
the map drive a simulated one. No detector runs. Log in with ``map-test``.

With ``--new-map`` there is no finished map. The camera then answers ONVIF on a
local port, and the map is made on the page "Camera map setup", as at home. That
takes about an hour, or a part of it with ``--speed`` (the drives on Live need 1).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

PASSWORD = "map-test"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8060)
    # A container needs 0.0.0.0; elsewhere the known password stays local.
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--new-map", action="store_true")
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()
    os.environ["EDIT_PASSWORD"] = PASSWORD
    output = Path(os.environ["OUTPUT_DIR"])
    os.environ["IMAGE_GUIDED_PTZ_HOME"] = str(output / "ptz_map" / "work")

    import time

    from image_guided_ptz.clock import RealClock
    from image_guided_ptz.drivers.simulated import SimCamera, SimulatedFrameSource

    from config import ensure_app_directories, get_config
    from core import ptz_core
    from core.ptz_map_position import FrameSample
    from core.ptz_map_rig import CameraLink
    from detectors.detection_manager import DetectionManager
    from tests.ptz_map_sim import SimLink, SimPresets, build_setup, sim_params
    from utils.camera_storage import get_camera_storage
    from utils.path_manager import get_path_manager
    from web.web_interface import create_web_interface

    ensure_app_directories(get_config())
    if args.new_map:
        _serve_with_network_camera(args)
        return
    inbox = get_path_manager(str(output)).get_ptz_map_inbox_dir()
    if not (inbox / "simulated garden").exists():
        inbox.mkdir(parents=True, exist_ok=True)
        built = build_setup(output / "simulated" / "setup", args.seed)
        built.rename(inbox / "simulated garden")
    storage = get_camera_storage()
    if storage.get_camera(0) is None:
        storage.add_camera(ip="192.0.2.10", name="Simulated camera")
        storage.update_ptz_config(0, ptz_core.normalize_ptz_config({"enabled": True}))

    camera = SimCamera(sim_params(args.seed), RealClock())
    link = SimLink(camera)
    link.presets = SimPresets(link)
    ptz_core._get_cached_client = lambda _camera_id: link  # type: ignore[assignment]
    manager = DetectionManager()
    frames = 0

    def picture():
        return camera.world.render(*camera.true_pose())

    def sample() -> FrameSample:
        nonlocal frames
        frames += 1
        return FrameSample(picture(), frames, time.time(), time.monotonic())

    manager.get_display_frame = picture  # type: ignore[method-assign]
    manager.ptz_map._frame_provider = sample
    manager.ptz_map._camera_link = lambda _camera_id, _width: CameraLink(
        link, SimulatedFrameSource(camera), presets=link.presets
    )
    manager.ptz_map.start()
    app = create_web_interface(manager)
    print(f"ready on port {args.port}", flush=True)
    app.run(host=args.host, port=args.port, threaded=True)


def _serve_with_network_camera(args: argparse.Namespace) -> None:
    import sys
    import time

    from core import ptz_core
    from core.ptz_map_position import FrameSample
    from detectors.detection_manager import DetectionManager
    from tests import ptz_onvif_camera as network
    from utils.camera_storage import get_camera_storage
    from web.web_interface import create_web_interface

    camera = network.OnvifCamera(
        network.garden_params(args.seed), speed=args.speed
    ).start()
    storage = get_camera_storage()
    login = {"username": network.USER, "password": network.PASSWORD}
    if storage.get_camera(0) is None:
        storage.add_camera(
            ip="127.0.0.1", port=camera.port, name="Garden camera", **login
        )
        storage.update_ptz_config(0, ptz_core.normalize_ptz_config({"enabled": True}))
    else:
        storage.update_camera(0, port=camera.port)
    manager = DetectionManager()
    frames = 0

    def sample() -> FrameSample:
        nonlocal frames
        frames += 1
        return FrameSample(camera.picture(), frames, time.time(), time.monotonic())

    manager.get_display_frame = camera.picture  # type: ignore[method-assign]
    manager.ptz_map._frame_provider = sample
    builder = manager.ptz_map.builder
    builder._frame_provider = sample
    if args.speed != 1.0:
        builder._command = lambda arguments: [
            sys.executable,
            "-m",
            "tests.ptz_map_fast_command",
            str(args.speed),
            *arguments,
        ]
    manager.ptz_map.start()
    builder.resume_after_restart()
    app = create_web_interface(manager)
    print(f"ready on port {args.port}", flush=True)
    try:
        app.run(host=args.host, port=args.port, threaded=True)
    finally:
        manager.ptz_map.stop()


if __name__ == "__main__":
    main()
