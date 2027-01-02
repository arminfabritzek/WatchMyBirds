"""Both ways of following a bird, side by side on the simulated camera.

    PYTHONPATH=<package>/src:. python -m tests.ptz_follow_compare --out compare.json

Prints one table per camera and detector speed. A simulated bird does not react to
the camera, is never hidden and always looks the same to the detector; wind, light
and other birds are missing too. Computing takes no time here: finding the position
in a picture takes a small computer seconds, and only the way with the map needs it.
The table compares the steering, nothing else.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

CENTRED = 0.20  # offset from the centre, share of the picture: "roughly in the middle"
WARM_UP = 15.0

WAYS: dict[str, dict[str, Any]] = {
    "usual": {"with_map": False},
    "usual, rates set": {"with_map": False, "config": "matched"},
    "camera map": {"with_map": True},
}


def cameras() -> dict[str, dict[str, Any]]:
    from image_guided_ptz.drivers.simulated import SV3C_ZOOM_SPEED

    return {
        "even": {},
        # Turns six times slower when zoomed in, with a jump per command, as
        # measured on a real one.
        "slow when zoomed": {
            **SV3C_ZOOM_SPEED,
            "hfov_wide_deg": 36.0,
            "pan_speed_dps": 5.8,
            "tilt_speed_dps": 5.8,
            "backlash_pan_deg": 0.4,
            "backlash_tilt_deg": 0.8,
            "deg_per_px": 0.04,
        },
    }


Path_ = Callable[[float], tuple[float, float] | None]


def scenes(seed: int, width_deg: float = 58.0) -> dict[str, tuple[Path_, float, float]]:
    """Where the bird is, how large it is (degrees) and how long to watch."""
    import numpy as np

    rng = np.random.default_rng(100 + seed)
    side = 1 if seed % 2 else -1
    start = (
        side * width_deg * float(rng.uniform(0.22, 0.36)),
        -8.0 - width_deg * float(rng.uniform(-0.04, 0.12)),
    )
    hops = np.cumsum(rng.normal(0, 1.6, (12, 2)) * (1.0, 0.5), axis=0)
    away = (start[0] - side * 13.0, start[1] - 2.0)

    def during(seconds: float, where: Path_) -> Path_:
        return lambda t: where(t) if 0 <= t < seconds else None

    return {
        "sits": (during(60, lambda _t: start), 1.8, 130),
        "hops": (
            during(
                60,
                lambda t: tuple(np.add(start, hops[int(t // 5)] if t >= 5 else 0)),
            ),
            1.8,
            130,
        ),
        "walks": (
            during(40, lambda t: (start[0] - side * 0.6 * t, start[1])),
            1.8,
            110,
        ),
        "flies on": (
            during(80, lambda t: start if t < 30 else away),
            1.8,
            150,
        ),
        "short visit": (during(6, lambda _t: start), 1.8, 80),
        "nothing": (during(0, lambda _t: None), 1.8, 300),
        # A branch that is taken for a bird in every picture.
        "branch": (during(1200, lambda _t: start), 1.0, 1200),
    }


def run(
    base: Path, setup: Path, camera: dict[str, Any], way: str, scene: str, seed: int,
    interval: float,
) -> dict[str, Any]:  # fmt: skip
    from core import ptz_owner
    from tests.ptz_follow_sim import Bird, Detector, FollowStation
    from tests.ptz_map_sim import sim_params

    where, radius, seconds = scenes(seed, camera.get("hfov_wide_deg", 58.0))[scene]
    options = dict(WAYS[way])
    if options.get("config") == "matched":
        params = sim_params(**camera)
        width = params.hfov_wide_deg
        height = 2 * math.degrees(
            math.atan(math.tan(math.radians(width / 2)) * params.height / params.width)
        )
        options["config"] = {
            "follow_pan_rate_per_sec": params.pan_speed_dps / width,
            "follow_tilt_rate_per_sec": params.tilt_speed_dps / height,
        }
    alarms = tuple(WARM_UP + 20.0 + 45.0 * k for k in range(6))
    detector = Detector(
        interval=interval, false_alarms=alarms if scene == "nothing" else ()
    )
    ptz_owner.reset_for_tests()
    base.mkdir(parents=True)
    station = FollowStation(base, setup, detector=detector, **options, **camera)
    import numpy as np

    station.rng = np.random.default_rng(1000 + seed)
    ptz_owner.time = SimpleNamespace(monotonic=lambda: station.now)
    station.pass_time(WARM_UP)
    began = station.now
    station.bird = Bird(lambda t: where(t - began), radius)
    station.pass_time(seconds)
    if station.driver.active:
        station.driver.wait(120)
    result = measure(station, began)
    station.map.stop()
    return result


def measure(station: Any, began: float) -> dict[str, Any]:
    looks = [look for look in station.looks if look.t >= began]
    present = [look for look in looks if look.bird]
    result: dict[str, Any] = {
        "commands": sum(c.action != "stop" for _, c in station.worker.commands)
        + station.link.log.count("start"),
        "end": station.follower.status()["state"],
    }
    home = station.worker.home
    away = [
        math.dist(look.pose[:2], home) > 2.0 or look.pose[2] > 1.1 for look in looks
    ]
    result["seconds_away"] = sum(away) * (looks[-1].t - looks[0].t) / len(looks)
    if not present:
        return result

    def share(of: list[Any], test: Callable[[Any], bool]) -> float:
        return sum(map(test, of)) / len(of)

    def centred(look: Any) -> bool:
        return look.offset is not None and max(map(abs, look.offset)) <= CENTRED

    result["in_picture"] = share(present, lambda look: look.offset is not None)
    result["centred"] = share(present, centred)
    result["right_size"] = share(
        present, lambda look: look.area is not None and 0.12 <= look.area <= 0.27
    )
    first = next((look.t for look in present if centred(look)), None)
    result["until_centred"] = None if first is None else first - present[0].t
    # How far past the centre it swings: the largest offset on the far side after
    # the bird first crossed it, with a bird that sits still.
    start = present[0].offset
    past = [0.0]
    if start is not None:
        for axis in (0, 1):
            if abs(start[axis]) < 0.04:
                continue
            sign = math.copysign(1, start[axis])
            past += [
                -sign * look.offset[axis] if look.offset is not None else 0.5
                for look in present
            ]
    result["swings_past"] = max(past)
    losses, regained, gone_since = 0, [], None
    for look in present[1:]:
        if look.offset is None and gone_since is None:
            losses, gone_since = losses + 1, look.t
        elif look.offset is not None and gone_since is not None:
            regained.append(look.t - gone_since)
            gone_since = None
    result["losses"] = losses
    result["never_regained"] = int(gone_since is not None)
    result["seconds_lost"] = max(regained, default=None)
    left = present[-1].t
    late = [look.t for look, out in zip(looks, away, strict=True) if out]
    result["home_after"] = max(0.0, max(late, default=left) - left)
    return result


COLUMNS = (
    ("until_centred", "first in the middle (s)", 1),
    ("in_picture", "in picture (%)", 100),
    ("centred", "in the middle (%)", 100),
    ("right_size", "right size (%)", 100),
    ("swings_past", "swings past centre (%)", 100),
    ("commands", "commands", 1),
    ("losses", "losses", 1),
    ("never_regained", "not found again", 1),
    ("seconds_lost", "longest loss (s)", 1),
    ("home_after", "home after (s)", 1),
    ("seconds_away", "away from home (s)", 1),
)
SUMMED = ("losses", "never_regained")


def table(runs: list[dict[str, Any]]) -> str:
    lines = [
        "| bird | way | " + " | ".join(title for _, title, _ in COLUMNS) + " |",
        "|---" * (len(COLUMNS) + 2) + "|",
    ]
    for scene in dict.fromkeys(r["scene"] for r in runs):
        for way in WAYS:
            rows = [r for r in runs if r["scene"] == scene and r["way"] == way]
            cells = []
            for key, _title, factor in COLUMNS:
                values = [r[key] for r in rows if r.get(key) is not None]
                if not values:
                    cells.append("–")
                elif key in SUMMED:
                    cells.append(f"{sum(values)}/{len(rows)}")
                else:
                    cells.append(f"{statistics.median(values) * factor:.0f}")
            lines.append(f"| {scene} | {way} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--intervals", type=float, nargs="+", default=[0.4, 1.0, 2.0])
    parser.add_argument("--camera", nargs="+", default=["even", "slow when zoomed"])
    parser.add_argument("--scenes", nargs="+", default=list(scenes(0)))
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    import cv2

    from tests.ptz_map_sim import build_setup

    cv2.setNumThreads(1)
    runs = []
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for name in args.camera:
            camera = cameras()[name]
            setup = build_setup(root / name / "setup", 5, zoom_timing=True, **camera)
            for interval in args.intervals:
                part = []
                for scene in args.scenes:
                    for way in WAYS:
                        for seed in range(
                            args.first_seed, args.first_seed + args.seeds
                        ):
                            base = root / f"run{len(runs) + len(part)}"
                            found = run(base, setup, camera, way, scene, seed, interval)
                            part.append(
                                {
                                    "camera": name,
                                    "interval": interval,
                                    "scene": scene,
                                    "way": way,
                                    "seed": seed,
                                    **found,
                                }
                            )
                runs += part
                print(f"\nCamera: {name}. A picture every {interval} s.\n")
                print(table(part), flush=True)
    if args.out:
        args.out.write_text(json.dumps(runs, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("OUTPUT_DIR", tempfile.mkdtemp())
    os.environ.setdefault("IMAGE_GUIDED_PTZ_HOME", tempfile.mkdtemp())
    main()
