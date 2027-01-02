"""Places on the camera map as the page needs them, and when each is due."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from datetime import datetime
from pathlib import Path
from typing import Any

from core.ptz_map_geometry import MapView

# The package keeps every spot it drives to as a place. Clicks share this one,
# which is overwritten each time and never listed or patrolled.
CLICK_PLACE = "wmb-map-target"
NAMES_FILE = "wmb_place_names.json"
MAX_NAME_LENGTH = 60
# Where a whole setup measured the zoom. On x86_64 that was in a simulator only
# (package 0.3.0); on other machines only the widest view is used.
CLOSE_UP_MACHINES = frozenset({"arm64", "aarch64", "x86_64", "amd64"})


def close_ups_supported() -> bool:
    return platform.machine().lower() in CLOSE_UP_MACHINES


class PlaceNames:
    """Display names the package cannot use.

    It turns a name into a file name and refuses one without Latin letters, so a
    place called "巣箱" is kept there under a made-up name and shown under its own.
    """

    def __init__(self, setup_dir: Path) -> None:
        self._path = setup_dir / NAMES_FILE

    def load(self) -> dict[str, str]:
        try:
            data = json.loads(self._path.read_text("utf-8"))
        except (OSError, ValueError):
            return {}
        return {str(k): str(v) for k, v in data.items()} if type(data) is dict else {}

    @staticmethod
    def package_name(name: str) -> str:
        if name.isascii() and any(c.isalnum() for c in name):
            return name
        return f"place-{hashlib.sha256(name.encode()).hexdigest()[:10]}"

    def remember(self, name: str) -> None:
        key = self.package_name(name)
        if key != name:
            self._write({**self.load(), key: name})

    def forget(self, package_name: str) -> None:
        names = self.load()
        if names.pop(package_name, None) is not None:
            self._write(names)

    def _write(self, names: dict[str, str]) -> None:
        draft = self._path.with_suffix(".new")
        draft.write_text(json.dumps(names, ensure_ascii=False, indent=2), "utf-8")
        os.replace(draft, self._path)


def list_places(
    controller: Any, view: MapView, setup_dir: Path
) -> list[dict[str, Any]]:
    names = PlaceNames(setup_dir).load()
    found = []
    for place in controller.list_places():
        if place["slug"] == CLICK_PLACE:
            continue
        x, y = view.to_fraction(place["pan"], place["tilt"])
        interval = place["interval_s"]
        counts = place["counts"] or {}
        blocked = None
        if place["zoom_blocked"]:
            blocked = "zoom_unmeasured"
        elif place["zoomed"] and not close_ups_supported():
            blocked = "close_up_unproven"
        found.append(
            {
                "id": place["slug"],
                "name": names.get(place["name"], place["name"]),
                "x": round(x, 5),
                "y": round(y, 5),
                "zoom": round(float(place["zoom"]), 2),
                "interval_min": None if interval is None else round(interval / 60),
                "window": place["window"],
                "dwell_s": place["dwell_s"],
                "last_attempt": place["last_attempt"],
                "last_ok": place["last_ok"],
                "visits": int(counts.get("visits", 0)),
                "reached": int(counts.get("hits", 0)),
                "blocked": blocked,
            }
        )
    return found


def _minute(text: str) -> int:
    hour, minute = text.split(":")
    return int(hour) * 60 + int(minute)


def in_window(window: list[str] | None, local: datetime) -> bool:
    """Same rule as the package: local time, may run over midnight."""
    if not window:
        return True
    start, end = _minute(window[0]), _minute(window[1])
    now = local.hour * 60 + local.minute
    return start <= now < end if start <= end else now >= start or now < end


def due_at(place: dict[str, Any], now: float) -> float | None:
    """Wall-clock time of the next visit; None outside the patrol or its hours."""
    if place["blocked"] or place["interval_min"] is None:
        return None
    if not in_window(place["window"], datetime.fromtimestamp(now)):
        return None
    if place["last_attempt"] is None:
        return now
    return float(place["last_attempt"]) + place["interval_min"] * 60.0
