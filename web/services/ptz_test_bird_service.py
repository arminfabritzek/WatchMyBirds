"""The simulated bird for tests of a real camera; off on every normal station."""

from __future__ import annotations

from typing import Any

from config import get_config
from core.ptz_test_bird import MAX_SECONDS, SimulatedBird, parse_tracks


def allowed(bird: Any) -> SimulatedBird | None:
    if not get_config().get("PTZ_TEST_BIRD_ENABLED"):
        return None
    return bird if isinstance(bird, SimulatedBird) else None


def start(bird: SimulatedBird, data: Any) -> str | None:
    """Begin a test; the reason if that is not possible."""
    data = data if isinstance(data, dict) else {}
    tracks, seconds = parse_tracks(data.get("tracks")), data.get("seconds")
    if tracks is None:
        return "Check the tracks"
    if isinstance(seconds, bool) or not isinstance(seconds, int | float):
        return "Check the seconds"
    if not 0 < seconds <= MAX_SECONDS:
        return "Check the seconds"
    bird.start(tracks, float(seconds), gives_way=data.get("gives_way") is not False)
    return None
