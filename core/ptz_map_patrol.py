"""When the patrol may drive. The package keeps the schedule and does the visits.

A patrol is the weakest user of the camera. It starts a round only when a place
is due and nobody else needs the camera, and holds the camera only for that
round; a place whose visit was interrupted stays due.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from core import ptz_owner
from core.ptz_map_drive import DriveRefused, MapDriver
from core.ptz_map_places import due_at

logger = logging.getLogger(__name__)

# Whoever moved the camera by hand is probably still watching; a few minutes are
# enough to look around, and a short interval still gets its next round.
AFTER_USER_SEC = 300.0
# Following drops back to its overview between two sightings of the same bird.
AFTER_FOLLOW_SEC = 20.0
# Dark, windy or unreachable: nothing changes within seconds.
RETRY_SEC = 600.0
# The same count the package uses to give up; then something is wrong with the
# view (fog, snow, a moved camera) that more driving does not solve.
MAX_FAILED_VISITS = 3
FAILED_PAUSE_SEC = 3600.0
# The package's own minimum for a patrol, a little above "cannot be matched".
MIN_BRIGHTNESS = 45.0


class Patroller:
    def __init__(
        self,
        *,
        camera_id: int,
        driver: MapDriver,
        places: Callable[[], list[dict[str, Any]]],
        settings_file: Path,
        follower: Callable[[], Any | None],
        brightness: Callable[[], float | None],
        clock: Callable[[], float],
        wall: Callable[[], float],
        setup_needs_view: Callable[[], bool] = lambda: False,
    ) -> None:
        self._camera_id = camera_id
        self._driver = driver
        self._places = places
        self._settings_file = settings_file
        self._follower = follower
        self._brightness = brightness
        self._clock = clock
        self._wall = wall
        self._setup_needs_view = setup_needs_view
        self._enabled = self._load()
        self._not_before = -math.inf
        self._waiting_for = "due"
        self._failed_in_a_row = 0

    # ------------------------------------------------------------ settings
    def _load(self) -> bool:
        try:
            return bool(json.loads(self._settings_file.read_text("utf-8"))["enabled"])
        except (OSError, ValueError, KeyError, TypeError):
            return False

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        self._settings_file.parent.mkdir(parents=True, exist_ok=True)
        draft = self._settings_file.with_suffix(".new")
        draft.write_text(json.dumps({"enabled": enabled}), "utf-8")
        os.replace(draft, self._settings_file)
        self._enabled = enabled
        # Switching it on is also the way to try again after a pause.
        self._not_before = -math.inf
        self._failed_in_a_row = 0
        self._waiting_for = "due"
        if not enabled:
            self._driver.stop_patrol()

    # --------------------------------------------------------------- rounds
    def tick(self) -> None:
        """Called about once per second by the watcher."""
        if self._driver.following_bird:
            self._waiting_for = "following"
        if not self._enabled or self._driver.active:
            return
        now = self._wall()
        times = [t for p in self._places() if (t := due_at(p, now)) is not None]
        if not times or min(times) > now:
            self._waiting_for = "due"
            return
        if self._clock() < self._not_before:
            return
        reason = self._why_not_now()
        if reason is not None:
            self._waiting_for = reason
            return
        usable = [p["id"] for p in self._places() if not p["blocked"]]
        try:
            self._driver.patrol(
                usable, on_visit=self._note_visit, on_end=self._note_end
            )
        except DriveRefused:
            self._waiting_for = "busy"

    def _why_not_now(self) -> str | None:
        if self._setup_needs_view():
            return "setup"
        if ptz_owner.idle_seconds(self._camera_id, ptz_owner.Owner.USER) < (
            AFTER_USER_SEC
        ):
            return "user"
        if ptz_owner.holder(self._camera_id) is not None:
            return "busy"
        follower = self._follower()
        if follower is not None:
            status = follower.status()
            if status.get("external_pause_reason"):
                return "busy"
            # "returning" lasts until the next bird; AFTER_FOLLOW_SEC covers the way.
            if status.get("state") not in ("idle", "overview", "returning") or (
                ptz_owner.idle_seconds(self._camera_id, ptz_owner.Owner.FOLLOW)
                < AFTER_FOLLOW_SEC
            ):
                return "following"
        light = self._brightness()
        if light is None:
            return "no_picture"
        return "dark" if light < MIN_BRIGHTNESS else None

    def _note_visit(self, reached: bool) -> None:
        self._failed_in_a_row = 0 if reached else self._failed_in_a_row + 1

    def _note_end(self, outcome: str) -> None:
        self._waiting_for = "due"  # what held the round back before is over
        if self._failed_in_a_row >= MAX_FAILED_VISITS:
            logger.warning("Patrol pauses: %s visits failed", self._failed_in_a_row)
            self._failed_in_a_row = 0
            self._pause("failed", FAILED_PAUSE_SEC)
        elif outcome not in ("patrol_done", "stopped"):
            self._pause(outcome, RETRY_SEC)

    def _pause(self, reason: str, seconds: float) -> None:
        self._waiting_for = reason
        self._not_before = self._clock() + seconds

    # --------------------------------------------------------------- status
    def status(self, places: list[dict[str, Any]]) -> dict[str, Any]:
        """``state``: off, running, waiting (``reason`` says for what)."""
        if not self._enabled:
            return {"enabled": False, "state": "off", "reason": None, "next_at": None}
        if self._driver.patrolling:
            return {
                "enabled": True,
                "state": "running",
                "reason": None,
                "next_at": None,
            }
        now = self._wall()
        times = [t for p in places if (t := due_at(p, now)) is not None]
        next_at = max(now, min(times)) if times else None
        reason = self._waiting_for
        if not any(p["interval_min"] and not p["blocked"] for p in places):
            reason = "no_places"
        elif next_at is None:
            reason = "outside_hours"
        elif reason == "user":
            idle = ptz_owner.idle_seconds(self._camera_id, ptz_owner.Owner.USER)
            next_at = max(next_at, now + max(0.0, AFTER_USER_SEC - idle))
        elif self._clock() < self._not_before:
            next_at = max(next_at, now + self._not_before - self._clock())
        return {
            "enabled": True,
            "state": "waiting",
            "reason": reason,
            "next_at": next_at,
        }
