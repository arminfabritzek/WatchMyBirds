"""Nightly adapter for the choice of visit clips (``core.visit_clips``)."""

from __future__ import annotations

import threading
from dataclasses import asdict

from config import get_config
from core import visit_clips
from web.services.nightly_job_hub import (
    JobBase,
    finished_for_tonight,
    update_progress,
)

# Clips are ranked by their photos, so scoring and thinning come first.
_PHOTO_JOBS = ("sharpness", "aesthetic_tagger", "photo_thinning")


class ClipsJob(JobBase):
    @property
    def name(self) -> str:
        return "visit_clips"

    @property
    def display_name(self) -> str:
        return "Visit Clips"

    @property
    def requires_night_pause(self) -> bool:
        # Stations that capture around the clock need their limits as well.
        return False

    def should_run_in_daily_loop(self) -> bool:
        night = not bool(get_config().get("DAY_AND_NIGHT_CAPTURE", True))
        return (
            all(
                finished_for_tonight(name, night_pause_possible=night)
                for name in _PHOTO_JOBS
            )
            and visit_clips.nightly_work_exists()
        )

    def run(self, stop_event: threading.Event, reason: str) -> int:
        result = visit_clips.run_nightly(stop_requested=stop_event.is_set)
        update_progress(self.name, asdict(result))
        return 1 if result.errors else 0
