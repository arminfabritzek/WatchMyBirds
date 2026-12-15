"""Nightly adapter for photo thinning (``core.photo_thinning``)."""

from __future__ import annotations

import threading

from config import get_config
from core import photo_thinning
from web.services.nightly_job_hub import (
    JobBase,
    finished_for_tonight,
    update_progress,
)

# Thinning ranks photos by crop sharpness and OpenCLIP scores, so it waits
# until tonight's scoring jobs are done or will not run.
_SCORING_JOBS = ("sharpness", "aesthetic_tagger")


def _night_pause_possible() -> bool:
    # The scoring jobs wait for detection's night pause, which never comes
    # while capture runs day and night (the default). Thinning then ranks
    # with the scores it finds.
    return not bool(get_config().get("DAY_AND_NIGHT_CAPTURE", True))


class ThinningJob(JobBase):
    @property
    def name(self) -> str:
        return "photo_thinning"

    @property
    def display_name(self) -> str:
        return "Photo Thinning"

    @property
    def requires_night_pause(self) -> bool:
        # Like retention, it must still run once a day at stations that
        # capture around the clock.
        return False

    def should_run_in_daily_loop(self) -> bool:
        # Declining here leaves the daily fire open, so the hub asks again on
        # its next check instead of skipping the night.
        if get_config().get("THINNING_ENABLED") is not True:
            return False
        night = _night_pause_possible()
        if not all(
            finished_for_tonight(name, night_pause_possible=night)
            for name in _SCORING_JOBS
        ):
            return False
        # The tagger also has its own daily run, which scores yesterday, and
        # the hub job returns at once while any run holds the lock.
        from web.services.aesthetic_tag_scheduler import (
            daily_run_pending,
            is_running,
        )

        return not (daily_run_pending() or is_running())

    def run(self, stop_event: threading.Event, reason: str) -> int:
        result = photo_thinning.run(
            stop_requested=stop_event.is_set,
            progress_callback=lambda progress: update_progress(self.name, progress),
        )
        update_progress(self.name, result)
        return 1 if result["errors"] else 0
