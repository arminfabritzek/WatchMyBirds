"""Night continuation of the personal scorer: CLIP features for older photos.

The regular tagger run embeds a bounded slice of older photos, because photo
thinning waits for it. This job embeds the rest while the camera sleeps: it
starts once the tagger and thinning are done for the night, gives way at once
when a tagger run starts and continues afterwards, and stops when the night
pause ends. So each station uses its own night, however long it is and however
fast the station computes. Stations that capture day and night have no night
pause; they keep the regular run's slice.
"""

from __future__ import annotations

import logging
import threading

from config import get_config
from web.services.nightly_job_hub import (
    JobBase,
    finished_for_tonight,
    night_now,
    night_serial,
    update_progress,
)

logger = logging.getLogger(__name__)

# Jobs that get the night first. Thinning waits for the other two, so it may
# report done before it ran; the loop fires it before this job, though.
_FIRST_JOBS = ("aesthetic_tagger", "sharpness", "photo_thinning")


class PhotoFeaturesJob(JobBase):
    def __init__(self) -> None:
        # The night (``night_serial``) on which the backlog ran empty or the
        # owner pressed Stop: no further start until the next night.
        self._done_night: int | None = None

    @property
    def name(self) -> str:
        return "photo_features"

    @property
    def display_name(self) -> str:
        return "Personal scorer features (CLIP)"

    @property
    def repeats_within_night(self) -> bool:
        return True

    def should_run_in_daily_loop(self) -> bool:
        if not bool(get_config().get("AESTHETIC_TAG_ENABLED", True)):
            return False
        if self._done_night == night_serial():
            return False
        if not all(finished_for_tonight(name) for name in _FIRST_JOBS):
            return False
        from web.services.aesthetic_tag_scheduler import (
            _check_dependencies_available,
            is_running,
        )

        return not is_running() and _check_dependencies_available()

    def run(self, stop_event: threading.Event, reason: str) -> int:
        from web.services.aesthetic_tag_scheduler import (
            is_running,
            run_feature_continuation,
        )

        # A manual start runs until Stop or the end of the backlog.
        nightly = reason == "nightly auto"
        night = night_serial()

        def keep_going() -> bool:
            if stop_event.is_set() or is_running():
                return False
            return night_now() or not nightly

        result = run_feature_continuation(
            keep_going,
            progress=lambda progress: update_progress(self.name, progress),
        )
        if result["exhausted"] or stop_event.is_set():
            self._done_night = night
        update_progress(self.name, result)
        logger.info(
            "PhotoFeaturesJob: embedded %d, %d left (reason=%s)",
            result["embedded"],
            result["left"],
            reason,
        )
        return 0
