"""Nightly Best of Species snapshot, so page loads never rank the archive."""

from __future__ import annotations

import threading

from core import species_board_snapshot
from web.services.nightly_job_hub import JobBase, update_progress


class SpeciesBoardJob(JobBase):
    @property
    def name(self) -> str:
        return "species_board"

    @property
    def display_name(self) -> str:
        return "Best of Species"

    @property
    def requires_night_pause(self) -> bool:
        return False

    def run(self, stop_event: threading.Event, reason: str) -> int:
        update_progress(self.name, species_board_snapshot.refresh())
        return 0
