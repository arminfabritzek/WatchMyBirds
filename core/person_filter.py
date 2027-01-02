"""How many bird frames the person filter discarded, per local day.

A frame with a person is never stored, even with a bird in it. The owner still
needs to notice when a statue, a poster or a shadow is mistaken for a person
and costs good bird photos, so the station keeps this number and nothing else:
no picture, no position, no time of day.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections import Counter
from datetime import date, timedelta

# Long enough to compare with the photos of the default retention period.
KEEP_DAYS = 90
# Limits database writes while a person stays in view.
FLUSH_INTERVAL_SECONDS = 10.0


def init_person_filter_schema(conn: sqlite3.Connection) -> None:
    """Install the daily counter table."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS person_frame_discards (
            day TEXT PRIMARY KEY,
            bird_frames INTEGER NOT NULL CHECK(bird_frames >= 0)
        );
        """
    )


class PersonDiscardCounter:
    """Counts in memory on the detection thread, writes on another one."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: Counter[str] = Counter()
        self._last_flush = float("-inf")

    def record(self, day: date) -> None:
        with self._lock:
            self._pending[day.isoformat()] += 1

    def flush(self, conn: sqlite3.Connection, *, force: bool = False) -> None:
        """Write the pending counts. Failed writes stay pending."""
        now = time.monotonic()
        with self._lock:
            if not self._pending or (
                not force and now - self._last_flush < FLUSH_INTERVAL_SECONDS
            ):
                return
            self._last_flush = now
            pending, self._pending = self._pending, Counter()
        try:
            with conn:
                conn.executemany(
                    "INSERT INTO person_frame_discards(day, bird_frames) VALUES (?, ?) "
                    "ON CONFLICT(day) DO UPDATE SET "
                    "bird_frames = bird_frames + excluded.bird_frames",
                    sorted(pending.items()),
                )
                conn.execute(
                    "DELETE FROM person_frame_discards WHERE day < ?",
                    ((date.today() - timedelta(days=KEEP_DAYS)).isoformat(),),
                )
        except sqlite3.Error:
            with self._lock:
                self._pending.update(pending)
            raise

    def summary(self, conn: sqlite3.Connection, today: date) -> dict[str, int]:
        """Discarded bird frames today and in the last seven days."""
        first_day = (today - timedelta(days=6)).isoformat()
        counts: Counter[str] = Counter()
        for row in conn.execute(
            "SELECT day, bird_frames FROM person_frame_discards WHERE day >= ?",
            (first_day,),
        ):
            counts[row[0]] += int(row[1])
        with self._lock:
            pending = dict(self._pending)
        for day, frames in pending.items():
            if day >= first_day:
                counts[day] += frames
        return {
            "today": counts[today.isoformat()],
            "last_7_days": sum(counts.values()),
        }
