"""LED ticker figures that never make a page wait for a database count."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

from core import gallery_core
from logging_config import get_logger
from web.services import db_service

logger = get_logger(__name__)


def count_today(date_iso: str) -> dict[str, Any]:
    with db_service.closing_connection() as conn:
        rows = [
            dict(row)
            for row in db_service.fetch_detections_for_gallery(
                conn, date_iso, order_by="time"
            )
        ]
    return gallery_core.today_figures(gallery_core.summarize_observations(rows))


def start_background(work: Callable[[], None]) -> None:
    threading.Thread(target=work, name="TickerStatsRefresh", daemon=True).start()


def _local_today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


class TickerStats:
    """Shows the last counted figures at once; recounts at most every few minutes."""

    def __init__(
        self,
        *,
        species_keys: Callable[[], set[str] | None],
        count: Callable[[str], dict[str, Any]] = count_today,
        run_in_background: Callable[[Callable[[], None]], None] | None = None,
        refresh_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
        today: Callable[[], str] = _local_today,
    ) -> None:
        self._species_keys = species_keys
        self._count = count
        # Looked up per call, so tests can swap the module-level runner.
        self._run_in_background = run_in_background or (
            lambda work: start_background(work)
        )
        self._refresh_seconds = refresh_seconds
        self._clock = clock
        self._today = today
        self._lock = threading.Lock()
        self._figures: dict[str, Any] | None = None
        self._attempt: tuple[str, float] | None = None
        self._refreshing = False

    def publish(self, date_iso: str, figures: dict[str, Any]) -> dict[str, Any]:
        """Store figures a page already counted; return them with the total."""
        keys = self._species_keys()
        stored = {
            **figures,
            "date": date_iso,
            "total_species": None
            if keys is None
            else len(keys | set(figures.get("species_last_seen") or {})),
        }
        with self._lock:
            self._figures = stored
            self._attempt = (date_iso, self._clock())
        return stored

    def today_last_seen(self) -> dict[str, str]:
        figures = self._current()
        return dict(figures.get("species_last_seen") or {}) if figures else {}

    def total_species(self) -> int | None:
        figures = self._current()
        return figures.get("total_species") if figures else None

    def stats(self) -> dict[str, Any]:
        today = self._today()
        with self._lock:
            due = (
                self._attempt is None
                or self._attempt[0] != today
                or self._clock() - self._attempt[1] >= self._refresh_seconds
            )
            start = due and not self._refreshing
            if start:
                self._refreshing = True
                self._attempt = (today, self._clock())
        if start:
            self._run_in_background(lambda: self._refresh(today))
        figures = self._current() or {}
        return {
            "today_visits": int(figures.get("visits") or 0),
            "today_busiest_hour": figures.get("busiest_hour") or "",
            "today_species_count": int(figures.get("species_count") or 0),
            "total_species": figures.get("total_species"),
        }

    def _current(self) -> dict[str, Any] | None:
        with self._lock:
            figures = self._figures
        if figures is None or figures["date"] != self._today():
            return None
        return figures

    def _refresh(self, date_iso: str) -> None:
        try:
            self.publish(date_iso, self._count(date_iso))
        except Exception:
            logger.warning("Ticker figures could not be counted", exc_info=True)
        finally:
            with self._lock:
                self._refreshing = False
