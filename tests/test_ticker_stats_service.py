"""The LED ticker shows the last counted figures and never waits for a count."""

from __future__ import annotations

from collections.abc import Callable

from core.gallery_core import today_figures
from web.services.ticker_stats_service import TickerStats

FIGURES = {
    "visits": 7,
    "species_count": 2,
    "busiest_hour": "08:00",
    "species_last_seen": {"Parus_major": "20260101_081500", "Pica_pica": "x"},
}


class _Station:
    def __init__(self) -> None:
        self.now = 0.0
        self.day = "2026-01-01"
        self.pending: list[Callable[[], None]] = []
        self.counted: list[str] = []
        self.species: set[str] | None = {"Parus_major", "Sitta_europaea"}
        self.fail = False

    def count(self, date_iso: str) -> dict:
        self.counted.append(date_iso)
        if self.fail:
            raise RuntimeError("database busy")
        return FIGURES

    def ticker(self) -> TickerStats:
        return TickerStats(
            species_keys=lambda: self.species,
            count=self.count,
            run_in_background=self.pending.append,
            clock=lambda: self.now,
            today=lambda: self.day,
        )

    def finish_counts(self) -> None:
        while self.pending:
            self.pending.pop(0)()


def test_first_page_answers_at_once_and_counts_in_the_background() -> None:
    station = _Station()
    ticker = station.ticker()

    assert ticker.stats() == {
        "today_visits": 0,
        "today_busiest_hour": "",
        "today_species_count": 0,
        "total_species": None,
    }
    assert station.counted == [] and len(station.pending) == 1

    station.finish_counts()

    assert ticker.stats() == {
        "today_visits": 7,
        "today_busiest_hour": "08:00",
        "today_species_count": 2,
        "total_species": 3,
    }


def test_figures_are_recounted_at_most_every_five_minutes() -> None:
    station = _Station()
    ticker = station.ticker()
    ticker.stats()
    ticker.stats()
    assert len(station.pending) == 1  # One count at a time.
    station.finish_counts()

    station.now = 299.0
    ticker.stats()
    assert station.pending == []
    station.now = 300.0
    ticker.stats()
    assert len(station.pending) == 1


def test_a_failed_count_waits_for_the_next_window() -> None:
    station = _Station()
    station.fail = True
    ticker = station.ticker()
    ticker.stats()
    station.finish_counts()

    station.now = 10.0
    assert ticker.stats()["today_visits"] == 0
    assert station.pending == []


def test_a_new_day_hides_yesterdays_figures_and_recounts() -> None:
    station = _Station()
    ticker = station.ticker()
    ticker.stats()
    station.finish_counts()

    station.day = "2026-01-02"
    station.now = 1.0

    assert ticker.stats()["today_visits"] == 0
    assert ticker.today_last_seen() == {}
    station.finish_counts()
    assert station.counted == ["2026-01-01", "2026-01-02"]


def test_a_published_count_is_fresh_and_totals_snapshot_and_today_species() -> None:
    station = _Station()
    ticker = station.ticker()

    published = ticker.publish("2026-01-01", FIGURES)
    ticker.stats()

    assert published["total_species"] == 3
    assert station.pending == []
    assert ticker.total_species() == 3
    assert ticker.today_last_seen()["Parus_major"] == "20260101_081500"


def test_total_is_unknown_until_the_first_snapshot() -> None:
    station = _Station()
    station.species = None

    assert station.ticker().publish("2026-01-01", FIGURES)["total_species"] is None


def test_today_figures_match_the_homepage_rules() -> None:
    detections = [
        {"image_timestamp": "20260101_071000", "species_key": "Parus_major"},
        {"image_timestamp": "20260101_081000", "species_key": "Parus_major"},
        {"image_timestamp": "20260101_082000", "species_key": "Unknown_species"},
        {"image_timestamp": "20260101_073000", "species_key": "Pica_pica"},
    ]
    summary = {
        "detections": detections,
        "summary": {"total_observations": 3, "species_counts": {"a": 1, "b": 2}},
    }

    assert today_figures(summary) == {
        "visits": 3,
        "species_count": 2,
        "busiest_hour": "07:00",  # The earlier hour wins a tie.
        "species_last_seen": {
            "Parus_major": "20260101_081000",
            "Pica_pica": "20260101_073000",
        },
    }
