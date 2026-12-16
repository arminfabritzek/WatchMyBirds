"""When the night continuation of the personal scorer runs and stops."""

from __future__ import annotations

import threading

import pytest

from web.services import aesthetic_tag_scheduler
from web.services.nightly_jobs import photo_features_job


class _Night:
    def __init__(self) -> None:
        self.serial = 1
        self.now = True
        self.tagger_running = False
        self.finished: dict[str, bool] = {}


@pytest.fixture
def night(monkeypatch) -> _Night:
    state = _Night()
    monkeypatch.setattr(
        photo_features_job, "get_config", lambda: {"AESTHETIC_TAG_ENABLED": True}
    )
    monkeypatch.setattr(photo_features_job, "night_serial", lambda: state.serial)
    monkeypatch.setattr(photo_features_job, "night_now", lambda: state.now)
    monkeypatch.setattr(
        photo_features_job,
        "finished_for_tonight",
        lambda name: state.finished.get(name, True),
    )
    monkeypatch.setattr(
        aesthetic_tag_scheduler, "is_running", lambda: state.tagger_running
    )
    monkeypatch.setattr(
        aesthetic_tag_scheduler, "_check_dependencies_available", lambda: True
    )
    monkeypatch.setattr(photo_features_job, "update_progress", lambda name, p: None)
    return state


def _run(monkeypatch, job, *, reason="nightly auto", stop=None, exhausted=False):
    seen: list[bool] = []

    def fake_continuation(keep_going, **kwargs):
        seen.append(keep_going())
        return {"embedded": 1, "missing": 0, "left": 0, "exhausted": exhausted}

    monkeypatch.setattr(
        aesthetic_tag_scheduler, "run_feature_continuation", fake_continuation
    )
    job.run(stop or threading.Event(), reason)
    return seen[0]


@pytest.mark.parametrize("first", ["aesthetic_tagger", "sharpness", "photo_thinning"])
def test_waits_for_the_jobs_that_get_the_night_first(night, first) -> None:
    job = photo_features_job.PhotoFeaturesJob()
    night.finished[first] = False
    assert not job.should_run_in_daily_loop()
    night.finished[first] = True
    assert job.should_run_in_daily_loop()


def test_gives_way_to_any_tagger_run(night, monkeypatch) -> None:
    job = photo_features_job.PhotoFeaturesJob()
    night.tagger_running = True
    assert not job.should_run_in_daily_loop()
    assert _run(monkeypatch, job) is False
    # Given way, not done: it starts again once the tagger finished.
    night.tagger_running = False
    assert job.should_run_in_daily_loop()


def test_stops_at_the_end_of_the_night_unless_started_by_hand(
    night, monkeypatch
) -> None:
    job = photo_features_job.PhotoFeaturesJob()
    night.now = False
    assert _run(monkeypatch, job) is False
    assert _run(monkeypatch, job, reason="manual trigger") is True


def test_rests_until_the_next_night_after_an_empty_backlog_or_stop(
    night, monkeypatch
) -> None:
    job = photo_features_job.PhotoFeaturesJob()
    _run(monkeypatch, job, exhausted=True)
    assert not job.should_run_in_daily_loop()
    night.serial = 2
    assert job.should_run_in_daily_loop()

    stop = threading.Event()
    stop.set()
    assert _run(monkeypatch, job, stop=stop) is False
    assert not job.should_run_in_daily_loop()


def test_off_when_the_tagger_is_disabled(night, monkeypatch) -> None:
    monkeypatch.setattr(
        photo_features_job, "get_config", lambda: {"AESTHETIC_TAG_ENABLED": False}
    )
    assert not photo_features_job.PhotoFeaturesJob().should_run_in_daily_loop()
