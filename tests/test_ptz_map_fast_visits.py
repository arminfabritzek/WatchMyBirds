"""Visits at the widest view use the fast drive; close-ups keep the careful one."""

from __future__ import annotations

import inspect
from importlib.util import find_spec

import pytest

pytest.importorskip("image_guided_ptz")
if find_spec("image_guided_ptz.stages.fast") is None:
    pytest.skip("needs a package with the fast drive", allow_module_level=True)

from core.ptz_map_geometry import angle_between
from tests.test_ptz_map_patrol import (  # noqa: F401 - fixtures
    patrol_with,
    save,
    setup,
    station,
    wide,
)

SPOT = (30, -10)


@pytest.fixture
def results(station, monkeypatch):  # noqa: F811
    """What the package reported for every visit."""
    controller = station.driver._ready_controller()
    if "start" not in inspect.signature(controller.go_to).parameters:
        pytest.skip("needs a package with fast visits")
    seen: list[dict] = []
    real = controller.runner.visit

    def visit(*args, **kwargs):
        result = real(*args, **kwargs)
        seen.append(result)
        return result

    monkeypatch.setattr(controller.runner, "visit", visit)
    return seen


def go(station, name: str) -> dict:  # noqa: F811
    station.map.visit_place(station.places()[name]["id"])
    assert station.driver.wait(60)
    return station.map.status()["drive"]


def test_a_wide_place_is_reached_fast(station, results, monkeypatch):  # noqa: F811
    wide(monkeypatch)
    assert save(station, "Feeder", SPOT) == "saved"
    station.map.drive_home()
    assert station.driver.wait(60)
    assert go(station, "Feeder")["outcome"] == "arrived"
    assert results[-1]["fast"] and results[-1]["hit"]
    assert angle_between(station.camera.true_pose()[:2], SPOT) <= 2.0
    assert station.map.status()["position"]["state"] == "known"


def test_a_close_up_is_reached_carefully(station, results):  # noqa: F811
    assert save(station, "Close", (20, -12), half=0.04) == "saved"
    station.map.drive_home()
    assert station.driver.wait(60)
    assert go(station, "Close")["outcome"] == "arrived"
    assert "fast" not in results[-1] and results[-1]["zoomed"]


def test_a_visit_after_a_push_from_outside_still_arrives(
    station,  # noqa: F811
    results,
    monkeypatch,
):
    wide(monkeypatch)
    assert save(station, "Feeder", SPOT) == "saved"
    # Somebody turns the camera with another app; the map does not hear of it.
    station.link.start_continuous(pan=-1.0, tilt=0.0, zoom=0.0)
    station.camera.clock.sleep(1.5)
    station.link.stop()
    station.camera.clock.sleep(2.0)
    assert go(station, "Feeder")["outcome"] == "arrived"
    assert angle_between(station.camera.true_pose()[:2], SPOT) <= 2.0


def test_a_patrol_round_is_fast(station, results, monkeypatch):  # noqa: F811
    patrol_with(station, monkeypatch, {"A": SPOT, "B": (-30, -12)})
    station.pass_time(600)
    assert len(results) == 2
    assert all(result["fast"] and result["hit"] for result in results)
    status = station.map.status()
    assert status["drive"]["outcome"] == "patrol_done"
    assert status["position"]["state"] == "known", "and home again"
