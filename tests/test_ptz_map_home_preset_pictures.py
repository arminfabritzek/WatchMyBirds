"""Home by a camera preset with the real comparison of pictures."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("image_guided_ptz")

from core.ptz_map_preset import PresetDrive
from tests.test_ptz_map_follow import make_station as make_station  # fixtures
from tests.test_ptz_map_follow import setup as setup
from tests.test_ptz_map_home_preset import Home, everywhere
from tests.test_ptz_map_home_preset import home as home
from tests.test_ptz_map_home_preset import no_brake as no_brake
from tests.test_ptz_map_home_preset import station as station
from tests.test_ptz_map_waiting import close_ups as close_ups

pytestmark = pytest.mark.real_pictures


@pytest.mark.parametrize("zoom", [3.0, 1.0], ids=["close-up", "wide place"])
def test_the_picture_proves_home_and_unmasks_another_view(station, zoom):
    home = Home(station, zoom)
    home.learn()
    foreign = home.presets.stored["32"] = (-20.0, -20.0, 1.0)
    home.away(pan=1.0, seconds=4)
    home.back()
    assert home.there() and home.presets.saves == ["32"]
    assert home.presets.stored["32"] == foreign


@pytest.mark.parametrize("pictures", [1, 4])
def test_a_bird_in_front_of_the_lens_is_no_witness(home, monkeypatch, pictures):
    """The camera ignores its presets, and something passes while one is asked."""
    theirs = home.presets.stored = everywhere()
    theirs = dict(theirs)
    home.presets.ignores = True
    look, seen = PresetDrive._look_small, [0, 0]

    def passing(self: Any) -> Any:
        picture = look(self)
        asked = len(home.presets.gotos)
        if asked and home.presets.gotos[-1] == "1":
            seen[:] = [asked, seen[1] + 1 if seen[0] == asked else 1]
            if 2 <= seen[1] < 2 + pictures:
                return picture[:, ::-1].copy()
        return picture

    monkeypatch.setattr(PresetDrive, "_look_small", passing)
    for _ in range(3):
        home.away()
        home.back()
        assert home.there() and home.presets.stored == theirs
    assert "1" in home.presets.gotos and home.presets.saves == []
