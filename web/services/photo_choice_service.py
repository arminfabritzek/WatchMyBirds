"""The owner's choice between the standard photo ranking and their own taste."""

from __future__ import annotations

from typing import Any

from core import photo_preference


def get_status() -> dict[str, Any]:
    return photo_preference.station_status()


def get_notice() -> dict[str, Any] | None:
    return photo_preference.station_notice()


def use_standard_choice() -> int:
    return photo_preference.station_choose_standard()


def use_personal_choice() -> None:
    photo_preference.station_choose_personal()


def dismiss_notice() -> None:
    photo_preference.station_dismiss_notice()
