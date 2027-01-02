"""Camera map for the page: plain states and texts, no package details."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote

from core.ptz_map_alarms import AreaRefused
from core.ptz_map_core import PtzMap
from core.ptz_map_drive import DriveRefused
from core.ptz_map_setup import SetupError
from logging_config import get_logger

logger = get_logger(__name__)

# A round with one far place takes about a minute; shorter intervals would keep
# the camera on the road instead of watching.
MIN_INTERVAL, MAX_INTERVAL = 5, 7 * 24 * 60  # minutes
MIN_STAY, MAX_STAY = 5, 600  # seconds
# Shorter stops give no minutes to compare spots with.
DEFAULT_STAY = 60
TIME = re.compile(r"([01]\d|2[0-3]):[0-5]\d")

POSITION_TEXTS = {
    "waiting": "Finding position…",
    "moving": "Moving…",
    "zoomed": "Zoomed in, position estimated",
    "dark": "Position unknown: too dark",
    "no_match": "Position unknown: this view is not on the map",
    "disagree": "Position unknown: the picture is not clear enough",
    "no_frames": "Position unknown: no camera picture",
    "error": "Position unknown: measuring failed",
    "setup": "A new map is being created",
}
PROBLEM_TEXTS = {
    "package_missing": "The camera map needs a package that is not installed here.",
    "map_unreadable": "The camera map could not be read.",
}
PHASE_TEXTS = {
    "finding": "Finding position…",
    "moving": "Moving…",
    "checking": "Checking…",
}
OUTCOME_TEXTS = {
    "arrived": "Arrived",
    "home": "At Home",
    "stopped": "Stopped",
    "short": "Stopped short: the camera cannot get closer to that spot",
    "low_detail": "Not reached: too little detail in the picture there",
    "outside": "Outside the map",
    "unconfirmed": "Probably there: too little detail in the picture to confirm the spot",
    "no_start": "Not started: the current view is not on the map. Move the camera a little and try again.",
    "unsteady": "Not reached: the picture did not come to rest",
    "dark": "Not reached: too dark to find the way",
    "home_missed": "Home not reached",
    "home_after_error": "Following ended with an error, at Home",
    "camera_error": "The camera did not answer",
    "failed": "The drive failed",
    "saved": "Place saved",
    "not_saved": "Not saved: the close-up could not be measured. Try again, or draw a larger area.",
    "not_zoomed": "Not reached: the close-up could not be measured. Try again, or draw a larger area.",
    "not_found": "The place was not found in the picture",
    "patrol_done": "Patrol round finished",
    "patrol_failed": "Patrol round ended: places were not found",
}
PATROL_STEPS = {
    "visiting": "Patrol: driving to {place}…",
    "dwelling": "Patrol: at {place}",
    "going_home": "Patrol: driving home…",
}
TO_WAITING_PLACE = "Driving home"
# How a way home ended if Home is a place and not the wide view, by outcome.
WAITING_TEXTS = {
    ("there", "home"): "At Home",
    ("there", "patrol_done"): "Patrol round finished, at Home",
    (
        "there",
        "home_after_error",
    ): "Following ended with an error, at Home",
    ("changed", "home"): "At the Home chosen before, not at the new one",
    ("changed", "patrol_done"): "At the Home chosen before, not at the new one",
    ("changed", "home_after_error"): "At the Home chosen before, not at the new one",
    ("there", "saved"): "Saved. This view is Home now.",
    ("missed", "saved"): "Saved, but not found again. At the wide view of the map",
    ("missed", "home"): "Home not reached, at the wide view of the map",
    ("missed", "patrol_done"): "Home not reached, at the wide view of the map",
}
# Outcomes whose text says that the camera is at Home.
AT_HOME = ("home", "home_after_error")
# Everything else went wrong, and a page says so even if it says little else.
SUCCESSES = ("arrived", "home", "stopped", "saved", "patrol_done", "unconfirmed")
FOLLOW_STEPS = {
    "following": "Following a bird",
    "returning": "Driving home",
    "stopping": "Stopping…",
}
# Where the texts for a drive to a spot would not fit.
FOLLOW_OUTCOME_TEXTS = {
    "unsteady": "Following ended: the picture did not come to rest",
    "dark": "Following ended: too dark",
    "failed": "Following failed",
}
# {time} is filled in by the page, in the time zone of whoever looks at it.
PATROL_TEXTS = {
    "due": "Next visit {time}",
    "user": "Waits after your last move, goes on {time}",
    "busy": "Waits: the camera is in use",
    "following": "Waits: following a bird",
    "setup": "Waits: the camera map setup is not finished",
    "dark": "Waits for daylight",
    "no_picture": "Waits for a camera picture",
    "failed": "Paused, several places were not found. Next try {time}",
    "camera_error": "The camera did not answer. Next try {time}",
    "no_places": "No place has a visit interval yet",
    "outside_hours": "Waits: outside the hours of all places",
}
PATROL_RETRY_TEXT = "The last round failed. Next try {time}"
BLOCKED_TEXTS = {
    "zoom_unmeasured": "Needs zoom measurement: the setup did not measure this close-up",
    "close_up_unproven": "Close-ups are not available on this computer yet",
}
REFUSED_TEXTS = {
    "outside": OUTCOME_TEXTS["outside"],
    "map_changed": "The camera map has changed. Reload the page.",
    "no_map": "There is no camera map.",
    "replaced": "Another camera action took over.",
    "bad_name": "Give the place a name with letters or digits, up to 60 characters.",
    "name_taken": "There is already a place with this name.",
    "no_place": "This place no longer exists.",
    **BLOCKED_TEXTS,
    "busy": "The camera is in use by another task. Try again when it is finished.",
}
AREA_TEXTS = {
    "suggestion_gone": "This suggestion is out of date.",
    "area_gone": "This area no longer exists.",
}
# Periods of the bird statistics, in days.
PERIODS: dict[str, int | None] = {"7": 7, "30": 30, "365": 365, "all": None}
DEFAULT_PERIOD = "30"
# Real drives on one camera took 12 to 56 s from a fast computer.
LONG_DRIVE_SECONDS = 60
LONG_DRIVE_HINT = "This can take a while on small computers."
SETUP_TEXTS = {
    "missing": "This folder is no longer there.",
    "incomplete": "This folder is not a complete setup.",
    "unreadable": "This folder could not be read as a setup.",
    "too_large": "This folder is too large to be a setup.",
    "no_frame": "There is no camera picture right now. Try again when the live view works.",
    "dark": "It is too dark to check the map. Try again in daylight.",
    "view_not_found": "The current camera view is not on this map. Check that the map belongs to this camera.",
    "zoomed_in": "The camera is zoomed in. Zoom out fully and try again.",
    "busy": "A map is already being checked.",
    "building": "A new map is being created. Wait until it is finished.",
    **PROBLEM_TEXTS,
}


def of(detection_manager: Any) -> PtzMap | None:
    """The map of the running app; None where the detector has none."""
    ptz_map = getattr(detection_manager, "ptz_map", None)
    return ptz_map if isinstance(ptz_map, PtzMap) else None


def status(ptz_map: PtzMap | None) -> dict[str, Any]:
    if ptz_map is None:
        return {"available": False}
    result = ptz_map.status()
    result["setup"], result["setup_running"] = _setup_notice(ptz_map)
    position = result.get("position")
    if position is not None:
        position["text"] = POSITION_TEXTS.get(position["reason"], "")
        drive = result.get("drive") or {}
        located = drive.get("active") and drive["kind"] != "follow"
        if located and position["reason"] == "moving":
            # The camera may stand still while it is being located.
            position["text"] = PHASE_TEXTS[drive["phase"]]
    places = result.get("places") or []
    for place in places:
        place["blocked_text"] = BLOCKED_TEXTS.get(place["blocked"])
    if result.get("drive"):
        names = {place["id"]: place["name"] for place in places}
        drive = result["drive"]
        drive["text"] = _drive_text(drive, names)
        drive["failed"] = not drive["active"] and (
            drive["outcome"] not in SUCCESSES or drive["waiting"] == "missed"
        )
        if not drive["active"] and _is_past(drive, result["at_home"]):
            drive["text"] = ""
    if result.get("patrol"):
        result["patrol"]["text"] = _patrol_text(result["patrol"])
    return result


def _is_past(drive: dict[str, Any], at_home: bool) -> bool:
    """How a drive ended says nothing any more once the camera looks elsewhere."""
    if drive["outcome"] in AT_HOME and drive["waiting"] in (None, "there"):
        return not at_home
    if drive["outcome"] == "home_missed" and at_home:
        return True
    return not drive["still_there"]


def _setup_notice(ptz_map: PtzMap) -> tuple[str, bool]:
    """One line below the live picture while a new map is being made or waits for the user, and
    whether the setup has the camera."""
    job = ptz_map.builder.status()["job"]
    if job is None:
        return "", False
    if job["state"] in ("running", "pausing", "stopping"):
        return "A new camera map is being created. The camera moves by itself.", True
    if job["state"] in ("paused", "failed"):
        return "The camera map setup is not finished and waits for you.", False
    return "", False


def _patrol_text(patrol: dict[str, Any]) -> str:
    if patrol["state"] == "off":
        return "Off"
    if patrol["state"] == "running":
        return "On its round"
    return PATROL_TEXTS.get(patrol["reason"], PATROL_RETRY_TEXT)


def _drive_text(drive: dict[str, Any], names: dict[str, str] | None = None) -> str:
    kind = drive.get("kind")
    if drive["active"] and drive.get("step") == "to_waiting_place":
        return TO_WAITING_PLACE
    if not drive["active"]:
        waited = WAITING_TEXTS.get((drive.get("waiting"), drive["outcome"]))
        if waited is not None:
            return waited
    if kind in ("follow", "return") and drive["active"]:
        return FOLLOW_STEPS[drive["step"]]
    if kind == "follow" and drive["outcome"] in FOLLOW_OUTCOME_TEXTS:
        return FOLLOW_OUTCOME_TEXTS[drive["outcome"]]
    if not drive["active"]:
        return OUTCOME_TEXTS.get(drive["outcome"], OUTCOME_TEXTS["failed"])
    step = PATROL_STEPS.get(drive.get("step") or "")
    if drive.get("kind") == "patrol" and step:
        place = str(drive.get("place") or "")
        return step.format(place=(names or {}).get(place, place))
    text = PHASE_TEXTS[drive["phase"]]
    if drive["seconds"] >= LONG_DRIVE_SECONDS:
        text = f"{text} {LONG_DRIVE_HINT}"
    return text


def drive_to(ptz_map: PtzMap | None, map_id: str, x: float, y: float) -> str | None:
    """Start a drive; returns the text of what is wrong, or None."""
    if ptz_map is None:
        return REFUSED_TEXTS["no_map"]
    return _refusal(lambda: ptz_map.drive_to(map_id, x, y))


def zoom_to(
    ptz_map: PtzMap | None, map_id: str, area: tuple[float, float, float, float]
) -> str | None:
    if ptz_map is None:
        return REFUSED_TEXTS["no_map"]
    return _refusal(lambda: ptz_map.zoom_to(map_id, area))


def parse_area(value: Any) -> tuple[float, float, float, float] | None:
    """A rectangle on the map picture in fractions; None if it is not one."""
    if not isinstance(value, list) or len(value) != 4:
        return None
    if not all(type(v) in (int, float) and 0 <= v <= 1 for v in value):
        return None
    x0, y0, x1, y1 = (float(v) for v in value)
    return None if x0 == x1 or y0 == y1 else (x0, y0, x1, y1)


def drive_home(ptz_map: PtzMap | None) -> str | None:
    if ptz_map is None:
        return REFUSED_TEXTS["no_map"]
    return _refusal(ptz_map.drive_home)


def stop_drive(ptz_map: PtzMap | None) -> str | None:
    if ptz_map is None:
        return REFUSED_TEXTS["no_map"]
    return _refusal(ptz_map.stop_drive)


def parse_schedule(data: dict[str, Any]) -> dict[str, Any] | None:
    """Interval, hours and stay from a request; None if they make no sense."""
    interval, stay = data.get("interval_min"), data.get("dwell_s", DEFAULT_STAY)
    start, end = data.get("from") or "", data.get("to") or ""
    if interval is not None and (
        type(interval) is not int or not MIN_INTERVAL <= interval <= MAX_INTERVAL
    ):
        return None
    if type(stay) is not int or not MIN_STAY <= stay <= MAX_STAY:
        return None
    window = None
    if start or end:
        # Equal times would mean "never".
        if not (_is_time(start) and _is_time(end)) or start == end:
            return None
        window = f"{start}-{end}"
    return {"interval_min": interval, "window": window, "dwell_s": float(stay)}


def _is_time(text: Any) -> bool:
    return isinstance(text, str) and bool(TIME.fullmatch(text))


def save_place(
    ptz_map: PtzMap | None,
    map_id: str,
    name: str,
    schedule: dict[str, Any],
    area: tuple[float, float, float, float] | None,
) -> str | None:
    if ptz_map is None:
        return REFUSED_TEXTS["no_map"]
    return _refusal(lambda: ptz_map.save_place(map_id, name, schedule, area))


def visit_place(ptz_map: PtzMap | None, place_id: str) -> str | None:
    if ptz_map is None:
        return REFUSED_TEXTS["no_map"]
    return _refusal(lambda: ptz_map.visit_place(place_id))


def update_place(
    ptz_map: PtzMap | None, place_id: str, schedule: dict[str, Any]
) -> str | None:
    if ptz_map is None:
        return REFUSED_TEXTS["no_map"]
    return _refusal(lambda: ptz_map.update_place(place_id, schedule))


def remove_place(ptz_map: PtzMap | None, place_id: str) -> str | None:
    if ptz_map is None:
        return REFUSED_TEXTS["no_map"]
    return _refusal(lambda: ptz_map.remove_place(place_id))


def choose_waiting_place(
    ptz_map: PtzMap | None, map_id: str, place_id: str | None
) -> str | None:
    if ptz_map is None:
        return REFUSED_TEXTS["no_map"]
    return _refusal(lambda: ptz_map.choose_waiting_place(map_id, place_id))


def wait_at_current_view(ptz_map: PtzMap | None, map_id: str) -> str | None:
    if ptz_map is None:
        return REFUSED_TEXTS["no_map"]
    return _refusal(lambda: ptz_map.wait_at_current_view(map_id))


def set_patrol(ptz_map: PtzMap | None, enabled: bool) -> str | None:
    if ptz_map is None:
        return REFUSED_TEXTS["no_map"]
    return _refusal(lambda: ptz_map.set_patrol(enabled))


def _refusal(action: Callable[[], Any]) -> str | None:
    try:
        action()
    except DriveRefused as exc:
        logger.info("Camera map drive refused: %s", exc)
        return REFUSED_TEXTS.get(exc.code, REFUSED_TEXTS["busy"])
    return None


def overview_image(ptz_map: PtzMap | None) -> Path | None:
    return None if ptz_map is None else ptz_map.overview_image()


def parse_period(text: str | None) -> int | None:
    """Days of a period from an address; anything unknown is the default."""
    return PERIODS.get(text or "", PERIODS[DEFAULT_PERIOD])


def bird_map(
    ptz_map: PtzMap | None,
    days: int | None,
    species: str | None,
    common_name: Callable[[str], str],
) -> dict[str, Any]:
    result = None if ptz_map is None else ptz_map.bird_map(days, species)
    if result is None:
        return {"available": False}
    for spot in [*result["spots"], *result["best"]["rate"], *result["best"]["visits"]]:
        spot["species"] = [
            {"name": common_name(key), "visits": visits}
            for key, visits in spot["species"]
        ]
    result["species"] = sorted(
        (
            {"key": key, "name": common_name(key), "visits": visits}
            for key, visits in result["species"]
        ),
        key=lambda entry: entry["name"].casefold(),
    )
    return {"available": True, **result}


def birds_at(
    ptz_map: PtzMap | None,
    map_id: str,
    spot: tuple[int, int],
    days: int | None,
    species: str | None,
    size: tuple[int, int] = (1, 1),
) -> list[int] | None:
    if ptz_map is None:
        return None
    return ptz_map.birds_at(map_id, spot, days, species, size)


def false_alarm_areas(ptz_map: PtzMap | None) -> dict[str, Any]:
    alarms = None if ptz_map is None else ptz_map.alarms
    if alarms is None:
        return {"available": False}
    result = alarms.overview()
    for entry in [*result["suggestions"], *result["areas"]]:
        name = entry["thumbnail"]
        if name:
            day = f"{name[:4]}-{name[4:6]}-{name[6:8]}"
            entry["thumbnail"] = "/uploads/derivatives/thumbs/" + quote(f"{day}/{name}")
    return {"available": True, **result}


def decide_area(ptz_map: PtzMap | None, key: int, accept: bool) -> str | None:
    """Accept or dismiss a suggestion; returns what is wrong, or None."""
    return _area_change(ptz_map, lambda alarms: alarms.decide(key, accept))


def switch_area(ptz_map: PtzMap | None, region_id: int, on: bool) -> str | None:
    return _area_change(ptz_map, lambda alarms: alarms.switch(region_id, on))


def _area_change(ptz_map: PtzMap | None, change: Callable[[Any], None]) -> str | None:
    alarms = None if ptz_map is None else ptz_map.alarms
    if alarms is None:
        return REFUSED_TEXTS["no_map"]
    try:
        change(alarms)
    except AreaRefused as exc:
        return AREA_TEXTS[exc.code]
    return None


def setup_overview(ptz_map: PtzMap | None) -> dict[str, Any]:
    if ptz_map is None:
        return {
            "camera_id": None,
            "in_use": None,
            "waiting": [],
            "problem_text": None,
        }
    result = ptz_map.setup_overview()
    result["problem_text"] = PROBLEM_TEXTS.get(result.pop("problem"))
    for entry in result["waiting"]:
        entry["problem_text"] = SETUP_TEXTS.get(entry.pop("problem"))
    return result


def use_setup(ptz_map: PtzMap | None, camera_id: int, name: str) -> str | None:
    """Take a setup over; returns the text of what is wrong, or None."""
    if ptz_map is None:
        return PROBLEM_TEXTS["package_missing"]
    try:
        ptz_map.use_setup(camera_id, name)
    except SetupError as exc:
        return SETUP_TEXTS.get(exc.code, "This map cannot be used.")
    return None
