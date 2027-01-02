"""Automatic map improvement: what the page shows, in plain words."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from core import ptz_map_learning
from core.ptz_map_learning import LearningGone, MapLearning
from web.services import ptz_map_service

HISTORY_SHOWN = 30

KINDS = {
    "view": "Another look of a known view",
    "gap": "A spot the map did not know before",
    "home": "Another look of the wide view",
    "place": "Another look of a saved place",
}
ACTIONS = {
    "learned": "Learned a picture",
    "undone": "Taken back",
    "dropped": "Removed to make room",
    "rejected": "Removed because it did not fit the map",
    "switched_on": "Switched on",
    "switched_off": "Switched off",
}


def _of(detection_manager: Any) -> MapLearning | None:
    return ptz_map_learning.of(ptz_map_service.of(detection_manager))


def available(detection_manager: Any) -> bool:
    return _of(detection_manager) is not None


def page(detection_manager: Any) -> dict[str, Any] | None:
    learning = _of(detection_manager)
    if learning is None:
        return None
    state, places = learning.state(), learning.place_names()
    entries = [
        {
            "id": entry["id"],
            "text": _what(entry, places),
            "time": _local(entry["learned_utc"]),
            "uses": entry["uses"],
        }
        for entry in state["learned"]
    ]
    history = [
        {"text": ACTIONS[item["action"]], "time": _local(item["utc"])}
        for item in state["history"]
        if item["action"] in ACTIONS
    ]
    return {
        "enabled": state["enabled"],
        "entries": entries,
        "waiting": state["waiting"],
        "megabytes": round(state["bytes"] / 1e6, 1),
        "limit": state["limits"]["entries"],
        "history": history[:HISTORY_SHOWN],
    }


def _what(entry: dict[str, Any], places: dict[str, str]) -> str:
    name = places.get(entry.get("place") or "")
    if entry["kind"] == "place" and name:
        return f"Another look of “{name}”"
    return KINDS.get(entry["kind"], KINDS["view"])


def _local(moment: str) -> str:
    """In the time zone of the station, like the hours of the places."""
    return datetime.fromisoformat(moment).astimezone().strftime("%Y-%m-%d %H:%M")


def act(detection_manager: Any, action: str, entry_id: str) -> str:
    """Carry out one button; returns the message for the page."""
    learning = _of(detection_manager)
    if learning is None:
        return "There is no camera map that can learn."
    if action in ("on", "off"):
        learning.switch(action == "on")
        return ""
    if action == "undo-all":
        return _taken_back(learning.undo_all())
    if action == "undo":
        try:
            count = learning.undo(entry_id)
        except LearningGone:
            return "This picture was already taken back."
        more = " Pictures measured with it had to go, too." if count > 1 else ""
        return _taken_back(count) + more
    return ""


def _taken_back(count: int) -> str:
    return f"{count} picture{'' if count == 1 else 's'} taken back."


def picture(detection_manager: Any, entry_id: str) -> Path | None:
    learning = _of(detection_manager)
    return None if learning is None else learning.picture(entry_id)
