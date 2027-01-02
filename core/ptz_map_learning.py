"""Automatic map improvement of the package, for the page that controls it.

Older packages do not have it; then ``of`` returns nothing and the app shows
nothing. No call here moves the camera or waits for a drive.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core.ptz_map_core import PtzMap
from core.ptz_map_places import PlaceNames
from utils.path_manager import get_path_manager


class LearningGone(RuntimeError):
    """The entry was already taken back, or the map was replaced."""


class MapLearning:
    def __init__(self, controller: Any, setup_dir: Path) -> None:
        self._controller = controller
        self._setup_dir = setup_dir

    def state(self) -> dict[str, Any]:
        return self._controller.map_learning()

    def place_names(self) -> dict[str, str]:
        """The names the user gave the places, by the package's short names."""
        names = PlaceNames(self._setup_dir).load()
        return {
            place["slug"]: names.get(place["name"], place["name"])
            for place in self._controller.list_places()
        }

    def switch(self, on: bool) -> None:
        self._controller.set_map_learning(on)

    def undo(self, entry_id: str) -> int:
        """Returns how many entries went; what was measured with it goes too."""
        try:
            return len(self._controller.undo_learned(entry_id))
        except KeyError as exc:
            raise LearningGone(entry_id) from exc

    def undo_all(self) -> int:
        return len(self._controller.undo_all_learned())

    def picture(self, entry_id: str) -> Path | None:
        # Only ids of the list: the name comes from the address of the request.
        if entry_id not in {entry["id"] for entry in self.state()["learned"]}:
            return None
        path = get_path_manager().contained_path(
            Path(self._controller.learned_image(entry_id)), self._setup_dir
        )
        return path if path is not None and path.is_file() else None


def of(ptz_map: PtzMap | None) -> MapLearning | None:
    found = None if ptz_map is None else ptz_map.measuring_controller()
    if found is None:
        return None
    controller, setup_dir = found
    needed = ("map_learning", "set_map_learning", "undo_learned", "undo_all_learned")
    if not all(hasattr(controller, name) for name in needed):
        return None
    return MapLearning(controller, setup_dir)
