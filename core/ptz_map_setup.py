"""Finished camera setups on disk: find, check, take over, back up."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.ptz_map_places import NAMES_FILE
from utils.path_manager import PathManager

logger = logging.getLogger(__name__)

REQUIRED_FILES = ("map/map.json", "calibration.yaml", "home.json")
OPTIONAL_FILES = ("places.json", NAMES_FILE, "setup_state.json", "rig.json")
FOLDERS = ("map", "views", "places", "learned")
# Visit pictures, session logs and stage reports stay behind: they are large,
# and the package works without them.
SKIPPED_FOLDERS = ("log",)
# A real setup has about 35 MB; anything far beyond is not one.
MAX_SETUP_BYTES = 500 * 1024 * 1024


class SetupError(ValueError):
    """A folder cannot be used; ``code`` maps to a text on the page."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class SetupInfo:
    map_id: str
    keyframes: int
    places: int
    created_utc: str


def map_id_of(setup_dir: Path) -> str:
    """Identity of a map: positions of two different maps are never comparable."""
    return hashlib.sha256((setup_dir / "map" / "map.json").read_bytes()).hexdigest()[
        :16
    ]


def has_setup(setup_dir: Path) -> bool:
    return all((setup_dir / name).is_file() for name in REQUIRED_FILES)


def inspect_setup(setup_dir: Path) -> SetupInfo:
    """Check a folder without the package; raise :class:`SetupError` if incomplete."""
    if not has_setup(setup_dir):
        raise SetupError("incomplete")
    try:
        map_data = json.loads((setup_dir / "map" / "map.json").read_text("utf-8"))
        keyframes = map_data["keyframes"]
        views = json.loads((setup_dir / "home.json").read_text("utf-8"))["views"]
        needed = [setup_dir / "map" / str(k["image"]) for k in keyframes]
        needed += [setup_dir / str(v["reference"]) for v in views.values()]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise SetupError("unreadable") from exc
    root = setup_dir.resolve()
    if not keyframes or not all(
        path.is_file() and path.resolve().is_relative_to(root) for path in needed
    ):
        raise SetupError("incomplete")
    places = 0
    if (setup_dir / "places.json").is_file():
        try:
            data = json.loads((setup_dir / "places.json").read_text("utf-8"))
            places = len(data["places"] if isinstance(data, dict) else data)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise SetupError("unreadable") from exc
    return SetupInfo(
        map_id=map_id_of(setup_dir),
        keyframes=len(keyframes),
        places=places,
        created_utc=min(str(k.get("captured_utc") or "") for k in keyframes),
    )


def setup_files(setup_dir: Path) -> Iterator[tuple[Path, str]]:
    """Files that make up a setup, with their path inside the folder."""
    for name in (*REQUIRED_FILES[1:], *OPTIONAL_FILES):
        path = setup_dir / name
        if path.is_file() and not path.is_symlink():
            yield path, name
    for folder in FOLDERS:
        for base, directories, names in os.walk(setup_dir / folder):
            directories[:] = sorted(d for d in directories if d not in SKIPPED_FOLDERS)
            for name in sorted(names):
                path = Path(base) / name
                if not name.startswith(".") and not path.is_symlink():
                    yield path, path.relative_to(setup_dir).as_posix()


def list_inbox(paths: PathManager) -> list[dict[str, Any]]:
    """Folders waiting to be taken over, complete or not."""
    inbox = paths.get_ptz_map_inbox_dir()
    if not inbox.is_dir():
        return []
    found = []
    for folder in sorted(inbox.iterdir()):
        if folder.name.startswith(".") or folder.is_symlink() or not folder.is_dir():
            continue
        entry: dict[str, Any] = {"name": folder.name, "problem": None}
        try:
            info = inspect_setup(folder)
            entry.update(
                keyframes=info.keyframes,
                places=info.places,
                created_utc=info.created_utc,
                map_id=info.map_id,
            )
        except SetupError as exc:
            entry["problem"] = exc.code
        found.append(entry)
    return found


def inbox_folder(paths: PathManager, name: str) -> Path:
    """The inbox folder of that exact name; nothing outside can be named."""
    for entry in list_inbox(paths):
        if entry["name"] == name:
            return paths.get_ptz_map_inbox_dir() / entry["name"]
    raise SetupError("missing")


def copy_setup(source: Path, target: Path) -> SetupInfo:
    """Copy the setup's own files into a new folder ``target``."""
    inspect_setup(source)
    files = list(setup_files(source))
    if sum(path.stat().st_size for path, _ in files) > MAX_SETUP_BYTES:
        raise SetupError("too_large")
    for path, name in files:
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        # copy2 keeps the time of map.json; the package uses it to tell
        # whether its stored overview picture still fits the map.
        shutil.copy2(path, destination)
    return inspect_setup(target)


def copy_with_zoom(current: Path, measured: Path) -> Path:
    """The setup in use with the zoom of another run of the same setup."""
    target = current.with_name("setup_new_zoom")
    if target.is_dir():
        shutil.rmtree(target)
    copy_setup(current, target)
    shutil.copy2(measured / "calibration.yaml", target / "calibration.yaml")
    path = target / "setup_state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    new = json.loads((measured / "setup_state.json").read_text(encoding="utf-8"))
    state.setdefault("stages", {})["zoom"] = new["stages"]["zoom"]
    path.write_text(json.dumps(state, indent=1), encoding="utf-8")
    return target


def install_setup(prepared: Path, setup_dir: Path) -> None:
    """Put a checked copy in place. The setup it replaces is kept beside it, and
    only that one: a map with its pictures can take more than 100 MB."""
    replaced = None
    if setup_dir.exists():
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        replaced = setup_dir.rename(setup_dir.with_name(f"setup_replaced_{stamp}"))
    prepared.rename(setup_dir)
    if replaced is None:
        return
    # Not by the time in the name: the clock may have been wrong.
    for older in setup_dir.parent.glob("setup_replaced_*"):
        if older != replaced and older.is_dir() and not older.is_symlink():
            shutil.rmtree(older, ignore_errors=True)


def restore_setups(staged_root: Path, paths: PathManager, keys: set[str]) -> int:
    """Bring setups from a backup back.

    ``cameras.yaml`` is not part of a backup, so after a new install the camera
    has no key or a new one. Such a map goes to the inbox, where "Use this map"
    connects it again; its positions in the database find it by the map id.
    """
    restored = 0
    for folder in sorted(staged_root.iterdir()) if staged_root.is_dir() else []:
        source = folder / "setup"
        try:
            info = inspect_setup(source)
            in_place = folder.name in keys and not has_setup(
                paths.get_ptz_map_setup_dir(folder.name)
            )
            if folder.name in keys and not in_place:
                current = paths.get_ptz_map_setup_dir(folder.name)
                if map_id_of(current) == info.map_id:
                    continue
            target = (
                paths.get_ptz_map_setup_dir(folder.name)
                if in_place
                else paths.get_ptz_map_inbox_dir() / f"restored-{info.map_id}"
            )
            if target.exists():
                continue
            copy_setup(source, target)
            restored += 1
        except (SetupError, OSError, ValueError):
            logger.warning("A camera map in the backup could not be restored")
    return restored
