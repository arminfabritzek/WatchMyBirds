"""Home by a camera preset: faster than by the map, and proven by the picture.

The app stores the preset itself. "Accepted" means nothing on many cameras: they accept
presets that are empty or that they cannot store, and nothing moves. So only the picture
counts, for the arrival as well as for whether a slot is free. Whatever does not end at
Home leaves the way to the map, as without this module.

A preset of ours is *saved*, and *confirmed* once the picture showed a return from a
clearly different view.

All this is only for cameras that list every slot, used or not. Others drive by the map:
their list may miss a preset of the user, we have no such camera to test on, and a slower
Home is harmless while a lost preset is not.

A slot that moves nothing may still hold a preset of the user: some cameras refuse or
ignore every preset for hours or weeks. So a slot is only free if another preset, the
*witness*, brings the camera to a lasting new view directly before and after it was
asked, and that from two different views. :func:`may_save` alone decides, and every
doubt ends in "do not save": a slower way home is harmless, a lost preset is not.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from core.ptz_map_geometry import MapView, angle_between
from core.ptz_map_position import compare_pictures, small_grey
from core.ptz_map_waiting import Pose, locate_by_picture

logger = logging.getLogger(__name__)

PRESET_NAME = "WatchMyBirds Home"

# A camera that has not moved in the picture for so long stands: a stream is up to 2 s
# behind and a motor starts within a second; the rest is reserve. It also covers the pause
# some cameras make between turning and zooming.
REST_SEC = 4.0
# After a move the picture may show the time before it for so long.
STREAM_LATE_SEC = 2.5
LOOK_GAP_SEC = 0.4
# So many pictures in a row without a change are enough to look whether this is Home.
STILL_LOOKS = 3
# Two looks at the still picture, and how well they must agree. The comparison itself
# varies by less than a tenth of this.
SECOND_LOOK_SEC = 0.5
AGREE_DEG = 0.5
AGREE_ZOOM = 1.05
LOOKS = 4
# An error below this share of the picture is not seen by anybody.
NOT_SEEN_SHARE = 1 / 32
CORRECTIONS = 3
# From this far off, a preset that shows the view here must move the picture there.
# The comparison of two pictures notices about a hundredth of the width.
CLEARLY_OFF_SHARE = 1 / 4
CLEARLY_OFF_ZOOM = 1.3
# After so many failures in a row the preset rests, twice as long each time.
FAILURES = 3
# A slot of ours that so many ways home did not end at Home is given up, unless the
# picture shows at once that it leads somewhere else. A bird in front of the lens, fog or
# snow must not cost a slot each time: over the months the camera would fill up.
MISSES = 3
PAUSE_SEC = 3600.0
MAX_PAUSE_SEC = 24 * 3600.0
# So many slots are tried before the search rests: enough to pass a few used ones, and to
# halve 32 down to one.
SEARCH_TRIES = 8
# Many cameras use the preset numbers from 33 on for functions: turn round, patrol, scan,
# menu, restart. Merely asking for one of them would start it.
HIGHEST_SLOT = 32
# So many presets of the settings are asked to be the witness; each one that is deleted
# costs REST_SEC.
WITNESSES = 2
# With so many slots kept for former Homes no further one is taken. Enough to go back
# and forth between a few Homes; many cameras have only a handful of free slots.
OWN_SLOTS = 4
# The name of the wide view of the map as Home; a place has its id.
WIDE_HOME = "wide view"
# Pauses are kept for so many Homes. Every "Use the current view" makes a new one.
HOMES_KNOWN = 20
# In place of a Home: the pause of a camera that does not even obey a preset that should
# move it. It holds for all Homes.
CAMERA = ""


class Presets(Protocol):
    """The camera's presets, while the job has the camera (``LeasedClient``)."""

    def goto_preset(self, token: str, limit_sec: float) -> bool: ...

    def preset_over(self) -> None: ...

    def save_preset(self, name: str, token: str) -> str | None: ...

    def reserved_presets(self) -> list[str]: ...

    def preset_slots(self) -> tuple[int, list[str]]: ...

    def stop(self) -> None: ...


@dataclass(frozen=True)
class HomeTarget:
    """The view the user calls Home, and the picture kept of it."""

    id: str
    pose: Pose
    picture: Path

    @classmethod
    def of(cls, name: str, pose: Pose, picture: Path) -> HomeTarget | None:
        """The id changes with the picture: a new view under an old name is another
        Home and gets a preset of its own."""
        try:
            content = picture.read_bytes()
        except OSError:
            return None
        print_of = hashlib.sha256(repr(pose).encode() + content).hexdigest()[:16]
        return cls(f"{name}:{print_of}", pose, picture)


# --------------------------------------------------------------------- slots
@dataclass(frozen=True)
class OwnSlot:
    """What we stored in a slot for a Home that is not the present one."""

    home: str
    token: str
    pose: Pose
    picture: Path


def _pose(kept: Any) -> Pose | None:
    if not isinstance(kept, list) or len(kept) != 3:
        return None
    return float(kept[0]), float(kept[1]), float(kept[2])


def _number(token: str) -> int | None:
    found = re.search(r"(\d+)$", token)
    return int(found.group(1)) if found else None


def all_slots(maximum: int, listed: Iterable[str]) -> dict[int, str]:
    """The slots that may be tried, by number; none unless the camera lists each number
    that is asked for. More it need not list: some declare more than they have."""
    numbered = {n: token for token in listed if (n := _number(token)) is not None}
    numbers = range(1, min(maximum, HIGHEST_SLOT) + 1)
    if not all(n in numbered for n in numbers):
        return {}
    return {n: numbered[n] for n in numbers}


def next_slot(
    slots: dict[int, str], used: set[int], not_storing: set[int]
) -> str | None:
    """The next one to try, from the highest down.

    A camera may declare more than it stores. Once a slot did not store, the next one
    is half way down to the highest used one, for that one stores. Going down one by one
    would take dozens of ways home on such a camera.
    """
    top = min(not_storing, default=None)
    below = max((n for n in used if top is None or n < top), default=0)
    left = [n for n in slots if n not in used and (top is None or n < top)]
    if not left:
        return None
    if top is None:
        return slots[max(left)]
    between = [n for n in left if n > below]
    if not between:
        return slots[max(left)]
    middle = (below + top) // 2
    return slots[max((n for n in between if n <= middle), default=min(between))]


def _sound(kept: Any, kind: str) -> dict[str, Any]:
    """The entries of this part of the file that have the shape the app writes."""
    if not isinstance(kept, dict):
        return {}

    def fits(value: Any) -> bool:
        if kind == "full":
            return isinstance(value, list) and all(isinstance(t, str) for t in value)
        if not isinstance(value, dict):
            return False
        if kind == "homes":
            counts = (value.get("missed", 0), value.get("slack", 0))
            return (
                isinstance(value.get("token"), str)
                and "confirmed" in value
                and all(isinstance(number, int) for number in counts)
            )
        return value.keys() == NO_PAUSE.keys() and all(
            isinstance(number, (int, float)) for number in value.values()
        )

    return {key: value for key, value in kept.items() if fits(value)}


def _texts(kept: Any) -> list[str]:
    return [t for t in kept if isinstance(t, str)] if isinstance(kept, list) else []


NO_PAUSE = {"failures": 0, "tried": 0, "pauses": 0, "until": 0.0}


class SlotMemory:
    """What is known about the presets of one camera and map (``home_preset.json``)."""

    def __init__(
        self, path: Path, map_id: str, wall: Callable[[], float] = time.time
    ) -> None:
        self._path = path
        self._wall = wall
        self.offers_slots = True  # until the camera lists none
        data: Any = None
        try:
            data = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):
            pass  # nothing is known; every slot is tested again
        if not isinstance(data, dict) or data.get("map_id") != map_id:
            data = {}
        # The page reads this as well: a wrong part is left out, whatever it is.
        self._data: dict[str, Any] = {
            "map_id": map_id,
            # id of a Home -> what we stored for it
            "homes": _sound(data.get("homes"), "homes"),
            # slots that led somewhere, the latest last
            "used": _texts(data.get("used")),
            "not_storing": _texts(data.get("not_storing")),
            # The pauses of each Home: what fails for one need not fail for another.
            "rests": _sound(data.get("rests"), "rests"),
            # Homes the log named as having no preset
            "told": _texts(data.get("told")),
            # Homes without a preset -> ours for earlier Homes, which leave none
            "full": _sound(data.get("full"), "full"),
        }

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        draft = self._path.with_suffix(".new")
        draft.write_text(json.dumps(self._data), "utf-8")
        os.replace(draft, self._path)

    def resting(self, home: str) -> bool:
        rests = self._data["rests"]
        lefts = (
            rests.get(who, NO_PAUSE)["until"] - self._wall() for who in (home, CAMERA)
        )
        # A clock that was wrong when the pause began must not make it endless.
        return any(0 < left <= MAX_PAUSE_SEC for left in lefts)

    def _count(self, home: str) -> dict[str, float]:
        """Failures, tries and pauses of this Home, to be changed."""
        rests = self._data["rests"]
        if home not in rests:
            rests[home] = dict(NO_PAUSE)
            for old in [who for who in rests if who != CAMERA][:-HOMES_KNOWN]:
                del rests[old]
        return rests[home]

    def of_earlier_homes(self, name: str) -> list[int] | None:
        """Not None: our presets for earlier Homes leave none for the Home of this name.
        The numbers are those that still showed our view when the camera last went there;
        any other may be the user's by now."""
        full = [
            tokens
            for home, tokens in list(self._data["full"].items())
            if home.rpartition(":")[0] == name
        ]
        if not full or not self.offers_slots:
            return None
        mine = {str(kept["token"]): kept for kept in list(self._data["homes"].values())}
        if not all(token in mine for token in full[-1]):
            return None  # there is room now
        shown = [token for token in full[-1] if mine[token].get("shown")]
        return [n for token in shown if (n := _number(token)) is not None]

    def found_full(self, home: str) -> bool:
        return home in self._data["full"]

    def _has_one(self, home: str) -> None:
        """A Home of this name has a preset, so none of its earlier views counts."""
        name, full = home.rpartition(":")[0], self._data["full"]
        self._data["full"] = {
            other: tokens
            for other, tokens in full.items()
            if other.rpartition(":")[0] != name
        }

    def note_shown(self, home: str, shown: bool) -> None:
        """Whether the camera, sent to this slot, showed what we had stored there."""
        self._data["homes"][home]["shown"] = shown

    def token(self, home: str) -> str | None:
        kept = self._data["homes"].get(home)
        return None if kept is None else str(kept["token"])

    def confirmed(self, home: str) -> bool:
        return bool((self._data["homes"].get(home) or {}).get("confirmed"))

    def candidate(self, slots: dict[int, str], reserved: set[str]) -> str | None:
        """A slot that may be free. Those saved for another Home are not: the user may
        choose that one again, or somebody stored a view of their own there."""
        mine = {str(kept["token"]) for kept in self._data["homes"].values()}
        open_to_us = {
            n: token
            for n, token in slots.items()
            if token not in reserved and token not in mine
        }
        taken = {n for n, token in slots.items() if n not in open_to_us}
        used, not_storing = (
            {n for token in self._data[kind] if (n := _number(token)) is not None}
            for kind in ("used", "not_storing")
        )
        return next_slot(slots, used | taken, not_storing)

    def note_all_tried(self, home: str) -> None:
        """After the pause it begins anew: somebody may have deleted a preset."""
        self._data["used"], self._data["not_storing"] = [], []
        self._rest(home)

    def own_slots(self, home: str) -> list[OwnSlot]:
        """Slots saved for other Homes, the one not used for the longest time first."""
        return [
            OwnSlot(other, str(kept["token"]), pose, self._picture(str(kept["token"])))
            for other, kept in self._data["homes"].items()
            if other != home and (pose := _pose(kept.get("pose"))) is not None
        ]

    def _picture(self, token: str) -> Path:
        name = hashlib.sha256(token.encode()).hexdigest()[:12]
        return self._path.with_name("home_presets") / f"{name}.png"

    def witnesses(self, token: str, in_settings: list[str]) -> list[str]:
        """Presets that should move the camera: one that did before, and only if that
        one does not, those of the settings."""
        homes = self._data["homes"].values()
        known = [str(kept["token"]) for kept in homes if kept["confirmed"]]
        known = [t for t in [*known, *reversed(self._data["used"])] if t != token]
        others = [t for t in in_settings if t != token][:WITNESSES]
        # Without those a second one: the first may just have been deleted.
        return list(dict.fromkeys([*known[: 1 if others else 2], *others]))

    def note_tried(self, home: str, most: int = SEARCH_TRIES) -> None:
        count = self._count(home)
        count["tried"] += 1
        if count["tried"] >= most:
            self._rest(home)
        else:
            self._save()

    def camera_obeyed(self) -> None:
        if self._data["rests"].pop(CAMERA, None):
            self._save()

    def note_full(self, home: str, tokens: list[str]) -> None:
        """No slot is left for this Home. Each way home looks at another one of
        ``tokens``, whether somebody deleted it; after all of them it pauses."""
        full = {h: kept for h, kept in self._data["full"].items() if h != home}
        full[home] = sorted(tokens, reverse=True)
        self._data["full"] = dict(list(full.items())[-HOMES_KNOWN:])
        if home not in self._data["told"]:
            self._data["told"] = [*self._data["told"], home][-HOMES_KNOWN:]
            logger.info(
                "Home preset: the presets of the app (%s) belong to earlier Homes, "
                "this Home is reached by the map",
                ", ".join(full[home]),
            )
        self.note_tried(home, len(tokens))

    def note_used(self, token: str) -> None:
        self._data["used"] = [t for t in self._data["used"] if t != token] + [token]
        self._save()

    def note_not_storing(self, token: str) -> None:
        self._data["not_storing"].append(token)
        self._save()

    def saved(
        self, home: HomeTarget, token: str, pose: Pose, picture: np.ndarray
    ) -> None:
        """``pose`` and ``picture`` are what the camera showed when it stored the slot."""
        homes = self._data["homes"]
        for other in [k for k, kept in homes.items() if kept["token"] == token]:
            del homes[other]
        path = self._picture(token)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Without the copy the slot works as well, but is never used again for another.
        kept = list(pose) if cv2.imwrite(str(path), picture) else None
        homes[home.id] = {"token": token, "confirmed": False, "pose": kept, "missed": 0}
        self._has_one(home.id)
        self._save()

    def missed(self, home: str, elsewhere: bool, seeker: str) -> bool:
        """The slot did not end at Home; ``elsewhere``: the picture shows another view.
        True: it is somebody's view now, so it is given up. ``seeker`` is the Home the
        camera was on its way to.

        A camera that never ends where it should keeps its slot: until a preset has
        worked again after a pause, a new one would fail just the same."""
        kept = self._data["homes"][home]
        kept["missed"], kept["shown"] = int(kept.get("missed", 0)) + 1, False
        self._save()
        if kept["confirmed"] and elsewhere:
            return True
        return kept["missed"] >= MISSES and not any(
            self._data["rests"].get(who, NO_PAUSE)["pauses"] for who in (seeker, CAMERA)
        )

    def keep_for_later(self, home: str) -> None:
        """Another one is tried first the next time."""
        self._data["homes"][home] = self._data["homes"].pop(home)
        self._save()

    def forget(self, home: str) -> None:
        self._data["homes"].pop(home, None)
        self._save()

    def worked(self, home: str) -> None:
        homes, count = self._data["homes"], self._count(home)
        changed = any(count.values()) or home != next(reversed(homes))
        kept = homes[home] = homes.pop(home)
        changed = changed or not kept["confirmed"]
        changed = changed or kept.get("missed")
        changed = changed or not kept.get("shown")
        kept.update(confirmed=True, missed=0, shown=True)
        if self._data["rests"].pop(CAMERA, None):
            changed = True
        if kept.get("slack"):
            kept["slack"] -= 1
            changed = True
        if not kept.get("slack"):
            count.update(failures=0, tried=0, pauses=0, until=0.0)
        if changed:
            self._save()

    def missed_by_slack(self, home: str) -> None:
        """The slot is good, but its drives end beside Home by the gear slack. It is
        kept and pauses like any failure. It may fail from one side only, so the count
        starts anew only after as many good drives in a row."""
        self._data["homes"][home].update(confirmed=True, shown=True, slack=FAILURES)
        self.failed(home)

    def failed(self, home: str) -> None:
        """After a pause one more failure is enough: an inaccurate camera must not take
        slot after slot."""
        count = self._count(home)
        count["failures"] += 1
        if count["failures"] >= FAILURES or count["pauses"]:
            self._rest(home)
        else:
            self._save()

    def _rest(self, home: str) -> None:
        count = self._count(home)
        pause = min(PAUSE_SEC * 2 ** min(count["pauses"], 10), MAX_PAUSE_SEC)
        count.update(failures=0, tried=0, until=self._wall() + pause)
        count["pauses"] += 1
        self._save()
        logger.info("Home preset: not tried for %.0f h", pause / 3600)


# ------------------------------------------------------------------ permission
@dataclass(frozen=True)
class SaveCase:
    """What is known about a slot in the moment before it would be saved to. All of it
    was seen during this way home."""

    at_home: bool  # two pictures that agree show Home
    listed: bool  # just now, by a camera that lists every slot
    in_settings: bool  # the overview or a zone
    began_elsewhere: bool  # the way home began at a known view clearly off Home
    proven_empty: bool  # nothing moved from two views, each between two witnesses
    at_home_it_did: str  # what happened when it was asked at Home


def may_save(case: SaveCase) -> bool:
    """The only place that allows to store a preset. Every doubt means no."""
    return (
        case.at_home
        and case.listed
        and not case.in_settings
        and case.began_elsewhere
        and case.proven_empty
        and case.at_home_it_did == "nothing"
    )


# --------------------------------------------------------------------- drive
def longest_drive_sec(
    model: Any, view: MapView, start: Pose | None, home: Pose
) -> float:
    """Twice what the way takes at the speeds measured for the map, and the time until
    a move is seen. From an unknown start: the way across the whole map."""
    if start is None:
        scale = view.overview.px_per_deg
        pan, tilt = view.overview.width / scale, view.overview.height / scale
        zooms = (1.0, float(model.zoom.zoom_max or 1.0))
    else:
        pan, tilt = abs(start[0] - home[0]), abs(start[1] - home[1])
        zooms = (start[2], home[2])

    def seconds(axis: str, way: float) -> float:
        slowest = min(
            model.axes[f"{axis}{sign}"].speed_dps * model.speed_factor(zoom, axis)
            for sign in "+-"
            for zoom in (*zooms, home[2])
        )
        return way / max(slowest, 0.1)

    rate = min(model.zoom.rate_in, model.zoom.rate_out)
    zoom = abs(math.log(max(zooms) / min(zooms))) / max(rate, 0.01)
    return 2 * max(seconds("pan", pan), seconds("tilt", tilt), zoom) + REST_SEC


class PresetDrive:
    """The part of presets in one way home: :meth:`go` before the map is asked, and
    :meth:`keep` once the map has brought the camera Home."""

    def __init__(
        self,
        controller: Any,
        view: MapView,
        memory: SlotMemory,
        home: HomeTarget,
        start: Pose | None,
        is_at: Callable[[Pose, Pose], bool],
        find: Callable[[], Pose | None] = lambda: None,
        settled: bool = False,
    ) -> None:
        self._controller = controller
        self._presets: Presets = controller.rig.driver.client
        self._clock = controller.rig.clock
        self._view = view
        self._memory = memory
        self._home = home
        self._is_at = is_at
        self._find = find  # looks on the whole map, for a view that is not known
        self._settled = settled  # it stood before, for longer than a stream is late
        model = controller.runner.model
        self._limit = longest_drive_sec(model, view, start, home.pose)
        # Where the presets of others lead, nobody knows.
        self._longest = longest_drive_sec(model, view, None, home.pose)
        self._start_pose = start
        self._start: np.ndarray | None = None  # the small picture before any move
        self._start_known = False
        self._began_elsewhere = False
        self._free: str | None = None  # moved nothing so far; to be tested at Home
        self._proven_empty = False
        self._asked_in_settings: list[str] = []
        self._camera_obeys = True  # a preset that should move it does
        self.moved = False
        self.pose: Pose | None = None  # where the camera is now, if the picture says

    # ---------------------------------------------------------------- there
    def go(self) -> Pose | None:
        """The pose at Home, or None: then the way by the map is still to be driven."""
        if self._memory.found_full(self._home.id):
            self._slots()  # does it still offer any? The page tells about it
        if self._memory.resting(self._home.id):
            return None
        if not self._settled:
            self._clock.sleep(STREAM_LATE_SEC)  # the picture may be older than the move
        first = self._look()
        self._start = small_grey(first)
        here = self._locate(first)
        near = here is not None and not self._clearly_off(here)
        if here is not None and self._is_at(here, self._home.pose):
            if self._at_home():
                return self.pose
        self.pose = None
        self._note_start(here or self._start_pose)
        token = self._memory.token(self._home.id)
        self._asked_in_settings = self._presets.reserved_presets()
        if token is not None and token in self._asked_in_settings:
            # The user took it for something else.
            self._memory.forget(self._home.id)
            token = None
        if token is None:
            self._search()
            return None
        result = self._drive_to(token, arrived=self._at_home, limit=self._limit)
        landed = None
        # "unclear" says only that start and end look alike, as after zooming out in the
        # direction of Home. Where it stands now, the picture tells.
        if result in ("moved", "unclear") or (result == "nothing" and near):
            landed = self.pose = self.pose or self._located()
            if self._arrived():
                if not near and result == "moved":
                    self._memory.worked(self._home.id)
                return self.pose
            if landed and self._slack_explains(landed, self._home.pose):
                # Once from the other side. It takes long, so it is no full success.
                if self._from_the_other_side(token, landed) and self._arrived():
                    return self.pose
                self._memory.missed_by_slack(self._home.id)
                return None
        if result == "nothing" and not near:
            self._locate_start()
        if result != "nothing" or not near:  # so near it may have moved unseen
            self._judge(token, result, landed)
        return None

    def _note_start(self, pose: Pose | None) -> None:
        self._start_known = pose is not None
        self._began_elsewhere = pose is not None and self._clearly_off(pose)

    def _locate_start(self) -> None:
        """Where the camera is, if nobody knows yet. The map is made of wide views and
        seldom knows a close-up, so it zooms out first; the way home does so as well."""
        if self._start_known:
            return
        zoom, driver = self._controller.runner.model.zoom, self._controller.rig.driver
        longest = driver.capabilities.max_pulse_ms
        # Half as much again as from the closest view; at the widest nothing moves.
        seconds = 1.5 * math.log(float(zoom.zoom_max or 1.0)) / max(zoom.rate_out, 0.01)
        self.moved = True
        for _ in range(math.ceil(1000 * seconds / longest)):
            driver.pulse(zoom=-1, duration_ms=longest)
        self._clock.sleep(STREAM_LATE_SEC)
        self._start = self._look_small()
        self._note_start(self._find())

    def _at_home(self) -> bool:
        self.pose = self._located()
        return self.pose is not None and self._is_at(self.pose, self._home.pose)

    def _judge(self, token: str, result: str, landed: Pose | None) -> None:
        """Why it did not end at Home, and what becomes of the slot."""
        logger.info("Home preset: not at Home (%s)", result)
        home = self._home.id
        if result == "moved":
            where = landed or self._find()
            elsewhere = where is not None and self._clearly_off(where)
            if self._memory.missed(home, elsewhere, home):
                # Somebody stored a view there. It stays; Home gets another slot.
                self._memory.forget(home)
                self._memory.note_used(token)
                return
        elif (
            result == "nothing"
            and self._began_elsewhere
            and token in self._slots().values()
            and self._empty(token)
        ):
            if not self._memory.confirmed(home):
                self._memory.forget(home)
                self._memory.note_not_storing(token)
                return
            self._free = token  # deleted; it is saved again
        self._memory.failed(self._at_fault)

    @property
    def _at_fault(self) -> str:
        """Who pauses after vain tries: this Home, or the camera for all of them."""
        return self._home.id if self._camera_obeys else CAMERA

    # -------------------------------------------------------------- free slots
    def _slots(self) -> dict[int, str]:
        slots = all_slots(*self._presets.preset_slots())
        self._memory.offers_slots = bool(slots)
        return slots

    def _search(self) -> None:
        """Look at one slot that may be free, or at an own one that is not needed."""
        slots = self._slots()
        if not slots:
            return
        reserved = set(self._asked_in_settings)
        token = self._memory.candidate(slots, reserved)
        own = [
            slot
            for slot in self._memory.own_slots(self._home.id)
            if slot.token not in reserved
        ]
        if not own and token is None:
            self._memory.note_all_tried(self._home.id)
            return
        if own and (token is None or len(own) >= OWN_SLOTS):
            if self._starts_elsewhere():
                if self._try_own(own[0]) or not self._camera_obeys:
                    self._memory.note_tried(self._at_fault)
                else:
                    self._memory.note_full(self._home.id, [slot.token for slot in own])
            return
        assert token is not None
        if not self._memory.witnesses(token, self._asked_in_settings):
            return  # nothing would prove that it is free
        if not self._starts_elsewhere():
            return
        result = self._drive_to(token, end_at_once=True)
        if result == "moved":
            self._memory.note_used(token)
        elif result == "nothing" and self._empty(token):
            self._free = token
        self._memory.note_tried(self._at_fault)

    def _empty(self, token: str) -> bool:
        """Does the slot move nothing while the camera does drive to presets?

        A preset that shows the view here moves nothing either, so it is asked at two
        views: where the witness leads, and beside it. The witness has to come back after
        each, for the camera may stop obeying at any moment. These moves are short; the
        camera is on its way home anyway."""
        witness = self._find_witness(token)
        if witness is None:
            return False
        for beside in (False, True):
            if beside and not self._step_aside():
                return False
            result = self._drive_to(token, end_at_once=True)
            if result == "moved":
                self._note_taken(token)
            if result != "nothing":
                return False
            if not beside and not self._step_aside():
                return False
            result = self._drive_to(witness)
            self._camera_obeys = result not in ("nothing", "refused")
            if result != "moved":
                return False
        self._proven_empty = True
        return True

    def _find_witness(self, token: str) -> str | None:
        results = []
        for witness in self._memory.witnesses(token, self._asked_in_settings):
            if not self._step_aside():
                return None  # it may stand there already
            results.append(self._drive_to(witness))
            if results[-1] == "moved":
                self._memory.camera_obeyed()
                return witness
        if results and all(result in ("nothing", "refused") for result in results):
            self._camera_obeys = False
        return None

    def _step_aside(self) -> bool:
        """A short turn, for the way back to be seen. At the end of the way of the motor
        it is the other direction."""
        driver = self._controller.rig.driver
        for direction in (1, -1):
            before = self._look_small()
            self.moved = True
            driver.pulse(pan=direction, duration_ms=driver.capabilities.max_pulse_ms)
            self._clock.sleep(STREAM_LATE_SEC)
            if not self._stands():
                return False
            if compare_pictures(before, self._look_small()) == "moved":
                return True
        return False

    def _note_taken(self, token: str) -> None:
        """It leads somewhere after all. Our own may just have been ignored once."""
        if token != self._memory.token(self._home.id):
            self._memory.note_used(token)

    def _starts_elsewhere(self) -> bool:
        self._locate_start()
        if not self._start_known:
            # Such a look takes long, so not every time.
            self._memory.note_tried(self._home.id)
        return self._began_elsewhere

    def _try_own(self, slot: OwnSlot) -> bool:
        """Is the slot of a former Home free again, because somebody deleted it? True:
        yes, or it is not ours any more, so another one may be looked for.

        As long as it leads anywhere it is not stored to, not even if it shows our view:
        that is only known away from Home, and on the way back somebody may store a view
        of their own there."""
        model = self._controller.runner.model
        limit = longest_drive_sec(model, self._view, None, slot.pose)
        result = self._drive_to(slot.token, limit=limit)
        if result == "moved":
            self.pose = self._located(of=(slot.pose, slot.picture))
            shown = self._slack_explains(self.pose, slot.pose)
            self._memory.note_shown(slot.home, shown)
            if not shown:
                where = self.pose or self._find()
                elsewhere = where is not None and self._clearly_off(where, slot.pose)
                if self._memory.missed(slot.home, elsewhere, self._home.id):
                    # Somebody's view, or one nobody recognizes any more. It stays.
                    self._memory.forget(slot.home)
                    self._memory.note_used(slot.token)
                    return True
        elif result == "nothing" and self._empty(slot.token):
            self._memory.forget(slot.home)
            self._free = slot.token
            return True
        else:
            self._memory.note_shown(slot.home, False)
        self._memory.keep_for_later(slot.home)
        return False

    # ----------------------------------------------------------------- keep
    def keep(self) -> bool:
        """At Home by the map: save the preset if that is due. False: the camera left
        Home, because a slot was not free after all."""
        token = self._free
        if token is None:
            return True
        at_home, picture = self._at_home(), self._look()
        pose = self.pose
        asked = ""
        if at_home:
            asked = self._drive_to(token, end_at_once=True)
            if asked == "moved":
                self._note_taken(token)
                return False
        assert self._start is not None
        case = SaveCase(
            at_home=at_home,
            listed=token in self._slots().values(),
            in_settings=token in self._presets.reserved_presets(),
            began_elsewhere=self._began_elsewhere
            and compare_pictures(self._start, small_grey(picture)) == "moved",
            proven_empty=self._proven_empty,
            at_home_it_did=asked,
        )
        if not may_save(case):
            return True
        assert pose is not None
        stored = self._presets.save_preset(PRESET_NAME, token)
        if not stored:
            self._memory.forget(self._home.id)
            self._memory.note_not_storing(token)
        else:
            self._memory.saved(self._home, stored, pose, picture)
            logger.info("Home preset saved")
        return True

    # ---------------------------------------------------------------- moves
    def _drive_to(
        self,
        token: str,
        *,
        arrived: Callable[[], bool] | None = None,
        end_at_once: bool = False,
        limit: float | None = None,
    ) -> str:
        """Ask for a preset and wait until the camera stands for ``REST_SEC``, or until
        ``arrived`` says so.

        ``moved``: it shows another view that lasts, or with ``end_at_once``, it was
        stopped as soon as anything moved. ``nothing``: accepted, and no picture was
        different. ``refused``. ``late``: ended, for it took too long. ``unclear``:
        anything else, for example something that passed the lens."""
        if end_at_once and not self._stands():
            return "unclear"  # it would take the last move for one of this preset
        start = before = now = self._look_small()
        limit = limit or self._longest
        if not self._presets.goto_preset(token, limit):
            return "refused"
        began = self._clock.now()
        moved, still = False, 0
        while still * LOOK_GAP_SEC < REST_SEC:
            self._clock.sleep(LOOK_GAP_SEC)
            now = self._look_small()
            if compare_pictures(before, now) == "still":
                still += 1
            else:
                before, still = now, 0
            moved = moved or compare_pictures(start, now) == "moved"
            late = still == 0 and self._clock.now() - began > limit
            if late or (moved and end_at_once):
                self.moved = True
                self._presets.stop()
                self._clock.sleep(STREAM_LATE_SEC)
                return "moved" if moved and end_at_once else "late"
            if moved and arrived is not None and still >= STILL_LOOKS and arrived():
                self.moved = True
                self._presets.preset_over()
                return "moved"
        self._presets.preset_over()
        end = compare_pictures(start, now)
        if end == "still" and not moved:
            return "nothing"
        self.moved = True
        return "moved" if end == "moved" else "unclear"

    def _from_the_other_side(self, token: str, landed: Pose) -> bool:
        """Drive to the preset once more, from beyond Home: the gear slack moves the end
        of a drive. An axis that was right keeps the side it came from."""
        driver, home = self._controller.rig.driver, self._home.pose
        off = {
            "pan": (home[0] - landed[0] + 180.0) % 360.0 - 180.0,
            "tilt": home[1] - landed[1],
        }
        self.moved, self.pose = True, None  # from here on the old one is wrong
        for axis, way in off.items():
            if abs(way) >= max(map(abs, off.values())) / 2:
                driver.pulse(
                    **{axis: 1 if way > 0 else -1},
                    duration_ms=driver.capabilities.max_pulse_ms,
                )
        self._clock.sleep(STREAM_LATE_SEC)
        if not self._stands() or self._drive_to(token) != "moved":
            return False
        self.pose = self._located()
        return True

    def _slack_explains(self, pose: Pose | None, view: Pose) -> bool:
        """It is off by no more than the gear slack measured for this camera, and would
        be there but for that."""
        if pose is None:
            return False
        slack = self._controller.runner.model.backlash_deg
        most = math.hypot(
            *(max(slack(f"{axis}+"), slack(f"{axis}-")) for axis in ("pan", "tilt"))
        )
        off = angle_between(pose[:2], view[:2])
        return off <= most + AGREE_DEG and self._is_at((*view[:2], pose[2]), view)

    def _stands(self) -> bool:
        before, still = self._look_small(), 0
        for _ in range(round(REST_SEC / LOOK_GAP_SEC)):
            self._clock.sleep(LOOK_GAP_SEC)
            now = self._look_small()
            still = still + 1 if compare_pictures(before, now) == "still" else 0
            before = now
            if still >= STILL_LOOKS:
                return True
        return False

    def _arrived(self) -> bool:
        """At Home, after small corrections if they are worth it."""
        home = self._home.pose
        for _ in range(CORRECTIONS):
            if self.pose is None:
                return False
            if not self._correct(self.pose, home):
                break
            self.moved = True
            self.pose = self._located(settle=True)
            if self.pose is None:
                return False
        return self.pose is not None and self._is_at(self.pose, home)

    def _correct(self, pose: Pose, home: Pose) -> bool:
        """Short pulses for each axis that is off by more than they can put right. At
        Home a shorter way than the gear slack or the shortest pulse gets worse as often
        as better. In a close-up the slack alone can miss Home, though: then everything
        counts that the shortest pulse brings nearer."""
        there = self._is_at(pose, home)
        model, driver = self._controller.runner.model, self._controller.rig.driver
        longest = driver.capabilities.max_pulse_ms
        width = 2 * math.degrees(
            math.atan(self._view.width / 2 / (self._view.focal_wide_px * pose[2]))
        )
        sent = False
        for axis, off in (("pan", home[0] - pose[0]), ("tilt", home[1] - pose[1])):
            if axis == "pan":
                off = (off + 180.0) % 360.0 - 180.0
            direction = 1 if off > 0 else -1
            fit = model.fit_for(axis, direction, zoom=pose[2])
            slack = model.backlash_deg(f"{axis}{'+' if direction > 0 else '-'}")
            shortest = fit.angle(fit.min_effective_ms)
            harmless = max(slack, shortest) if there else shortest / 2
            if abs(off) <= max(harmless, width * NOT_SEEN_SHARE):
                continue
            for duration in model.plan(axis, off, longest, zoom=pose[2]):
                driver.pulse(**{axis: direction}, duration_ms=duration)
                sent = True
        return sent

    # ---------------------------------------------------------------- looks
    def _look(self) -> np.ndarray:
        return self._controller.rig.frames.read().image

    def _look_small(self) -> np.ndarray:
        return small_grey(self._look())

    def _locate(
        self, frame: np.ndarray, of: tuple[Pose, Path] | None = None
    ) -> Pose | None:
        """Where the camera looks, if it shows the middle of Home, or of that view."""
        pose, picture = of or (self._home.pose, self._home.picture)
        found = locate_by_picture(self._view, pose, picture, frame)
        if found is None:
            return None
        return float(found["pan"]), float(found["tilt"]), float(found["zoom"])

    def _located(
        self, *, settle: bool = False, of: tuple[Pose, Path] | None = None
    ) -> Pose | None:
        """The same from two pictures that agree: one alone may be taken in passing."""
        if settle:
            self._clock.sleep(STREAM_LATE_SEC)
        before: Pose | None = None
        for look in range(LOOKS):
            if look:
                self._clock.sleep(SECOND_LOOK_SEC)
            now = self._locate(self._look(), of)
            if now is None and look:
                return None
            if now and before and self._agree(before, now):
                return now
            before = now
        return None

    @staticmethod
    def _agree(a: Pose, b: Pose) -> bool:
        near = angle_between(a[:2], b[:2]) <= AGREE_DEG
        return near and max(a[2], b[2]) <= min(a[2], b[2]) * AGREE_ZOOM

    def _clearly_off(self, pose: Pose, view: Pose | None = None) -> bool:
        home = view or self._home.pose
        quarter = self._view.width * CLEARLY_OFF_SHARE
        off = math.degrees(math.atan(quarter / (self._view.focal_wide_px * home[2])))
        zoomed = max(pose[2], home[2]) / min(pose[2], home[2])
        return angle_between(pose[:2], home[:2]) > off or zoomed > CLEARLY_OFF_ZOOM
