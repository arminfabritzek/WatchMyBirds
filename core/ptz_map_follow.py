"""Following a bird with the camera map: when it may start, and what it is told.

The package steers: it knows how far this camera turns per pulse, measures its zoom
in the picture and drives home by the map. WatchMyBirds only hands it the box of
the bird. Everything that decides whether to follow at all (the switch, the
confidence, which bird) stays in ``core/ptz_tracking_core.py``.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from core import ptz_owner
from core.ptz_map_drive import DriveRefused, MapDriver
from core.ptz_map_geometry import angle_between

logger = logging.getLogger(__name__)

# One frame alone is often a leaf. Starting takes seconds and the way home up to a
# minute, so the first box only counts together with a second one. Slow computers
# look at a picture every one to two seconds and miss some.
SIGHTINGS_TO_START = 2
SIGHTING_WINDOW_SEC = 5.0
# After a failed attempt birds are followed the usual way for a while. Wind and a
# lost connection pass quickly, darkness does not.
RETRY_SEC = 120.0
RETRY_DARK_SEC = 600.0
# The package gives a bird up this long after the last box, and gets no box while the
# camera moves. Two pulses take 2.3 s, coming to rest 1.5 s, and a slow computer needs
# up to 0.4 s for a picture every 2 s, of which it misses some: 2.3 + 1.5 + 2 * 2 + 0.4.
# With less it gives up during its own moves and shuttles between bird and home.
MIN_LOST_TIMEOUT_SEC = 8.2
# A branch taken for a bird never leaves. Five minutes are enough for photos of a
# bird, and then the rest of the garden and the patrol get the camera again. Runs that
# lose their bird as soon as the camera turns to it share one such budget: something
# that looks like a bird only from afar would send the camera out again and again.
MAX_FOLLOW_SEC = 300.0
# How long the spot is ignored after that. Twice the budget, so that the camera is free
# most of the time from the start; a real bird that stayed too long, or a feeder with
# one long guest, loses no more than this. It doubles each time the budget runs out
# again, up to an hour: a branch then costs a twelfth of the time, and whatever has
# changed at the spot is noticed within the hour, without a restart.
IGNORE_SEC = 600.0
MAX_IGNORE_SEC = 3600.0
# A spot that gave no trouble for as long as the longest pause starts afresh.
QUIET_SEC = 3600.0
# Seen empty for this long it does so at once. Frames that miss a branch come one by
# one, not for a minute. Only time between two looks counts, and slow computers take
# a look every one to two seconds and more under load; a longer gap is no look.
GONE_SEC = 60.0
LOOK_GAP_SEC = 5.0
# Box and position are each off by a degree or two, and a bird at a feeder hops.
SAME_SPOT_DEG = 5.0
# How long a way home waits until the position is found. Without it the package has to
# search the whole map; it takes up to 15 s on a NAS, for each of two pictures.
HOME_WAIT_SEC = 30.0
# The same in the first light: the last dark picture spoils one look.
LIGHT_WAIT_SEC = 90.0
# An infrared picture may be found on the map, but if the way fails twice there it is
# left until the morning.
NIGHT_TRIES = 2
# A picture without colour counts as night for so long at most: the camera may have been
# set to black and white.
INFRARED_MAX_SEC = 24 * 3600.0
# How a way home ends that nobody wants any more: the camera stays where it is.
LET_GO = "let_go"
# "stopped": somebody else took the camera, which is no failure.
GOOD_ENDS = ("home", "stopped")

FollowState = Literal["waiting", "tracking", "returning"]


@dataclass(frozen=True)
class FollowTuning:
    """The settings of bird following that mean the same to the package."""

    target_size: float  # wanted area of the bird's box as a share of the frame
    dead_zone: float  # offset from the centre that is left alone, share of the frame
    zoom_dead_zone_ln: float  # |ln(area / target_size)| that is left alone
    lost_timeout_sec: float

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> FollowTuning:
        target = float(config["follow_zoom_target_pct"])
        # The setting is a band of +/- area; the package wants one ratio for both
        # sides. 0.18 +/- 0.05 gives 0.28, the package's own default.
        band = min(float(config["follow_zoom_deadband_pct"]), target * 0.8)
        ratio = (math.log((target + band) / target) - math.log(1 - band / target)) / 2
        return cls(
            target_size=target,
            dead_zone=float(config["deadband"]),
            zoom_dead_zone_ln=max(0.05, ratio),
            lost_timeout_sec=max(
                MIN_LOST_TIMEOUT_SEC, float(config["lost_timeout_sec"])
            ),
        )


@dataclass(frozen=True)
class Sighting:
    box: tuple[float, float, float, float]  # pixels
    frame_shape: tuple[int, ...]
    received_monotonic: float  # when the picture arrived, not when it was analysed


Direction = tuple[float, float]


@dataclass
class Spot:
    """A direction that used up following time without showing a bird that leaves."""

    driver: MapDriver  # directions of another map mean something else
    directions: list[Direction]
    last_trouble: float
    wasted_sec: float = 0.0  # in runs that lost it as soon as the camera turned
    exhausted: int = 0  # how often in a row
    ignored_until: float = -math.inf
    empty_sec: float = 0.0  # seen without a bird since the last one
    looked_at: float | None = None  # the last look, if it was empty

    def near(self, directions: list[Direction]) -> bool:
        return any(
            angle_between(mine, other) <= SAME_SPOT_DEG
            for mine in self.directions
            for other in directions
        )


@dataclass
class WayHome:
    """The camera is to return to the home view of the map."""

    camera_id: int
    wanted: Callable[[], bool]
    # How it ended, and whether the camera was moved. "no_map": it was not tried.
    on_end: Callable[[str, bool], None]
    by_user: bool
    since: float
    started: bool = False
    # It waits for light, and is tried from this time on.
    not_before: float = -math.inf
    failed_at_night: int = 0  # tries, in the dark or by infrared light
    tried_again: bool = False  # and failed although there was light
    looked: bool = False  # since it is light

    @property
    def postponed(self) -> bool:
        return self.not_before > -math.inf


class MapInUse(Protocol):
    camera_id: int
    controller: Any
    driver: MapDriver


class MapFollow:
    """One per app; the map underneath may come, change and go."""

    def __init__(
        self,
        current: Callable[[], MapInUse | None],
        clock: Callable[[], float],
        setup_waits: Callable[[], bool] = lambda: False,
        map_is_coming: Callable[[], bool] = lambda: False,
        has_home: Callable[[int], bool] = lambda _camera_id: False,
        is_dark: Callable[[], bool] = lambda: False,
        is_infrared: Callable[[], bool] = lambda: False,
    ) -> None:
        self._current = current
        self._clock = clock
        # A map setup has the camera or needs it left where it is.
        self.setup_waits = setup_waits
        # No map is loaded, but one may be in a moment: the app or a new map starts.
        self._map_is_coming = map_is_coming
        # The user chose a Home on the map, also before that map is loaded.
        self.has_home = has_home
        self._is_dark = is_dark
        self._is_infrared = is_infrared
        self._way_home: WayHome | None = None
        self._lock = threading.Lock()
        self._sightings: list[float] = []
        self._starting = False
        self._not_before = -math.inf
        self._spots: list[Spot] = []
        # Asked again when the camera is taken: the switch or a guided test may have
        # changed since the bird was seen.
        self.allowed: Callable[[], bool] = lambda: True
        # Tells the owner of the switch how it ended: the outcome, and whether the
        # camera was moved at all.
        self.on_end: Callable[[str, bool], None] = lambda _outcome, _moved: None

    # ------------------------------------------------------------- reading
    @property
    def running(self) -> bool:
        current = self._current()
        return current is not None and current.driver.following_bird

    @property
    def returning(self) -> bool:
        current = self._current()
        return current is not None and current.driver.returning_from_bird

    # ----------------------------------------------------------- detection
    def bird_seen(
        self, camera_id: int, sighting: Sighting, config: dict[str, Any]
    ) -> FollowState | None:
        """Take one frame with a bird. Never blocks. None: not possible here and now,
        so the bird is to be followed the usual way."""
        current = self._current()
        usable = self._usable(current, camera_id)
        if usable and (driver := current.driver).following_bird:
            driver.see_bird(sighting)
            if driver.followed_sec >= MAX_FOLLOW_SEC and not driver.returning_from_bird:
                self._give_up(driver)
            return "returning" if driver.returning_from_bird else "tracking"
        if self.setup_waits():
            # Also without a map: the usual way would turn the camera as well.
            return "waiting"
        if not usable:
            return None
        way_home = self._way_home
        if way_home is not None and way_home.wanted() and not self.return_postponed:
            return "waiting"  # it ends first, as after following
        if self._clock() < self._not_before:
            return None
        user_sec = float(config["manual_view_sec"])
        if self._may_start(camera_id, driver, sighting, user_sec):
            decided = self._clock()

            def still_wanted() -> bool:
                quiet = max(user_sec, self._clock() - decided)
                idle = ptz_owner.idle_seconds(camera_id, ptz_owner.Owner.USER)
                return idle >= quiet and self.allowed() and not self.setup_waits()

            self._start(
                driver, sighting, FollowTuning.from_config(config), still_wanted
            )
        return "waiting"

    @staticmethod
    def _usable(current: MapInUse | None, camera_id: int) -> bool:
        return (
            current is not None
            and current.camera_id == camera_id
            # Package 0.2.1 can follow but cannot be told where the camera looks.
            and hasattr(current.controller, "expect_pose")
        )

    def worth_following(self, sightings: list[Sighting]) -> list[bool]:
        """Call once per frame with birds: which of them are not to be ignored.

        Without a position nobody can tell, so nothing is: that is so while the usual
        way follows a bird, and must not cost it that bird."""
        current = self._current()
        if current is None or not self._spots:
            return [True] * len(sightings)
        found = [current.driver.direction_of(sighting) for sighting in sightings]
        self._look(current.driver, [d for d in found if d is not None])
        now = self._clock()
        with self._lock:
            ignored = [spot for spot in self._spots if now < spot.ignored_until]
        return [
            direction is None or not any(spot.near([direction]) for spot in ignored)
            for direction in found
        ]

    def nearest(self, sightings: list[Sighting]) -> int | None:
        """The box nearest to the last one of the bird being followed, else None."""
        current = self._current()
        return None if current is None else current.driver.nearest_to_bird(sightings)

    def saw_nothing(self) -> None:
        """Call once per frame that was searched and shows no bird."""
        current = self._current()
        if current is not None and self._spots:
            self._look(current.driver, [])

    def _look(self, driver: MapDriver, birds: list[Direction]) -> None:
        now, kept = self._clock(), []
        with self._lock:
            for spot in self._spots:
                if spot.driver is not driver:
                    continue
                if spot.near(birds):
                    spot.empty_sec, spot.looked_at = 0.0, None
                elif not driver.shows(spot.directions):
                    spot.looked_at = None
                else:
                    before, spot.looked_at = spot.looked_at, now
                    if before is not None and now - before <= LOOK_GAP_SEC:
                        spot.empty_sec += now - before
                quiet_since = max(spot.last_trouble, spot.ignored_until)
                if spot.empty_sec < GONE_SEC and now - quiet_since < QUIET_SEC:
                    kept.append(spot)
            self._spots = kept

    def _give_up(self, driver: MapDriver) -> None:
        driver.stop_following()
        if driver.sent_home:  # else it is just ending by itself
            self._count(driver, driver.bird_directions(), MAX_FOLLOW_SEC)

    def _count(
        self, driver: MapDriver, directions: list[Direction], seconds: float
    ) -> None:
        """Following there took this long and showed no bird that leaves."""
        if not directions:
            return  # the position was never known; the next run may tell
        now = self._clock()
        with self._lock:
            known = (s for s in self._spots if s.driver is driver)
            spot = next((s for s in known if s.near(directions)), None)
            if spot is None:
                spot = Spot(driver, directions, now)
                self._spots.append(spot)
            spot.directions, spot.last_trouble = directions, now
            spot.empty_sec, spot.looked_at = 0.0, None
            spot.wasted_sec += seconds
            if spot.wasted_sec < MAX_FOLLOW_SEC:
                return
            pause = min(IGNORE_SEC * 2**spot.exhausted, MAX_IGNORE_SEC)
            spot.wasted_sec = 0.0
            spot.exhausted += 1
            spot.ignored_until = now + pause
        logger.info("Followed one spot for too long, ignored for %.0f s", pause)

    def _judge_run(self, driver: MapDriver) -> None:
        """The bird is lost. If it was still there after the camera had turned to it,
        it was one, and the spot is as good as any other."""
        directions = driver.bird_directions()
        if driver.sent_home or not directions:
            return
        if not driver.bird_stayed:
            self._count(driver, directions, driver.followed_sec)
            return
        with self._lock:
            self._spots = [s for s in self._spots if not s.near(directions)]

    def nothing_seen(self) -> None:
        current = self._current()
        if current is not None:
            current.driver.see_no_bird()

    def stop(self) -> None:
        """Following was switched off: end it, the camera drives home."""
        current = self._current()
        if current is not None:
            current.driver.stop_following()

    def let_go(self) -> None:
        """Somebody else needs the camera now: it stops where it is."""
        way_home = self._way_home
        if way_home is not None and not way_home.started:
            self._home_ended(way_home, "stopped", False)
        current = self._current()
        if current is not None:
            current.driver.drop_bird()
            current.driver.drop_return()

    # ------------------------------------------------------------ way home
    def can_go_home(self, camera_id: int) -> bool:
        """The map leads home here, or one that is being loaded may."""
        coming = self._map_is_coming()  # asked first: it may just have come
        current = self._current()
        if current is None:
            return coming
        return self._usable(current, camera_id)

    def waits_zoomed_in(self) -> bool:
        """The camera rests at a waiting place that is a close-up."""
        current = self._current()
        return current is not None and current.driver.zoomed_in_waiting

    @property
    def return_postponed(self) -> bool:
        """The way to the waiting place waits for light."""
        way_home = self._way_home
        return way_home is not None and way_home.postponed

    def waits_for_light(self, camera_id: int) -> bool:
        """A way home that fails now would only wait: it is night, and there is a
        Home on the map to bring the camera to in the morning."""
        return self.has_home(camera_id) and (self._is_dark() or self._is_infrared())

    def _is_night(self, way_home: WayHome) -> bool:
        if self._is_dark():
            return True
        waited = self._clock() - way_home.since if way_home.postponed else 0.0
        return waited < INFRARED_MAX_SEC and self._is_infrared()

    def go_home(
        self,
        camera_id: int,
        wanted: Callable[[], bool],
        on_end: Callable[[str, bool], None],
        *,
        by_user: bool = False,
    ) -> None:
        """Bring the camera to the home view of the map. Never blocks; ``on_end`` may
        be called at once, for it does not move a camera that is there already."""
        self._way_home = WayHome(camera_id, wanted, on_end, by_user, self._clock())
        self.tick()

    def tick(self) -> None:
        """Start the way home as soon as it is known where the camera looks. Called
        about once per second by the watcher of the map."""
        way_home = self._way_home
        if way_home is None or way_home.started:
            return
        if not self._home_wanted(way_home):
            self._home_ended(way_home, "stopped", False)
            return
        coming = self._map_is_coming()
        current = self._current()
        if current is None and coming:
            return
        if current is None or not self._usable(current, way_home.camera_id):
            self._home_ended(way_home, "no_map", False)
            return
        driver = current.driver
        if driver.patrolling and not way_home.by_user:
            self._home_ended(way_home, "patrol", False)
            return
        if self._is_home(current, way_home.by_user):
            self._home_ended(way_home, "home", False)
            return
        if way_home.postponed and not self.has_home(way_home.camera_id):
            self._home_ended(way_home, LET_GO, False)  # choosing moves nothing
            return
        # An infrared picture may still be found on the map; then it is as by day.
        may_try = driver.located and way_home.failed_at_night < NIGHT_TRIES
        night = self._is_night(way_home) and (self._is_dark() or not may_try)
        if night and self._wait_for_light(way_home, LIGHT_WAIT_SEC):
            way_home.looked = way_home.tried_again = False
            return
        if self._clock() < way_home.not_before:
            # In the first light it is looked where the camera stands: it may be there.
            if not way_home.looked:
                way_home.looked = True
                driver.look_again()
            return
        waited = self._clock() - way_home.since
        if driver.being_located and not way_home.by_user and waited < HOME_WAIT_SEC:
            return
        with self._lock:
            if self._starting or way_home.started:
                return
            self._starting = way_home.started = True

        def begin() -> None:
            driver.return_home(
                lambda: self._home_wanted(way_home),
                lambda outcome, moved: self._home_ended(way_home, outcome, moved),
                by_user=way_home.by_user,
            )

        self._launch(begin, lambda: self._home_ended(way_home, "stopped", False))

    @staticmethod
    def _is_home(current: MapInUse, by_user: bool) -> bool:
        waits = current.driver.waits(or_missed=not by_user)
        if waits is not None:
            return waits
        try:
            home = current.controller.runner.home_view()
        except Exception:  # noqa: BLE001 - the drive will tell what is wrong
            return False
        return current.driver.stands_at((*home.wide_pose, home.zoom))

    def _home_wanted(self, way_home: WayHome) -> bool:
        if not way_home.wanted():
            return False
        if way_home.by_user:
            return True
        # A Stop or a move of the user since then, or a setup.
        idle = ptz_owner.idle_seconds(way_home.camera_id, ptz_owner.Owner.USER)
        return idle >= self._clock() - way_home.since and not self.setup_waits()

    def _wait_for_light(self, way_home: WayHome, seconds: float) -> bool:
        """The preset would leave the camera there for good: nothing brings it to the
        waiting place in the morning."""
        if not self.has_home(way_home.camera_id):
            return False
        if not self._home_wanted(way_home):
            return False
        now = self._clock()
        if not way_home.postponed:
            way_home.by_user = False  # a Stop or a move of the user ends it now
            way_home.since = now
        way_home.not_before = max(way_home.not_before, now + seconds)
        way_home.started = False
        return True

    def _home_ended(self, way_home: WayHome, outcome: str, moved: bool) -> None:
        if outcome not in ("home", "patrol", "stopped", "no_map", LET_GO):
            night = self._is_night(way_home)
            way_home.failed_at_night += night
            # The first try at dawn may fail for want of light as well, and the package
            # may want more light than this app: once more, not for ever.
            again = way_home.postponed or outcome == "dark"
            again = again and not way_home.tried_again
            if (night or again) and self._wait_for_light(way_home, RETRY_DARK_SEC):
                way_home.tried_again = not night
                return
            if way_home.postponed and not self.has_home(way_home.camera_id):
                outcome = LET_GO
        with self._lock:
            if self._way_home is way_home:
                self._way_home = None
        if (
            outcome not in ("home", LET_GO)
            and moved
            and not self._home_wanted(way_home)
        ):
            # Whatever else went wrong: after a Stop no preset may follow at once.
            outcome = "stopped"
        way_home.on_end(outcome, moved)

    # --------------------------------------------------------------- start
    def _may_start(
        self, camera_id: int, driver: MapDriver, sighting: Sighting, user_sec: float
    ) -> bool:
        if driver.active and not driver.patrolling:
            return False
        # Whoever just moved the camera is still looking at something.
        if ptz_owner.idle_seconds(camera_id, ptz_owner.Owner.USER) < user_sec:
            return False
        if not driver.taken_at_rest(sighting):
            return False
        now = self._clock()
        with self._lock:
            if self._starting:
                return False
            recent = [t for t in self._sightings if now - t <= SIGHTING_WINDOW_SEC]
            self._sightings = [*recent, now]
            if len(self._sightings) < SIGHTINGS_TO_START:
                return False
            self._sightings = []
            self._starting = True
            return True

    def _start(
        self,
        driver: MapDriver,
        sighting: Sighting,
        tuning: FollowTuning,
        still_wanted: Callable[[], bool],
    ) -> None:
        self._launch(
            lambda: driver.follow_bird(sighting, tuning, self._ended, still_wanted)
        )

    def _launch(
        self, begin: Callable[[], Any], refused: Callable[[], None] = lambda: None
    ) -> None:
        def start() -> None:
            # Taking the camera from a patrol waits for its running pulse; the
            # detector must not.
            try:
                begin()
            except DriveRefused as exc:
                logger.info("Not started on the map: %s", exc)
                refused()
            finally:
                with self._lock:
                    self._starting = False

        threading.Thread(target=start, name="ptz-map-follow", daemon=True).start()

    def _ended(self, outcome: str, moved: bool) -> None:
        current = self._current()
        if outcome == "home" and current is not None:
            self._judge_run(current.driver)
        if outcome not in GOOD_ENDS:
            pause = RETRY_DARK_SEC if outcome == "dark" else RETRY_SEC
            self._not_before = self._clock() + pause
            logger.warning(
                "Following on the map ended: %s. Usual following for %.0f s",
                outcome,
                pause,
            )
        self.on_end(outcome, moved)
