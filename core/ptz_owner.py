"""Who may move a camera: one long job at a time, and the user always wins.

Two kinds of movers exist. A *command* is one bounded move (an arrow press, a
preset, one following correction). A *lease* covers a longer job made of many
moves (click-to-aim, a drive on the camera map, a patrol, the guided probe).

- A stronger or equally strong user action takes a lease away; setup is only
  ended by its own stop.
- Handing over waits until the motor is known to stand still, not until the old
  job has finished thinking: a revoked lease cannot start another move.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from enum import IntEnum

logger = logging.getLogger(__name__)

# Longest single move is 2 s plus slow camera replies; beyond that the camera
# does not answer and the caller must hear so instead of hanging.
HANDOVER_TIMEOUT_SEC = 10.0


class Owner(IntEnum):
    """Stronger owners have higher numbers."""

    PATROL = 1
    FOLLOW = 2
    USER = 3
    SETUP = 4


class LeaseRefused(RuntimeError):
    """Something stronger has the camera, or it does not answer."""


class LeaseRevoked(RuntimeError):
    """This job no longer has the camera; it must end without moving again."""


class Lease:
    def __init__(
        self,
        camera: _Camera,
        owner: Owner,
        reason: str,
        on_revoke: Callable[[], None] | None,
        on_stop: Callable[[], None] | None = None,
    ) -> None:
        self._camera = camera
        self.owner = owner
        self.reason = reason
        self._on_revoke = on_revoke
        self._on_stop = on_stop
        self._revoked = threading.Event()

    @property
    def revoked(self) -> bool:
        return self._revoked.is_set()

    def check(self) -> None:
        if self.revoked:
            raise LeaseRevoked(f"{self.reason}: the camera was taken over")

    def wait(self, seconds: float) -> bool:
        """Sleep, but wake up at once when the lease is revoked (then True)."""
        return self._revoked.wait(max(0.0, seconds))

    @property
    def moving(self) -> bool:
        """One of this job's moves has no confirmed stop yet."""
        return self._camera.is_moving(self)

    def begin_motion(self) -> None:
        self._camera.begin_motion(self)

    def end_motion(self) -> None:
        self._camera.end_motion(self)

    @contextmanager
    def acting(self) -> Iterator[None]:
        """Commands issued inside this block, in this thread, belong to the lease."""
        token = _actor.set(self)
        try:
            yield
        finally:
            _actor.reset(token)

    def release(self) -> None:
        self._camera.release(self)

    def _revoke(self) -> None:
        self._revoked.set()


_Actor = Lease | Owner

# Request threads and other callers without a context act for the user.
_actor: ContextVar[_Actor] = ContextVar("ptz_actor", default=Owner.USER)


class _Camera:
    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._holder: Lease | None = None
        self._moving: _Actor | None = None
        self._moves = 0
        self._used: dict[Owner, float] = {}

    def _note_use(self, actor: _Actor) -> None:
        owner = actor.owner if isinstance(actor, Lease) else actor
        self._used[owner] = time.monotonic()

    def idle_seconds(self, owner: Owner) -> float:
        with self._changed:
            if self._holder is not None and self._holder.owner == owner:
                return 0.0
            used = self._used.get(owner)
        return math.inf if used is None else time.monotonic() - used

    def _wait_for_standstill(self, actor: _Actor, deadline: float) -> None:
        """Holds the condition. Returns when nobody else's move is under way."""
        while self._moves and self._moving is not actor:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LeaseRefused("The camera has not confirmed its last stop")
            self._changed.wait(remaining)
            if isinstance(actor, Lease):
                actor.check()

    def _take_from_holder(self, owner: Owner) -> Lease | None:
        holder = self._holder
        if holder is None:
            return None
        same_and_newer = holder.owner == owner == Owner.USER
        if holder.owner == Owner.SETUP or (
            owner <= holder.owner and not same_and_newer
        ):
            raise LeaseRefused(f"{holder.reason} is using the camera")
        holder._revoke()
        self._holder = None
        self._changed.notify_all()
        return holder

    def acquire(
        self,
        owner: Owner,
        reason: str,
        on_revoke: Callable[[], None] | None,
        on_stop: Callable[[], None] | None = None,
    ) -> Lease:
        lease = Lease(self, owner, reason, on_revoke, on_stop)
        with self._changed:
            previous = self._take_from_holder(owner)
            self._holder = lease
            self._note_use(lease)
        _tell(previous)
        try:
            with self._changed:
                self._wait_for_standstill(
                    lease, time.monotonic() + HANDOVER_TIMEOUT_SEC
                )
                lease.check()
        except BaseException:
            self.release(lease)
            raise
        return lease

    def release(self, lease: Lease) -> None:
        with self._changed:
            lease._revoke()
            self._note_use(lease)
            if self._holder is lease:
                self._holder = None
            self._changed.notify_all()

    def begin_motion(self, actor: _Actor) -> None:
        deadline = time.monotonic() + HANDOVER_TIMEOUT_SEC
        while True:
            with self._changed:
                previous = None
                if isinstance(actor, Lease):
                    actor.check()
                else:
                    previous = self._take_from_holder(actor)
                if previous is None:
                    self._wait_for_standstill(actor, deadline)
                    if isinstance(actor, Lease) or self._holder is None:
                        self._moving = actor
                        self._moves += 1
                        self._note_use(actor)
                        return
            # Outside the lock: the old job's own cleanup may need the camera.
            _tell(previous)

    def end_motion(self, actor: _Actor) -> None:
        with self._changed:
            if self._moving is actor and self._moves:
                self._moves -= 1
                if not self._moves:
                    self._moving = None
                self._changed.notify_all()

    def is_moving(self, actor: _Actor) -> bool:
        with self._changed:
            return bool(self._moves) and self._moving is actor

    def revoke_for_stop(self) -> None:
        with self._changed:
            self._note_use(Owner.USER)
            holder = self._holder
            if holder is None:
                return
            if holder.owner != Owner.SETUP:
                holder._revoke()
                self._holder = None
                self._changed.notify_all()
        if holder.owner != Owner.SETUP:
            _tell(holder)
        elif holder._on_stop is not None:
            holder._on_stop()

    def confirm_standstill(self) -> None:
        """A Stop was accepted: a revoked job's lost move no longer blocks."""
        with self._changed:
            if isinstance(self._moving, Lease) and self._moving.revoked:
                self._moving = None
                self._moves = 0
                self._changed.notify_all()

    def holder(self) -> Lease | None:
        with self._changed:
            return self._holder


def _tell(lease: Lease | None) -> None:
    if lease is None:
        return
    logger.info("PTZ lease revoked: %s", lease.reason)
    if lease._on_revoke is not None:
        try:
            lease._on_revoke()
        except Exception:  # noqa: BLE001 - the new owner must still get the camera
            logger.exception("PTZ lease cleanup failed: %s", lease.reason)


_cameras: dict[int, _Camera] = {}
_cameras_lock = threading.Lock()


def _camera(camera_id: int) -> _Camera:
    with _cameras_lock:
        return _cameras.setdefault(int(camera_id), _Camera())


def acquire(
    camera_id: int,
    owner: Owner,
    reason: str,
    *,
    on_revoke: Callable[[], None] | None = None,
    on_stop: Callable[[], None] | None = None,
) -> Lease:
    """Take the camera for a longer job; raises ``LeaseRefused``.

    ``on_revoke`` runs in the thread of whoever takes the camera away and must
    be quick; it does not run on a normal release. ``on_stop`` tells a setup, which
    keeps the camera, that the user pressed Stop; it must be quick as well.
    """
    return _camera(camera_id).acquire(owner, reason, on_revoke, on_stop)


@contextmanager
def acting_as(owner: Owner) -> Iterator[None]:
    token = _actor.set(owner)
    try:
        yield
    finally:
        _actor.reset(token)


def acts_by_itself() -> bool:
    """The current actor is the app following a bird, not somebody at a button."""
    return _actor.get() in (Owner.FOLLOW, Owner.PATROL)


@contextmanager
def motion(camera_id: int) -> Iterator[None]:
    """One bounded move of the current actor, including its stop."""
    actor = _actor.get()
    camera = _camera(camera_id)
    camera.begin_motion(actor)
    try:
        yield
    finally:
        camera.end_motion(actor)


def prepare_stop(camera_id: int, *, release: bool = False) -> bool:
    """Before a Stop is sent. False: this Stop belongs to a job that lost its turn.

    ``release`` says that an arrow was let go. During a setup the arrow moved
    nothing, so its end stops nothing. Every other Stop is meant.

    A Stop of the user ends every job except setup, which hears of it and decides
    itself; the motor stops in any case.
    """
    actor = _actor.get()
    camera = _camera(camera_id)
    if isinstance(actor, Lease):
        # Its moves carry their own stop; a late one would cut the new owner's.
        return not actor.revoked
    if actor == Owner.USER:
        holder = camera.holder()
        if release and holder is not None and holder.owner == Owner.SETUP:
            return False
        camera.revoke_for_stop()
        return True
    return camera.holder() is None


def confirm_standstill(camera_id: int) -> None:
    _camera(camera_id).confirm_standstill()


def holder(camera_id: int) -> Lease | None:
    return _camera(camera_id).holder()


def idle_seconds(camera_id: int, owner: Owner) -> float:
    """How long ago that owner last had the camera; infinite if never."""
    return _camera(camera_id).idle_seconds(owner)


def reset_for_tests() -> None:
    with _cameras_lock:
        _cameras.clear()
