"""Limits how many pages may hold a live connection or video at the same time."""

from __future__ import annotations

from threading import BoundedSemaphore

# Every visible page holds one connection, and each connection holds one server
# thread. main.py reserves this many threads on top of those for ordinary
# requests, so open pages can never block photos and pages. Background tabs give
# their place back, so eight covers a household with several screens in use, and
# the idle threads stay few enough for a Raspberry Pi. A page beyond that works
# normally, only without live updates, and asks again every minute.
MAX_LIVE_CONNECTIONS = 8

# The fallback video re-encodes every picture for each viewer, which costs far
# more than a live connection.
MAX_VIDEO_FEEDS = 2


class LiveConnections:
    """Places for one kind of stream. Each app owns one instance per kind."""

    def __init__(self, limit: int = MAX_LIVE_CONNECTIONS) -> None:
        self._places = BoundedSemaphore(limit)

    def try_open(self) -> bool:
        """Take a place without waiting. Every True needs one ``close()``."""
        return self._places.acquire(blocking=False)

    def close(self) -> None:
        self._places.release()
