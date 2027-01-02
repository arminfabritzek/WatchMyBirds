"""Give memory that is no longer used back to the system (glibc only).

Used memory of the process stays flat, but glibc keeps what was freed. Its limit
for buffers that go straight back to the system grows with the largest one freed,
so after the first full frame every picture and every model weight stays in the
heap. Measured on a detection run with the nightly tagger: 1465 MB resident with
glibc's own limit, 711 MB with a fixed one, and the same 370 MB in use.
"""

from __future__ import annotations

import ctypes
import sys

_M_MMAP_THRESHOLD = -3  # from malloc.h
# Frames, model inputs and model weights are larger, everyday objects smaller.
LARGE_BUFFER_BYTES = 1024 * 1024


def _glibc() -> ctypes.CDLL | None:
    if not sys.platform.startswith("linux"):
        return None
    libc = ctypes.CDLL(None)
    return libc if hasattr(libc, "mallopt") else None  # musl has none


def return_large_buffers() -> bool:
    """Hand large buffers back as soon as they are freed. Call once at the start.

    Returns False where the system has no such setting.
    """
    libc = _glibc()
    if libc is None:
        return False
    return bool(libc.mallopt(_M_MMAP_THRESHOLD, LARGE_BUFFER_BYTES))
