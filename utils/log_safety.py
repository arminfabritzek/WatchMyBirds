"""Twin of :func:`web.security.safe_log_value` for non-web modules.

Kept separate to avoid a ``utils -> web`` cyclic import.
"""

from __future__ import annotations

import re

_URL = re.compile(r"\b([A-Za-z][A-Za-z0-9+.\-]*)://(\S+)")
_SECRET = re.compile(r"[@?]|pass|pwd|token", re.IGNORECASE)


def safe_log_value(value: object, max_len: int = 200) -> str:
    """Neutralize CR/LF/tab so user-controlled data cannot forge log lines."""
    text = str(value)
    text = text.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
    text = "".join(c if (c.isprintable() or c == " ") else "?" for c in text)
    if len(text) > max_len:
        text = text[:max_len] + "...[truncated]"
    return text


def hide_camera_address(text: object, address: object = None) -> str:
    """Hide every URL in *text* that can carry a camera login.

    Cameras expect the login before the host, in the query or in the path, and
    passwords may contain ``@``, ``/`` or ``?``. Splitting such a URL can leave a
    piece of the password behind, so the whole rest after the scheme is hidden.
    Pass *address* for a known address, which also covers one with spaces.
    """
    result = str(text)
    known = str(address or "")
    if "://" in known and _SECRET.search(known):
        scheme = known.partition("://")[0]
        result = result.replace(known, f"{scheme}://[hidden]")
    return _URL.sub(
        lambda m: f"{m[1]}://[hidden]" if _SECRET.search(m[2]) else m[0], result
    )
