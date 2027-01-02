"""Twin of :func:`web.security.safe_log_value` for non-web modules.

Kept separate to avoid a ``utils -> web`` cyclic import.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

_URL = re.compile(r"\b([A-Za-z][A-Za-z0-9+.\-]{0,30})://(\S+)")
# "user:password@host" without a scheme; the password may contain "@" and "/".
# Each step passes a word once: a pattern for the whole login takes seconds on a
# long text without spaces.
_WORD = re.compile(r"[^\s\"']+")
_HOST = re.compile(r"@[\w.\-\[][^,]*")
_NAME = re.compile(r"[^:/@]+")
_NAME_START = re.compile(r"(?<![\w/])[^:/@]")
_SECRET = re.compile(r"[@?]|pass|pwd|token", re.IGNORECASE)
_CAMERA_SCHEMES = frozenset({"rtsp", "rtsps", "rtspt", "rtmp", "rtmps", "onvif"})
# The station's own relay; without a login its address tells nothing.
_OWN_RELAY = re.compile(r"(?:127\.0\.0\.1|localhost|\[::1\])(?:[:/]|$)", re.IGNORECASE)

# By name, so that a setting added later is covered without a list to update.
_PRIVATE_KEY = re.compile(
    r"PASS|PWD|SECRET|TOKEN|CREDENTIAL|LOGIN|USER|AUTH|CHAT_?ID|KEY$"
    r"|LOCATION|LATITUDE|LONGITUDE|COORD|(?:^|_)(?:LAT|LON|LNG|GPS)$",
    re.IGNORECASE,
)
_ADDRESS_KEY = re.compile(r"SOURCE$|URL$|URI$|(?:^|_)STREAM$", re.IGNORECASE)


def safe_log_value(value: object, max_len: int = 200) -> str:
    """Neutralize CR/LF/tab so user-controlled data cannot forge log lines."""
    text = str(value)
    text = text.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
    text = "".join(c if (c.isprintable() or c == " ") else "?" for c in text)
    if len(text) > max_len:
        text = text[:max_len] + "...[truncated]"
    return text


def _may_hide_a_login(scheme: str, rest: str, *, camera: bool) -> bool:
    if _SECRET.search(rest):
        return True
    camera = camera or scheme.lower() in _CAMERA_SCHEMES
    return camera and not _OWN_RELAY.match(rest)


def _hide_login_at_host(match: re.Match[str]) -> str:
    word = match[0]
    at = word.rfind("@")
    while at >= 0 and not (host := _HOST.match(word, at)):
        at = word.rfind("@", 0, at)
    if at < 0:
        return word
    for name in _NAME.finditer(word, 0, at):
        if word[name.end()] != ":":
            continue
        if start := _NAME_START.search(word, name.start(), name.end()):
            return f"{word[: start.start()]}[hidden]{word[host.end() :]}"
    return word


def hide_camera_address(text: object, address: object = None) -> str:
    """Hide camera addresses in *text*, and every other URL that carries a login.

    Cameras expect the login before the host, in the query or in the path, where
    it can look like any other word. Splitting such a URL can leave a piece of the
    password behind, so the whole rest after the scheme is hidden. Pass *address*
    for a known camera address: it is hidden with any scheme and with spaces.
    """
    result = str(text)
    scheme, found, rest = str(address or "").partition("://")
    if found and _may_hide_a_login(scheme, rest, camera=True):
        result = result.replace(f"{scheme}://{rest}", f"{scheme}://[hidden]")
    result = _URL.sub(
        lambda m: (
            f"{m[1]}://[hidden]"
            if _may_hide_a_login(m[1], m[2], camera=False)
            else m[0]
        ),
        result,
    )
    return _WORD.sub(_hide_login_at_host, result)


def config_for_log(value: Any, key: str = "") -> Any:
    """Settings of any depth without logins, camera addresses and coordinates.

    Switches, numbers of other settings and empty values stay readable.
    """
    if value is None or value == "" or isinstance(value, bool):
        return value
    if _PRIVATE_KEY.search(key):
        return "***"
    if isinstance(value, Mapping):
        return {name: config_for_log(item, str(name)) for name, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [config_for_log(item, key) for item in value]
    if isinstance(value, str):
        return hide_camera_address(value, value if _ADDRESS_KEY.search(key) else None)
    return value
