"""Start Playwright browsers the same way in every browser test.

A test file that uses this module, directly or through another browser test,
sets ``pytestmark = pytest.mark.browser``. The GitHub job selects by that mark
(checked in ``test_browser_helpers.py``).
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, NoReturn
from urllib.parse import urlsplit

import pytest

# Set in the GitHub job that installs every browser: there a missing browser is
# a broken job. Everywhere else the tests may skip.
REQUIRED_ENV = "WMB_REQUIRE_BROWSERS"


def _unavailable(what: str) -> NoReturn:
    if os.environ.get(REQUIRED_ENV):
        pytest.fail(f"{what} is missing, but {REQUIRED_ENV} is set", pytrace=False)
    pytest.skip(f"{what} is unavailable")


@contextmanager
def open_browser(engine: str = "chromium") -> Iterator[Any]:
    """Launch ``engine`` and close it afterwards."""
    try:
        from playwright import sync_api as api
    except ImportError:
        _unavailable("Playwright")
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as data,
        api.sync_playwright() as playwright,
    ):
        # macOS 27 denies Firefox started from a terminal its usual data folder
        # (Mozilla bug 2060476). Other engines ignore these variables.
        env = {**os.environ, "MOZ_APP_DATA": data, "MOZ_LOCAL_APP_DATA": data}
        try:
            browser = getattr(playwright, engine).launch(env=env)
        except api.Error as error:
            if "Executable doesn't exist" in str(error) or "dependencies" in str(error):
                _unavailable(f"{engine} for Playwright")
            raise
        try:
            yield browser
        finally:
            browser.close()


def submit_login(page: Any) -> None:
    """Log in on the open login page and wait until the browser is logged in.

    A click does not wait for the answer. A page opened right after it can cancel
    the login before its cookie is stored (seen in WebKit).
    """
    page.get_by_label("Password").fill("test-password")
    page.get_by_role("button", name="Login", exact=True).click()
    page.wait_for_url(
        lambda url: not urlsplit(url).path.startswith("/login"), wait_until="commit"
    )
