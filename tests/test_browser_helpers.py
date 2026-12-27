"""Browser tests share one launcher, and the GitHub job cannot skip them."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from tests import browser_helpers

TESTS = Path(__file__).parent
IMPORTED = re.compile(r"^from tests\.(\w+) import", re.MULTILINE)
MARK = "pytestmark = pytest.mark.browser"


def test_every_browser_test_is_marked_and_uses_the_shared_launcher() -> None:
    sources = {
        path.stem: path.read_text(encoding="utf-8")
        for path in sorted(TESTS.glob("test_*.py"))
        if path != Path(__file__)
    }
    # A file can also get its browser from a fixture of another browser test.
    marked = {name for name, source in sources.items() if MARK in source}
    provides_browser = marked | {"browser_helpers"}
    unmarked = [
        name
        for name, source in sources.items()
        if name not in marked and provides_browser & set(IMPORTED.findall(source))
    ]
    own_launcher = [name for name, src in sources.items() if "sync_playwright" in src]
    assert unmarked == [], "the GitHub browser job would not run these files"
    assert own_launcher == [], "start browsers with tests.browser_helpers.open_browser"


@pytest.mark.parametrize(
    ("required", "outcome"),
    [("", pytest.skip.Exception), ("1", pytest.fail.Exception)],
)
def test_missing_browser_skips_only_where_browsers_are_optional(
    monkeypatch: pytest.MonkeyPatch, required: str, outcome: type[BaseException]
) -> None:
    monkeypatch.setenv(browser_helpers.REQUIRED_ENV, required)
    # None makes the import fail as if Playwright were not installed.
    monkeypatch.setitem(sys.modules, "playwright", None)
    with pytest.raises(outcome), browser_helpers.open_browser():
        pass
