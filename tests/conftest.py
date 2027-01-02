"""Shared test isolation.

Several process-global caches survive between tests and leak one test's
paths into the next:

- ``config._CONFIG`` is loaded once, and ~17 modules bind the resulting
  dict at import time (``config = get_config()``). Rebinding
  ``config._CONFIG`` therefore does *not* reach them — they still hold
  the old dict. Because every module shares that one object, the fix is
  to replace its *contents* in place rather than the reference.
- ``utils.path_manager._instance`` caches OUTPUT_DIR on first use. The
  metadata burn-in path resolves originals through it rather than
  through the caller's path, so a stale instance makes one test read a
  previous test's tmp_path.
- The compute lease service is process-global and raises when a second
  ``init`` arrives with a different detection_manager.
- The visitor quiz answer budget counts per address in memory, so every
  local test visitor (127.0.0.1) would share one budget across the run.

Individual test modules may still reset these themselves; doing so is
harmless and stays compatible with the autouse fixture here.

The camera-map tests (``test_ptz_map*.py``) look at exact pictures: see
``pytest_runtest_setup`` below.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import tempfile
from typing import Any

import pytest

import config as config_module
from core import ptz_stop_keeper
from utils import path_manager
from utils.db import connection as db_connection

MAP_TESTS = "test_ptz_map"
# The package reads this once, at its first import, and would write its session
# logs next to its own files.
_MAP_HOME = tempfile.TemporaryDirectory(prefix="wmb-map-tests-")


def _exact_vision() -> Any:
    """The stand-in for picture matching that ``image-guided-ptz`` brings along,
    or None: no package, or one that is too old to have it."""
    if importlib.util.find_spec("image_guided_ptz") is None:
        return None
    os.environ.setdefault("IMAGE_GUIDED_PTZ_HOME", _MAP_HOME.name)
    try:
        return importlib.import_module("image_guided_ptz.testing")
    except ModuleNotFoundError as exc:
        if exc.name != "image_guided_ptz.testing":
            raise
        return None


def pytest_configure() -> None:
    if os.environ.get("PTZ_MAP_REQUIRED") == "1" and _exact_vision() is None:
        raise pytest.UsageError(
            "PTZ_MAP_REQUIRED=1, but image-guided-ptz with its module `testing` is "
            "not installed: the camera-map tests would be skipped or run otherwise"
        )


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    """Exact pictures for the camera-map tests, real matching where a test asks for it.

    Real matching gives slightly other numbers on every processor. What these tests
    ask is how the map, the drives and the patrol behave, so the simulator says where
    it looks (``PTZ_TEST_SEED`` chooses its chance). ``real_pictures`` marks the tests
    that are about pictures. This is a hook and not a fixture, because the shared
    maps of a file are built before any fixture of a single test.
    """
    is_map_test = item.path.name.startswith(MAP_TESTS)
    if not is_map_test and "image_guided_ptz.testing" not in sys.modules:
        return
    testing = _exact_vision()
    if testing is None:
        return
    wanted = is_map_test and item.get_closest_marker("real_pictures") is None
    if wanted and not testing.is_installed():
        testing.install()
    elif not wanted and testing.is_installed():
        testing.uninstall()
    testing.restart()


_ASKED_SEED = os.environ.get("PTZ_TEST_SEED")


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item: pytest.Item) -> None:
    """A series over many seeds proves nothing if something on the way to the test
    takes the seed away: every run is then the same one, and green."""
    if item.path.name.startswith(MAP_TESTS):
        # Set by whoever starts a series, in case it is lost before this file is read.
        asked = os.environ.get("PTZ_TEST_SEED_ASKED", _ASKED_SEED)
        seen = os.environ.get("PTZ_TEST_SEED")
        assert seen == asked, (
            f"asked for seed {asked}, but the test would run with {seen}"
        )


def reset_config_in_place() -> None:
    """Force a config reload that every already-imported module can see.

    Modules that did ``config = get_config()`` at import time hold a
    reference to the dict, not to ``config._CONFIG``. Mutating the shared
    dict in place is what makes a monkeypatched env var reach them.
    """
    current = config_module._CONFIG
    config_module._CONFIG = None
    fresh = config_module.get_config()

    if current is not None and current is not fresh:
        current.clear()
        current.update(fresh)
        config_module._CONFIG = current


@pytest.fixture(autouse=True)
def _count_ticker_figures_inline(monkeypatch: pytest.MonkeyPatch) -> None:
    """A background count could outlive the test's temporary database."""
    from web.services import ticker_stats_service

    monkeypatch.setattr(ticker_stats_service, "start_background", lambda work: work())


@pytest.fixture(autouse=True)
def _fresh_guest_answer_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """The visitor answer budget is in memory: one test's answers, not the run's."""
    from web.services import review_quiz_service

    monkeypatch.setattr(
        review_quiz_service,
        "guest_answer_limiter",
        review_quiz_service.GuestAnswerLimiter(),
    )


@pytest.fixture(autouse=True)
def _isolate_process_globals():
    """Drop cached singletons around every test."""
    path_manager._instance = None
    db_connection._schema_initialized_paths.clear()

    yield

    # A test's lost Stop must not be repeated into the next test.
    ptz_stop_keeper.reset_for_tests()

    path_manager._instance = None
    db_connection._schema_initialized_paths.clear()

    try:
        from web.services import compute_lease_service
    except ImportError:  # pragma: no cover - service is optional in some runs
        return
    compute_lease_service.reset_compute_lease_service_for_testing()
