"""Regression coverage for gallery navigation and the shared photo viewer."""

from pathlib import Path

import pytest
from flask import Flask

from config import get_config
from tests.test_favorites_only_filter import local_db_app as local_db_app
from tests.test_favorites_page import photo
from tests.test_nav_feedback_browser import station
from utils.path_manager import PathManager

pytestmark = pytest.mark.browser


@pytest.mark.parametrize(
    ("width", "theme", "accent"),
    [
        (390, "dark", "#6fe6ba"),
        (820, "light", "#006650"),
        (1024, "dark", "#6fe6ba"),
        (1440, "light", "#006650"),
    ],
)
def test_gallery_navigation_and_accent(
    local_db_app: Flask, width: int, theme: str, accent: str
) -> None:
    paths = PathManager(str(get_config()["OUTPUT_DIR"]))
    sample = Path(__file__).parents[1] / "assets/review_species/Parus_major.webp"
    for day in ("20260102", "20260202"):
        photo("Parus_major", day)
        dest = paths.get_derivative_path(f"{day}_120000_Parus_major.jpg", "optimized")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(sample.read_bytes())
    with station(local_db_app, width=width, touch=width < 1024, theme=theme) as (
        page,
        base,
        _,
        _delay,
    ):
        page.set_default_timeout(6000)
        page.goto(base + "/gallery")
        assert (
            page.evaluate(
                'getComputedStyle(document.documentElement).getPropertyValue("--action").trim()'
            )
            == accent
        )
        assert not page.locator('link[href*="bootstrap"]').count()
        tabs = page.locator(".phone-tabs")
        assert tabs.is_visible() == (width < 1024)
        if width < 1024:
            page.locator("#moreTabs").tap()
            page.locator("#appBarNav.open").wait_for()
            page.keyboard.press("Escape")
            assert page.locator("#moreTabs").get_attribute("aria-expanded") == "false"
        page.locator(".archive-section h2 button").click()
        page.locator("dialog[open] #archive-date").wait_for()
        page.keyboard.press("Escape")
        page.locator('[data-direction="older"]').click()
        page.locator('[data-month="2026-01"]').wait_for()
        assert page.locator(".archive-section").count() == 2
        assert page.url == base + "/gallery"
        if width < 1024:
            tabs.locator('a[href="/favorites"]').tap()
        else:
            page.locator('#appBarNav a[href="/favorites"]').click()
        page.locator("#favorites-grid .wm-tile__button").first.click()
        modal = page.locator(".gallery-modal.show")
        modal.locator(".photo-position").wait_for()
        assert modal.locator(".photo-position").inner_text() == "1 / 2"
        modal.locator('button[data-view-mode="full"]').click()
        page.wait_for_selector(
            ".gallery-modal.show .wm-image-viewer:not(.wm-image-viewer--zoomed)"
        )
        stage = modal.locator(".photo-snap")
        assert (
            stage.evaluate("node=>getComputedStyle(node).scrollSnapType")
            == "x mandatory"
        )
        stage.evaluate("node=>node.scrollLeft=node.scrollWidth")
        page.locator(".gallery-modal.show .photo-position", has_text="2 / 2").wait_for()
        page.keyboard.press("ArrowLeft")
        page.locator(".gallery-modal.show .photo-position", has_text="1 / 2").wait_for()
