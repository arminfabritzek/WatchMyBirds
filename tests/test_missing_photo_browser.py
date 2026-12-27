"""What people see and hear when a photo cannot be loaded, in every engine."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from flask import Flask

from tests.browser_helpers import submit_login
from tests.test_photo_view_browser import (
    SPECIES_URL,
    VIEWPORTS,
    _seed_photos,
)
from tests.test_photo_view_browser import base_url as base_url
from tests.test_photo_view_browser import browser as browser
from tests.test_surface_routes_local_db import local_db_app as local_db_app
from tests.test_thumbnail_loading import (
    OPTIMIZED,
    THUMBS,
    _failing_page,
    _run_retries,
)

pytestmark = pytest.mark.browser

NOTICE = "photo could not be loaded"

# WCAG contrast of the placeholder's text, and how bright its background is.
LOOK = """async () => {
  // A copy: for a moment after a change Firefox still draws the previous image.
  const img = new Image();
  img.src = document.querySelector('.wm-tile__image').src;
  await img.decode();
  const svg = new DOMParser().parseFromString(
    decodeURIComponent(img.src.slice(img.src.indexOf(',') + 1)), 'image/svg+xml');
  const canvas = Object.assign(document.createElement('canvas'), {width: 1, height: 1});
  const context = canvas.getContext('2d', {willReadFrequently: true});
  const luminance = () => {
    const [r, g, b] = [...context.getImageData(0, 0, 1, 1).data].map(v => {
      v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
    });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  context.drawImage(img, 0, 0);
  const background = luminance();
  context.fillStyle = svg.querySelector('text').closest('[fill]').getAttribute('fill');
  context.fillRect(0, 0, 1, 1);
  const text = luminance();
  return {background, contrast:
    (Math.max(background, text) + 0.05) / (Math.min(background, text) + 0.05)};
}"""


def _assert_fits_theme(page: Any, theme: str) -> None:
    look = page.evaluate(LOOK)
    if theme == "dark":
        assert look["background"] < 0.1, look
    else:
        assert look["background"] > 0.7, look
    assert look["contrast"] >= 4.5, look


@pytest.mark.parametrize("viewport", ["desktop", "phone"])
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_missing_photo_fits_the_theme_and_is_announced(
    base_url: str, browser: Any, tmp_path: Path, viewport: str, theme: str
) -> None:
    _seed_photos(tmp_path / "output", 1)
    page, requests = _failing_page(browser, THUMBS, 1000, viewport)
    page.add_init_script(f"localStorage.setItem('wmb-theme', '{theme}')")
    page.goto(base_url + SPECIES_URL)
    image = page.locator(".wm-tile__image")
    bird = image.get_attribute("alt")
    assert bird
    _run_retries(page, requests, first=1, total=4)

    _assert_fits_theme(page, theme)
    name = re.compile(f"{re.escape(bird)}.*{NOTICE}")
    assert page.get_by_role("button", name=name).count() == 1

    # Changing the theme or the bird's name while the tile is missing.
    other = "light" if theme == "dark" else "dark"
    page.evaluate(f"document.documentElement.dataset.theme = '{other}'")
    _assert_fits_theme(page, other)
    image.evaluate("i => { i.alt = 'Magpie'; }")
    page.wait_for_function(
        "text => document.querySelector('.wm-tile__image').alt.endsWith(text)",
        arg=NOTICE,
    )
    assert page.get_by_role("button", name=re.compile(f"Magpie.*{NOTICE}")).count() == 1

    # Another photo in the same place takes the notice back.
    page.evaluate("setThumbView('full')")
    page.wait_for_function(
        "() => document.querySelector('.wm-tile__image').naturalWidth > 1000"
    )
    assert image.get_attribute("alt") == "Magpie"


@pytest.mark.parametrize("viewport", ["desktop", "phone"])
def test_a_label_on_the_link_does_not_hide_the_missing_photo(
    base_url: str, browser: Any, tmp_path: Path, viewport: str
) -> None:
    _seed_photos(tmp_path / "output", 1)
    page, requests = _failing_page(browser, THUMBS, 1000, viewport)
    page.goto(base_url + "/species")
    link = page.locator("a.wm-tile__button")
    label = link.get_attribute("aria-label")
    assert label
    _run_retries(page, requests, first=1, total=4)
    assert page.get_by_role("link", name=f"{label}, {NOTICE}", exact=True).count() == 1


@pytest.mark.parametrize("viewport", ["desktop", "phone"])
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_no_birds_preview_loads_again_after_an_error(
    local_db_app: Flask,
    base_url: str,
    browser: Any,
    tmp_path: Path,
    viewport: str,
    theme: str,
) -> None:
    _seed_photos(tmp_path / "output", 1)
    page = browser.new_page(viewport=VIEWPORTS[viewport])
    page.set_default_timeout(8000)
    page.add_init_script(f"localStorage.setItem('wmb-theme', '{theme}')")
    page.goto(base_url + "/login")
    submit_login(page)
    page.goto(base_url + "/species")
    requests: list[str] = []

    def handle(route: Any) -> None:
        requests.append(route.request.url)
        if len(requests) == 1:
            route.abort()
        else:
            route.continue_()

    page.route(f"**{OPTIMIZED}**", handle)
    ask = """() => { window.asked = window.wmConfirmFullImageNoBird([{
        filename: '20261014_100000_photo0.jpg',
        fullSrc: '/uploads/derivatives/optimized/2026-10-14/20261014_100000_photo0.webp',
    }]).then(answer => { window.answer = answer; }); }"""
    dialog = page.locator("#wm-no-bird-confirm")

    page.evaluate(ask)
    page.wait_for_function("() => window.answer === false")
    assert dialog.is_hidden()

    page.evaluate("window.answer = undefined")
    page.evaluate(ask)
    dialog.wait_for(state="visible")
    assert len(requests) == 2
    preview = dialog.locator("[data-no-bird-confirm-preview]")
    assert preview.evaluate("i => i.naturalWidth") == 1920
    dialog.get_by_role("button", name="Cancel").click()
    page.wait_for_function("() => window.answer === false")
