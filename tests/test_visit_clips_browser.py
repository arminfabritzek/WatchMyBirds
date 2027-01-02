"""Playing a clip from the gallery in a real browser, by mouse and by touch."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from flask import Flask
from PIL import Image

from tests.test_favorites_only_filter import local_db_app as local_db_app
from tests.test_favorites_page import photo
from tests.test_favorites_page_browser import sign_in
from tests.test_nav_feedback_browser import station
from tests.test_visit_clips_web import add_clip
from utils.db.connection import closing_connection
from utils.path_manager import get_path_manager

pytestmark = pytest.mark.browser

DAY_PAGE = "/gallery/2026-01-01"


@pytest.fixture(scope="module")
def video(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    """VP9, because the test browser has no H.264."""
    path = tmp_path_factory.mktemp("video") / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=640x360:r=10:d=15"]
        + ["-c:v", "libvpx-vp9", "-g", "20", "-pix_fmt", "yuv420p"]
        + ["-deadline", "realtime", "-movflags", "+faststart", str(path)],
        check=True,
    )
    return path.read_bytes()


@pytest.fixture
def visit(local_db_app: Flask, video: bytes) -> dict[str, int]:
    """One bird with a clip and an older one without, on the same day."""
    first = photo("Turdus_merula", "20260101")
    with_clip = photo("Parus_major", "20260101")
    paths = get_path_manager()
    with closing_connection() as conn:
        for name, thumb in conn.execute(
            "SELECT image_filename, thumbnail_path FROM detections"
        ).fetchall():
            for path, size in (
                (paths.get_original_path(name), (1280, 720)),
                (paths.get_derivative_path(name, "optimized"), (1280, 720)),
                (paths.get_derivative_path(thumb, "thumb"), (320, 320)),
            ):
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", size, (92, 132, 96)).save(path)
    clip_id, _ = add_clip([with_clip], video=video)
    return {"plain": first, "bird": with_clip, "clip": clip_id}


def tile(page: Any, detection: int) -> Any:
    return page.locator(f'[data-observation-card][data-detection-id="{detection}"]')


def wait_until(page: Any, expression: str) -> None:
    """Poll from outside; the page's security policy forbids eval."""
    for _ in range(80):
        if media(page, f"v && ({expression})"):
            return
        page.wait_for_timeout(100)
    raise AssertionError(expression)


def press(page: Any, locator: Any, touch: bool) -> None:
    (locator.tap if touch else locator.click)()


def media(page: Any, expression: str) -> Any:
    return page.evaluate(
        f"(() => {{ const v = document.querySelector('.wm-clip-player video');"
        f" return {expression}; }})()"
    )


@pytest.mark.parametrize(
    ("width", "touch", "theme"),
    [(1440, False, "light"), (1440, False, "dark"), (390, True, "light")]
    + [(360, True, "dark")],
)
def test_one_press_on_the_photo_plays_the_clip(
    local_db_app: Flask, visit: dict[str, int], width: int, touch: bool, theme: str
) -> None:
    with station(local_db_app, width=width, touch=touch, theme=theme) as opened:
        page, base, *_ = opened
        page.set_default_timeout(8000)
        requested: list[str] = []
        page.on("request", lambda request: requested.append(request.url))
        sign_in(page, base)
        page.goto(base + DAY_PAGE)
        card = tile(page, visit["bird"])
        assert card.locator(".wm-tile__clip").inner_text().endswith("0:15")
        assert tile(page, visit["plain"]).locator(".wm-tile__clip").count() == 0
        assert page.evaluate(
            "document.documentElement.scrollWidth <= window.innerWidth"
        )
        if not touch:
            card.hover()
        button = card.locator('.wm-toolbox [data-action="play-clip"]')
        toolbox = card.locator(".wm-toolbox").bounding_box()
        box = card.bounding_box()
        assert toolbox["x"] >= box["x"] - 1
        assert toolbox["x"] + toolbox["width"] <= box["x"] + box["width"] + 1
        assert not any("/uploads/clips/" in url for url in requested)

        press(page, button, touch)
        page.locator(".gallery-modal.show .wm-clip-player video").wait_for()
        wait_until(page, "v.currentTime > 0.2")
        assert media(page, "v.controls && v.playsInline")

        # The player covers the photo and its boxes exactly.
        player = page.locator(".gallery-modal.show .wm-clip-player").bounding_box()
        viewer = page.locator(".gallery-modal.show .wm-image-viewer").bounding_box()
        assert player == viewer and player["width"] <= width
        rail = page.locator(".gallery-modal.show .wm-bird-editor").bounding_box()
        assert rail["y"] + rail["height"] <= 901

        toggle = page.locator(
            '.gallery-modal.show .wm-bird-editor [data-action="play-clip"]'
        )
        assert toggle.inner_text() == "Show photo"
        assert toggle.get_attribute("aria-pressed") == "true"
        press(page, toggle, touch)
        assert page.locator(".wm-clip-player").count() == 0
        assert "Play clip" in toggle.inner_text()
        assert page.locator(".gallery-modal.show").count() == 1


def test_keys_clicks_and_closing_during_playback(
    local_db_app: Flask, visit: dict[str, int]
) -> None:
    with station(local_db_app, width=1440, touch=False, theme="light") as opened:
        page, base, *_ = opened
        page.set_default_timeout(8000)
        sign_in(page, base)
        page.goto(base + DAY_PAGE)
        card = tile(page, visit["bird"])
        card.hover()
        card.locator('.wm-toolbox [data-action="play-clip"]').click()
        wait_until(page, "v.currentTime > 0.1")
        media(page, "v.pause()")
        shown = page.locator(".gallery-modal.show").get_attribute("id")

        media(page, "v.currentTime = 4")
        page.keyboard.press("ArrowRight")
        wait_until(page, "!v.seeking")
        assert media(page, "v.currentTime") == pytest.approx(9, abs=0.3)
        page.keyboard.press("ArrowLeft")
        assert media(page, "v.currentTime") == pytest.approx(4, abs=0.3)
        assert page.locator(".gallery-modal.show").get_attribute("id") == shown

        page.locator(".gallery-modal.show .wm-clip-player video").click(
            position={"x": 200, "y": 60}
        )
        page.wait_for_timeout(300)
        assert page.locator(".gallery-modal.show").get_attribute("id") == shown

        page.locator('.gallery-modal.show [data-action="set-smart-zoom"]').first.click()
        assert page.locator(".wm-clip-player").count() == 0

        page.locator(
            '.gallery-modal.show .wm-bird-editor [data-action="play-clip"]'
        ).click()
        page.locator(".gallery-modal.show .wm-clip-player video").wait_for()
        page.keyboard.press("Escape")
        page.locator(".gallery-modal.show").wait_for(state="detached")
        assert page.locator(".wm-clip-player").count() == 0


def test_deleting_the_clip_keeps_the_photo(
    local_db_app: Flask, visit: dict[str, int]
) -> None:
    with station(local_db_app, width=1440, touch=False, theme="light") as opened:
        page, base, *_ = opened
        page.set_default_timeout(8000)
        sign_in(page, base)
        page.goto(base + DAY_PAGE)
        page.on("dialog", lambda dialog: dialog.accept())
        tile(page, visit["bird"]).hover()
        tile(page, visit["bird"]).locator(
            '.wm-toolbox [data-action="play-clip"]'
        ).click()
        page.locator(".gallery-modal.show .wm-clip-player video").wait_for()
        page.locator('.gallery-modal.show [data-editor-action="menu"]').click()
        assert page.locator(".wm-clip-player").count() == 1
        page.locator('.gallery-modal.show [data-action="delete-clip"]').click()
        page.locator('[data-action="play-clip"]').first.wait_for(state="detached")
        assert page.locator(".wm-clip-player, .wm-tile__clip").count() == 0
        assert page.locator(".gallery-modal.show .wm-image-viewer__img").count() == 1
        with closing_connection() as conn:
            assert conn.execute("SELECT COUNT(*) FROM visit_clips").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] >= 2


def test_video_the_browser_cannot_play_is_explained(
    local_db_app: Flask, visit: dict[str, int]
) -> None:
    with closing_connection() as conn:
        conn.execute("UPDATE visit_clips SET codec='hevc'")
    with station(local_db_app, width=390, touch=True, theme="dark") as opened:
        page, base, *_ = opened
        page.set_default_timeout(8000)
        page.add_init_script("HTMLMediaElement.prototype.canPlayType = () => '';")
        sign_in(page, base)
        page.goto(base + DAY_PAGE)
        tile(page, visit["bird"]).locator('.wm-toolbox [data-action="play-clip"]').tap()
        note = page.locator(".wm-clip-player__note")
        note.wait_for()
        assert "H.265" in note.inner_text()
        assert "/uploads/clips/" in note.locator("a[download]").get_attribute("href")


def test_guest_is_sent_to_the_login(local_db_app: Flask, visit: dict[str, int]) -> None:
    with station(local_db_app, width=1440, touch=False, theme="light") as opened:
        page, base, *_ = opened
        page.set_default_timeout(8000)
        page.goto(base + DAY_PAGE)
        tile(page, visit["bird"]).hover()
        tile(page, visit["bird"]).locator(
            '.wm-toolbox [data-action="play-clip"]'
        ).click(force=True)
        page.wait_for_url("**/login**")


@pytest.mark.parametrize("width", [320, 390, 768])
def test_buttons_fit_on_the_photo_and_leave_the_text_readable(
    local_db_app: Flask, visit: dict[str, int], width: int
) -> None:
    with station(local_db_app, width=width, touch=True, theme="light") as opened:
        page, base, *_ = opened
        page.set_default_timeout(8000)
        sign_in(page, base)
        for address in (DAY_PAGE, "/favorites"):
            page.goto(base + address)
            measured = page.evaluate(
                """() => {
                document.querySelectorAll('.obs-filmstrip')
                    .forEach(strip => { strip.style.display = ''; });
                const box = item => item.getBoundingClientRect();
                return [...document.querySelectorAll('.wm-toolbox__play-clip')]
                    .filter(button => button.offsetWidth && button.closest('.wm-toolbox'))
                    .map(button => {
                        const tools = button.closest('.wm-toolbox');
                        const text = [...tools.parentElement.querySelectorAll(
                            '.wm-tile__body > *')].map(item => box(item).bottom);
                        return {
                            fits: box(tools).left >= box(tools.parentElement).left,
                            clear: text.every(bottom => bottom <= box(tools).top + 1),
                            shown: getComputedStyle(tools).opacity,
                        };
                    });
                }"""
            )
            assert measured, address
            assert all(
                item == {"fits": True, "clear": True, "shown": "1"} for item in measured
            ), (address, measured)
