"""Browser contract for the homepage quiz and its series dialog."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from threading import Thread
from typing import Any

import pytest
from flask import Flask
from werkzeug.serving import make_server

from tests.test_surface_routes_local_db import local_db_app as local_db_app
from utils.db import closing_connection

VISIT_PHOTOS = 30
# The last photos of the visit look like Rock Doves to the model.
OTHER_SPECIES = 5


def _ranking(first: str, second: str) -> str:
    return json.dumps(
        {
            "ranking": [
                {
                    "species": species,
                    "image_score": weight,
                    "occurrence_score": 0.9,
                    "weighted_score": weight,
                }
                for species, weight in ((first, 0.6), (second, 0.3))
            ]
        }
    )


def _seed_visit() -> list[int]:
    start = datetime.now().replace(hour=8, minute=0, second=0, microsecond=0)
    ids = []
    with closing_connection() as conn:
        for index in range(VISIT_PHOTOS):
            identifier = 5000 + index
            geography = (
                _ranking("Columba_livia", "Columba_palumbus")
                if index >= VISIT_PHOTOS - OTHER_SPECIES
                else _ranking("Columba_palumbus", "Columba_livia")
            )
            stamp = (start + timedelta(seconds=15 * index)).strftime("%Y%m%d_%H%M%S")
            filename = f"{stamp}_{identifier}.jpg"
            conn.execute(
                "INSERT INTO images(filename, timestamp) VALUES (?, ?)",
                (filename, stamp),
            )
            conn.execute(
                """INSERT INTO detections(detection_id, image_filename, od_class_name,
                score, bbox_x, bbox_y, bbox_w, bbox_h, decision_state, decision_level,
                status, geography_json)
                VALUES (?, ?, 'bird', ?, 0.1, 0.1, 0.3, 0.3, 'uncertain', 'species',
                'active', ?)""",
                (identifier, filename, 0.5 + index / 100, geography),
            )
            conn.execute(
                """INSERT INTO classifications(detection_id, cls_class_name,
                cls_confidence, rank) VALUES (?, 'Columba_palumbus', 0.9, 1)""",
                (identifier,),
            )
            ids.append(identifier)
        conn.commit()
    return ids


@contextmanager
def _open_homepage(app: Flask, *, login: bool) -> Iterator[Any]:
    api = pytest.importorskip("playwright.sync_api")
    with api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch()
        except api.Error as error:
            pytest.skip(f"chromium is unavailable: {error.message.splitlines()[0]}")
        server = make_server("127.0.0.1", 0, app, threaded=True)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            if login:
                page.goto(f"{base}/login")
                page.get_by_label("Password").fill("test-password")
                page.get_by_role("button", name="Login", exact=True).click()
            page.goto(f"{base}/")
            yield page
            assert errors == []
        finally:
            browser.close()
            server.shutdown()
            thread.join(timeout=5)


@pytest.fixture
def quiz_page(local_db_app: Flask) -> Iterator[tuple[Any, list[int]]]:
    ids = _seed_visit()
    with _open_homepage(local_db_app, login=True) as page:
        yield page, ids


@pytest.fixture
def guest_quiz_page(
    local_db_app: Flask, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Any, list[int]]]:
    from config import get_config

    monkeypatch.setitem(get_config(), "REVIEW_QUIZ_LOGGED_OUT", True)
    ids = _seed_visit()
    with _open_homepage(local_db_app, login=False) as page:
        yield page, ids


def _answered(ids: list[int]) -> int:
    with closing_connection() as conn:
        return conn.execute(
            f"""SELECT COUNT(DISTINCT detection_id) FROM current_human_label_facts
            WHERE scope='object' AND fact_type='species_identity'
              AND detection_id IN ({",".join("?" for _ in ids)})""",
            ids,
        ).fetchone()[0]


@pytest.mark.parametrize(("width", "theme"), [(1440, "light"), (390, "dark")])
def test_quiz_series_dialog_counts_collapsed_photos_and_undoes(
    quiz_page: tuple[Any, list[int]], width: int, theme: str
) -> None:
    page, ids = quiz_page
    page.set_viewport_size({"width": width, "height": 860})
    page.evaluate(f"document.documentElement.dataset.theme = '{theme}'")
    quiz = page.locator("#reviewQuiz")
    quiz.wait_for(state="visible")
    assert quiz.locator("[data-quiz-prompt]").inner_text() == "Which bird is this?"
    credits = quiz.locator(".review-quiz__credit")
    assert credits.count() == 2
    assert credits.first.inner_text().startswith("Photo: ")
    hrefs = credits.locator("a").evaluate_all("links => links.map(l => l.href)")
    assert sum(href.startswith("https://commons.wikimedia.org/") for href in hrefs) == 2
    assert sum(href.startswith("https://creativecommons.org/") for href in hrefs) == 2
    # Links sit beside the answer buttons, never inside them.
    assert quiz.locator(".review-quiz__option a").count() == 0
    others = VISIT_PHOTOS - 1
    # The best photo (the last one) is asked, so 4 others look like Rock Doves.
    clear = others - (OTHER_SPECIES - 1)

    quiz.locator(".review-quiz__option[data-species=Columba_palumbus]").click()
    dialog = page.locator("[data-quiz-series]")
    dialog.wait_for(state="visible")
    apply = dialog.locator("[data-series-apply]")
    more = dialog.locator("[data-series-more-text]")
    assert dialog.locator("[data-series-grid] li").count() == 24
    assert apply.inner_text() == f"Apply to {clear} photos"
    assert more.inner_text() == f"+{others - 24} more, 1 selected"
    assert dialog.locator("[data-series-hint]").is_visible()
    assert _answered(ids) == 1
    tile = dialog.locator("[data-series-grid] li").first
    width = tile.locator("img").bounding_box()["width"]
    assert width >= (180 if page.viewport_size["width"] >= 768 else 140)

    # Enlarging never toggles the tile; the large view has its own selection.
    tile.locator(".review-quiz-series__enlarge").click()
    zoom = page.locator("[data-quiz-zoom-dialog]")
    zoom.wait_for(state="visible")
    assert zoom.locator("img").first.get_attribute("src").endswith("/quiz/photo/5000")
    zoom.get_by_label("Include this photo").uncheck()
    assert not tile.locator("input").is_checked()
    page.keyboard.press("Escape")
    zoom.wait_for(state="hidden")
    assert dialog.is_visible()  # Escape closed only the large view
    assert apply.inner_text() == f"Apply to {clear - 1} photos"

    dialog.locator("[data-series-none]").click()
    assert apply.is_disabled()
    assert more.inner_text() == f"+{others - 24} more, none selected"
    dialog.locator("[data-series-all]").click()
    dialog.locator("[data-series-grid] input").first.uncheck()
    assert apply.inner_text() == f"Apply to {others - 1} photos"
    dialog.locator("[data-series-show-all]").click()
    assert dialog.locator("[data-series-grid] li").count() == others
    assert dialog.locator("[data-series-more]").is_hidden()
    flagged = dialog.locator(".review-quiz-series__flag--other")
    assert flagged.count() == OTHER_SPECIES - 1
    assert flagged.first.inner_text() == "Model: other species"

    apply.click()
    dialog.wait_for(state="hidden")
    # The message and its Undo cover the asked photo as well.
    toast = page.locator(".wm-toast", has_text=f"{others} photos set to")
    toast.wait_for(state="visible")
    assert _answered(ids) == VISIT_PHOTOS - 1

    toast.get_by_role("button", name="Undo").click()
    page.locator(".wm-toast", has_text="Undone:").wait_for(state="visible")
    assert _answered(ids) == 0
    # The undone photos are open again, so the quiz can ask about them.
    quiz.wait_for(state="visible")


THANKS = "Thank you! The station owner will check your answer."


def _guest_answers() -> list[tuple[str, str | None]]:
    with closing_connection() as conn:
        return [
            tuple(row)
            for row in conn.execute(
                """SELECT answered_by, answer FROM guest_quiz_answers
                ORDER BY guest_answer_id"""
            )
        ]


def _rejections() -> list[tuple[str, str]]:
    with closing_connection() as conn:
        return [
            tuple(row)
            for row in conn.execute(
                """SELECT answered_by, species_key FROM quiz_species_rejections
                WHERE withdrawn_at IS NULL ORDER BY species_key"""
            )
        ]


@pytest.mark.parametrize(("width", "theme"), [(390, "light"), (1440, "dark")])
def test_owner_no_is_one_click_keeps_the_photo_open_and_undoes(
    quiz_page: tuple[Any, list[int]], width: int, theme: str
) -> None:
    api = pytest.importorskip("playwright.sync_api")
    page, ids = quiz_page
    page.set_viewport_size({"width": width, "height": 860})
    page.evaluate(f"localStorage.setItem('wmb-theme', '{theme}')")
    page.reload()
    quiz = page.locator("#reviewQuiz")
    quiz.wait_for(state="visible")
    assert quiz.locator("[data-quiz-prompt]").inner_text() == "Which bird is this?"

    quiz.get_by_role("button", name="Neither").click()
    status = quiz.locator("[data-quiz-status]")
    api.expect(status).to_contain_text("The photo stays open in Review.")
    assert quiz.locator("[data-quiz-followup]").is_hidden()
    assert not page.locator("[data-quiz-series]").evaluate("dialog => dialog.open")
    assert _rejections() == [("owner", "Columba_livia"), ("owner", "Columba_palumbus")]
    assert _answered(ids) == 0
    # Both species are ruled out for the whole visit: nothing is left to ask.
    quiz.wait_for(state="hidden")

    toast = page.locator(".wm-toast", has_text="1 photo: not")
    toast.wait_for(state="visible")
    toast.get_by_role("button", name="Undo").click()
    page.locator(".wm-toast", has_text="Undone:").wait_for(state="visible")
    assert _rejections() == []
    # The undone "No" lets the quiz ask the visit again without a reload.
    quiz.wait_for(state="visible")
    assert page.evaluate("document.documentElement.scrollWidth") <= width


@pytest.mark.parametrize(("width", "theme"), [(1440, "dark"), (390, "light")])
def test_guest_answers_go_to_the_owner_without_labels(
    guest_quiz_page: tuple[Any, list[int]], width: int, theme: str
) -> None:
    api = pytest.importorskip("playwright.sync_api")
    page, ids = guest_quiz_page
    page.set_viewport_size({"width": width, "height": 860})
    page.evaluate(f"document.documentElement.dataset.theme = '{theme}'")
    posts: list[str] = []
    page.on(
        "request",
        lambda request: posts.append(request.url) if request.method == "POST" else None,
    )
    quiz = page.locator("#reviewQuiz")
    quiz.wait_for(state="visible")
    assert (
        quiz.locator("[data-quiz-meta]")
        .inner_text()
        .endswith(f"{VISIT_PHOTOS} photos in this visit")
    )
    assert quiz.locator("[data-quiz-login]").get_attribute("href").startswith("/login")
    status = quiz.locator("[data-quiz-status]")

    quiz.locator(".review-quiz__option").first.click()
    api.expect(status).to_have_text(THANKS)
    # Other answers wait behind a small link, not a forced row.
    assert quiz.locator("[data-quiz-followup]").is_hidden()
    quiz.locator("[data-quiz-more]").click()
    assert quiz.locator("[data-quiz-followup]").is_visible()
    # The species list needs the login, so visitors pick from what is shown.
    assert quiz.get_by_role("button", name="Choose species…").is_hidden()
    quiz.get_by_role("button", name="No bird").click()
    api.expect(status).to_have_text(THANKS)
    # Neither alone is a complete answer: one click, no follow-up.
    quiz.get_by_role("button", name="Neither").click()
    api.expect(status).to_have_text(THANKS)
    assert quiz.locator("[data-quiz-followup]").is_hidden()
    assert not page.locator("[data-quiz-series]").evaluate("dialog => dialog.open")
    assert [url.split("/api/")[-1] for url in posts] == [
        "review/quiz/guest-answer",
        "review/quiz/guest-answer",
        "review/quiz/not-species",
    ]
    assert _guest_answers() == [("guest", "species"), ("guest", "no_bird")]
    assert _rejections() == [
        ("guest", "Columba_livia"),
        ("guest", "Columba_palumbus"),
    ]
    assert _answered(ids) == 0
    assert page.evaluate("document.documentElement.scrollWidth") <= width


@pytest.mark.parametrize(("width", "theme"), [(390, "dark"), (1440, "light")])
def test_owner_accepts_a_visitor_answer_next_to_its_photo_and_undoes(
    guest_quiz_page: tuple[Any, list[int]], width: int, theme: str
) -> None:
    api = pytest.importorskip("playwright.sync_api")
    from config import get_config
    from tests.test_review_quiz import _frame
    from utils.path_manager import PathManager

    page, ids = guest_quiz_page
    page.set_viewport_size({"width": width, "height": 860})
    quiz = page.locator("#reviewQuiz")
    quiz.wait_for(state="visible")
    quiz.locator(".review-quiz__option").first.click()
    api.expect(quiz.locator("[data-quiz-status]")).to_have_text(THANKS)
    with closing_connection() as conn:
        filename = conn.execute(
            """SELECT d.image_filename FROM guest_quiz_answers g
            JOIN detections d USING (detection_id)"""
        ).fetchone()[0]
    _frame(
        PathManager(get_config()["OUTPUT_DIR"]).get_original_path(filename), 640, 480
    )

    base = page.url.rstrip("/")
    page.goto(f"{base}/login")
    page.get_by_label("Password").fill("test-password")
    page.get_by_role("button", name="Login", exact=True).click()
    page.evaluate(f"localStorage.setItem('wmb-theme', '{theme}')")
    page.goto(f"{base}/admin/review/visitor-answers")
    item = page.locator("[data-visitor-answer]")
    assert item.count() == 1
    assert page.get_by_role("button", name="Accept all").count() == 0
    accept = item.get_by_role("button", name="Accept")
    # Accept waits for the photo, so nothing is accepted unseen.
    api.expect(accept).to_be_enabled()
    assert item.locator("img").evaluate("img => img.naturalWidth") > 0
    assert page.evaluate("document.documentElement.scrollWidth") <= width

    accept.click()
    api.expect(item.locator("[data-visitor-status]")).to_have_text(
        "Accepted as your answer."
    )
    assert _answered(ids) == 1
    page.locator(".wm-toast", has_text="(visitor answer)").wait_for(state="visible")
    undo = page.locator("[data-undo-last]")
    api.expect(undo).to_be_visible()
    undo.click()
    # Undo reloads the list: the reopened photo's visitor answer waits again.
    page.locator(".wm-toast", has_text="Undone:").wait_for(state="visible")
    assert _answered(ids) == 0
    api.expect(page.locator("[data-visitor-answer]")).to_have_count(1)
    api.expect(
        page.locator("[data-visitor-answer]").get_by_role("button", name="Accept")
    ).to_be_enabled()
