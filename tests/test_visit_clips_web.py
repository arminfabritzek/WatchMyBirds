"""Clips on the web pages: who may watch, where the button is, and deletion."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from pathlib import Path

import pytest
from flask import Flask
from flask.testing import FlaskClient

from core.visit_clips import NewClip, publish_clip
from tests.test_favorites_only_filter import local_db_app as local_db_app
from tests.test_favorites_page import photo
from utils.db.connection import closing_connection
from utils.path_manager import get_path_manager

DAY = "20260101"
VIDEO = bytes(range(256)) * 40


def add_clip(
    detections: list[int], *, moment: datetime | None = None, video: bytes = VIDEO
) -> tuple[int, str]:
    """Store a clip for the photos of these detections; return id and address."""
    paths = get_path_manager()
    staged = Path(paths.base_dir) / "staged.mp4"
    staged.write_bytes(video)
    started = (moment or datetime(2026, 1, 1, 11, 59, 55)).timestamp()
    with closing_connection() as conn:
        names = [
            conn.execute(
                "SELECT image_filename FROM detections WHERE detection_id=?", (item,)
            ).fetchone()[0]
            for item in detections
        ]
        clip = NewClip(1, started, started + 5, 15.2, "h264", 640, 360, 30, "model")
        clip_id = publish_clip(conn, paths, staged, clip, names)
        assert clip_id is not None
        name = conn.execute(
            "SELECT filename FROM visit_clips WHERE clip_id=?", (clip_id,)
        ).fetchone()[0]
    staged.unlink()
    return clip_id, f"/uploads/clips/{paths.get_clip_path(name).parent.name}/{name}"


@pytest.fixture
def guest(local_db_app: Flask) -> FlaskClient:
    return local_db_app.test_client()


@pytest.fixture
def owner(local_db_app: Flask) -> FlaskClient:
    client = local_db_app.test_client()
    with client.session_transaction() as session:
        session["authenticated"] = True
        session["_csrf_token"] = "token"
    return client


def buttons(html: str, action: str) -> list[str]:
    return [tag for tag in re.findall(r"<button[^>]*>", html) if f'"{action}"' in tag]


# --- the file ----------------------------------------------------------------


def test_owner_can_seek(owner: FlaskClient) -> None:
    _, address = add_clip([photo("Parus_major", DAY)])
    whole = owner.get(address)
    assert whole.status_code == 200 and whole.data == VIDEO
    assert whole.mimetype == "video/mp4"
    assert whole.headers["Accept-Ranges"] == "bytes"
    assert "private" in whole.headers["Cache-Control"]
    assert "immutable" not in whole.headers["Cache-Control"]
    part = owner.get(address, headers={"Range": "bytes=100-199"})
    assert part.status_code == 206 and part.data == VIDEO[100:200]
    assert part.headers["Content-Range"] == f"bytes 100-199/{len(VIDEO)}"
    end = owner.get(address, headers={"Range": "bytes=-10"})
    assert end.status_code == 206 and end.data == VIDEO[-10:]
    assert owner.get(address, headers={"Range": "bytes=999999-"}).status_code == 416


def test_guest_never_gets_the_video(guest: FlaskClient) -> None:
    clip_id, address = add_clip([photo("Parus_major", DAY)])
    answer = guest.get(address)
    assert answer.status_code == 302 and "/login" in answer.headers["Location"]
    assert VIDEO[:50] not in answer.data
    with guest.session_transaction() as session:
        session["_csrf_token"] = "token"
    headers = {"X-CSRF-Token": "token"}
    guest.delete(f"/api/v1/visit-clips/{clip_id}", headers=headers)
    guest.get("/api/v1/visit-clips")
    with closing_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM visit_clips").fetchone()[0] == 1


@pytest.mark.parametrize(
    "path", ["../images.db", "2026-01-01/../../images.db", "%2e%2e/images.db", "none"]
)
def test_nothing_outside_the_clip_folder_is_served(
    owner: FlaskClient, path: str
) -> None:
    add_clip([photo("Parus_major", DAY)])
    answer = owner.get(f"/uploads/clips/{path}")
    assert answer.status_code == 404 and b"SQLite" not in answer.data


# --- the pages ---------------------------------------------------------------

PAGES = [
    "/gallery/2026-01-01",
    "/favorites",
    "/species/overview?species_key=Parus_major",
]


@pytest.mark.parametrize("page", PAGES)
def test_photo_with_a_clip_has_a_button_and_a_marker(
    owner: FlaskClient, page: str
) -> None:
    detection = photo("Parus_major", DAY)
    clip_id, address = add_clip([detection])
    html = owner.get(page).get_data(as_text=True)
    play = buttons(html, "play-clip")
    assert len(play) >= 2, "one on the photo, one in the detail view"
    assert all(address in tag and "login-required" not in tag for tag in play)
    assert "0:15" in html and "wm-tile__clip" in html
    (delete, *_) = buttons(html, "delete-clip")
    assert f'data-clip-id="{clip_id}"' in delete
    assert "visit_clips.js" in html


@pytest.mark.parametrize("page", PAGES)
def test_guest_sees_a_locked_button_without_the_address(
    guest: FlaskClient, page: str
) -> None:
    _, address = add_clip([photo("Parus_major", DAY)])
    html = guest.get(page).get_data(as_text=True)
    tags = buttons(html, "play-clip") + buttons(html, "delete-clip")
    assert len(tags) >= 3
    assert all('data-login-required="true"' in tag for tag in tags)
    assert address not in html


@pytest.mark.parametrize("page", PAGES)
def test_photo_without_a_clip_looks_as_before(owner: FlaskClient, page: str) -> None:
    photo("Parus_major", DAY)
    html = owner.get(page).get_data(as_text=True)
    assert not buttons(html, "play-clip") and not buttons(html, "delete-clip")
    assert "wm-tile__clip" not in html


def test_missing_file_offers_no_button(owner: FlaskClient) -> None:
    add_clip([photo("Parus_major", DAY)])
    next(get_path_manager().clips_dir.rglob("*.mp4")).unlink()
    html = owner.get(PAGES[0]).get_data(as_text=True)
    assert not buttons(html, "play-clip")


def test_number_of_queries_does_not_grow_with_the_page(
    owner: FlaskClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from web.services import clip_service

    queries: list[str] = []
    real = clip_service.db_service.closing_connection

    class Counted:
        def __enter__(self) -> sqlite3.Connection:
            self.context = real()
            conn = self.context.__enter__()
            conn.set_trace_callback(queries.append)
            return conn

        def __exit__(self, *error: object) -> None:
            self.context.__exit__(*error)

    rows = [
        {"image_filename": f"{DAY}_120000_{number}.jpg", "score": 0.5}
        for number in range(300)
    ]
    counts = []
    for size in (1, 300):
        queries.clear()
        monkeypatch.setattr(clip_service.db_service, "closing_connection", Counted)
        clip_service.attach_clips(rows[:size])
        monkeypatch.undo()
        counts.append(sum(query.startswith("SELECT l.") for query in queries))
    assert counts == [1, 1]
    assert all(row["clip"] is None for row in rows)


def test_visit_plays_the_cover_or_the_best_other_photo() -> None:
    from web.services.clip_service import visit_clip_photo

    cover = {"clip": None, "score": 0.9}
    weak, strong = (
        {"clip": {"clip_id": 1}, "score": 0.2},
        {
            "clip": {"clip_id": 2},
            "score": 0.8,
        },
    )
    assert visit_clip_photo(cover, [cover, weak, strong]) is strong
    assert visit_clip_photo(cover, [cover]) is cover
    own = {"clip": {"clip_id": 3}, "score": 0.1}
    assert visit_clip_photo(own, [own, strong]) is own


# --- deletion and status -----------------------------------------------------


def test_owner_deletes_the_clip_and_keeps_the_photo(owner: FlaskClient) -> None:
    detection = photo("Parus_major", DAY)
    clip_id, address = add_clip([detection])
    route = f"/api/v1/visit-clips/{clip_id}"
    assert owner.delete(route).status_code in (400, 403), "needs the CSRF token"
    headers = {"X-CSRF-Token": "token"}
    assert owner.delete(route, headers=headers).status_code == 200
    assert owner.get(address).status_code == 404
    assert not list(get_path_manager().clips_dir.rglob("*.mp4"))
    with closing_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 1
    assert owner.delete(route, headers=headers).status_code == 200


def test_photo_in_the_trash_does_not_offer_its_clip(owner: FlaskClient) -> None:
    detection = photo("Parus_major", DAY)
    photo("Parus_major", "20260102")
    add_clip([detection])
    with closing_connection() as conn:
        conn.execute(
            "UPDATE detections SET status='rejected' WHERE detection_id=?", (detection,)
        )
    page = "/species/overview?species_key=Parus_major"
    assert not buttons(owner.get(page).get_data(as_text=True), "play-clip")
    with closing_connection() as conn:
        conn.execute("UPDATE detections SET status='active'")
    assert buttons(owner.get(page).get_data(as_text=True), "play-clip")


def test_status_combines_recording_and_stored_clips(
    local_db_app: Flask, owner: FlaskClient
) -> None:
    from web.blueprints.api_v1 import api_v1

    add_clip([photo("Parus_major", DAY)], moment=datetime.now())
    api_v1.detection_manager.clips.status.return_value = {
        "enabled": True,
        "recording": False,
        "problem": "Detection is paused.",
        "waiting": 0,
        "discarded_today": {"person": 2},
    }
    status = owner.get("/api/v1/visit-clips").get_json()
    assert status["stored"] == status["stored_today"] == 1
    assert status["stored_bytes"] == len(VIDEO)
    assert status["problem"] == "Detection is paused."


def test_settings_say_what_the_switch_does(owner: FlaskClient) -> None:
    html = owner.get("/settings").get_data(as_text=True)
    field = html[html.index('id="VISIT_CLIPS_ENABLED"') :][:2500]
    assert re.search(r'value="false"\s+selected', field), "off on a new station"
    assert "Clips are not part of the USB backup." in field
    assert "without sound" in field and "only after login" in field
