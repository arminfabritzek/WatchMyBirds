"""Quiz "No" / "Neither": the photo is not these species, and nothing more."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import pytest

from core.quiz_rejections_core import RejectionError, record_rejection, ruled_out
from core.review_quiz_core import build_series, load_quiz_series
from tests.labeling_helpers import post
from tests.test_guest_quiz_answers import CSRF, ROOT, _downstream, _guest
from tests.test_review_quiz import _geo, _login, _quiz_settings, _seed_visits
from tests.test_review_quiz import quiz_app as quiz_app  # noqa: F401
from utils.db import connection as db_connection
from web.services import review_quiz_service

URL = "/api/review/quiz/not-species"


def _rows(conn: sqlite3.Connection) -> list[dict]:
    conn.row_factory = sqlite3.Row
    return [
        dict(row)
        for row in conn.execute(
            "SELECT * FROM quiz_species_rejections ORDER BY rejection_id"
        )
    ]


def _asked(visitor: str | None = None) -> dict[int, set[str]]:
    """Species the quiz would ask, per photo of every open series."""
    with db_connection.closing_connection() as conn:
        series = load_quiz_series(conn, today=datetime.now().date(), visitor=visitor)
    return {
        member.detection_id: set(item.question.species)
        for item in series
        for member in item.members
    }


def _owner_question(client) -> dict:
    _login(client)
    response = client.get("/api/review/quiz/next")
    assert response.status_code == 200
    return response.get_json()["question"]


def _species(question: dict) -> list[str]:
    return [option["species_key"] for option in question["options"]]


def test_owner_no_keeps_the_photo_open_and_changes_nothing_downstream(
    quiz_app, monkeypatch
):
    _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=False)
    now = datetime.now(UTC)
    with db_connection.closing_connection() as conn:
        before = _downstream(conn, now)
    with quiz_app.test_client() as owner:
        question = _owner_question(owner)
        cover = question["cover"]["detection_id"]
        species = _species(question)
        response = post(owner, URL, {"detection_id": cover, "species_keys": species})
        assert response.status_code == 200, response.get_data(as_text=True)
        ref = response.get_json()["rejection_ref"]
    with db_connection.closing_connection() as conn:
        rows = _rows(conn)
        after = _downstream(conn, now)
    assert {(row["species_key"], row["answered_by"]) for row in rows} == {
        (key, "owner") for key in species
    }
    assert {row["rejection_ref"] for row in rows} == {ref}
    assert all(row["visitor"] is None for row in rows)
    # Still open in Review: not answered, admitted, unknown, thinned or exported.
    assert after == before
    assert after[-1] == 0
    # The quiz never asks this visit about these species again, on any device.
    visit = {member["detection_id"] for member in question["others"]} | {cover}
    for detection_id, asked in _asked().items():
        if detection_id in visit:
            assert not asked & set(species)


def test_owner_no_undo_lets_the_quiz_ask_again(quiz_app, monkeypatch):
    ids = _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=False)
    cover = ids["tits"][-1]
    with quiz_app.test_client() as owner:
        _login(owner)
        species = sorted(_asked()[cover])
        ref = post(owner, URL, {"detection_id": cover, "species_keys": species})
        ref = ref.get_json()["rejection_ref"]
        assert cover not in _asked()
        undone = post(owner, URL + "/undo", {"rejection_ref": ref})
        assert undone.status_code == 200
        assert _asked()[cover] == set(species)
        again = post(owner, URL + "/undo", {"rejection_ref": ref})
        assert again.status_code == 409
    with quiz_app.test_client() as visitor:
        with visitor.session_transaction() as session:
            session["_csrf_token"] = CSRF
        refused = post(visitor, URL + "/undo", {"rejection_ref": ref})
        assert refused.status_code in {302, 401}
    with db_connection.closing_connection() as conn:
        rows = _rows(conn)
    # Withdrawn notes stay on record.
    assert rows and all(row["withdrawn_at"] for row in rows)


def test_a_partial_no_asks_the_other_species(quiz_app, monkeypatch):
    ids = _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=False)
    cover = ids["tits"][-1]
    assert _asked()[cover] == {"Parus_major", "Cyanistes_caeruleus"}
    with quiz_app.test_client() as owner:
        _login(owner)
        response = post(
            owner, URL, {"detection_id": cover, "species_keys": ["Parus_major"]}
        )
        assert response.status_code == 200
    for detection_id in ids["tits"]:
        assert _asked()[detection_id] == {"Cyanistes_caeruleus"}


def test_no_is_refused_for_answered_or_unknown_input(quiz_app, monkeypatch):
    ids = _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=False)
    cover = ids["tits"][0]
    with quiz_app.test_client() as owner:
        _login(owner)
        for species in ([], ["Parus_major"] * 2, ["Nonexistent_bird"], "Parus_major"):
            bad = post(owner, URL, {"detection_id": cover, "species_keys": species})
            assert bad.status_code == 409
        too_many = ["Parus_major", "Cyanistes_caeruleus", "Columba_livia"]
        bad = post(owner, URL, {"detection_id": cover, "species_keys": too_many})
        assert bad.status_code == 409
        answered = post(
            owner,
            "/api/labels/answer",
            {
                "detection_ids": [cover],
                "species_identity": "unknown",
                "review_only": True,
            },
        )
        assert answered.status_code == 200
        late = post(
            owner, URL, {"detection_id": cover, "species_keys": ["Parus_major"]}
        )
        assert late.status_code == 409
        _quiz_settings(monkeypatch, logged_in=False, logged_out=False)
        hidden = post(
            owner,
            URL,
            {"detection_id": ids["tits"][1], "species_keys": ["Parus_major"]},
        )
        assert hidden.status_code == 404
    with db_connection.closing_connection() as conn:
        assert _rows(conn) == []


def test_guest_no_is_a_marked_note_for_that_visitor_only(quiz_app, monkeypatch):
    _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
    now = datetime.now(UTC)
    with db_connection.closing_connection() as conn:
        before = _downstream(conn, now)
    with quiz_app.test_client() as visitor:
        question = _guest(visitor)
        cover = question["cover"]["detection_id"]
        species = _species(question)
        saved = post(visitor, URL, {"detection_id": cover, "species_keys": species})
        assert saved.status_code == 200
        # A visitor gets no reference: there is nothing of theirs to undo.
        assert "rejection_ref" not in saved.get_json()
        with visitor.session_transaction() as session:
            name = session[review_quiz_service.GUEST_VISITOR_KEY]
    with db_connection.closing_connection() as conn:
        rows = _rows(conn)
        after = _downstream(conn, now)
    assert {(row["answered_by"], row["visitor"]) for row in rows} == {("guest", name)}
    assert after == before
    # It steers only this visitor's questions; the owner's quiz is unchanged.
    assert not _asked(visitor=name).get(cover, set()) & set(species)
    assert _asked()[cover] & set(species)


def test_guest_no_is_checked_before_it_is_kept(quiz_app, monkeypatch):
    ids = _seed_visits()
    with quiz_app.test_client() as visitor:
        with visitor.session_transaction() as session:
            session["_csrf_token"] = CSRF
            session[review_quiz_service.GUEST_PHOTOS_KEY] = [ids["tits"][0]]
        body = {"detection_id": ids["tits"][0], "species_keys": ["Parus_major"]}
        # Off by default for visitors.
        assert post(visitor, URL, body).status_code == 404
        _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
        # Only a photo the quiz showed this session.
        other = {"detection_id": ids["tits"][1], "species_keys": ["Parus_major"]}
        assert post(visitor, URL, other).status_code == 404
        # Visitors cannot accept notes.
        assert post(visitor, URL, {**body, "accept": "0" * 32}).status_code == 404
        assert post(visitor, URL, body).status_code == 200
    with db_connection.closing_connection() as conn:
        assert len(_rows(conn)) == 1


def test_owner_accepts_and_discards_visitor_no_notes(quiz_app, monkeypatch):
    ids = _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
    for photo, species in (
        (ids["tits"][0], "Parus_major"),
        (ids["pigeons_a"][0], "Columba_palumbus"),
    ):
        with quiz_app.test_client() as visitor:
            with visitor.session_transaction() as session:
                session["_csrf_token"] = CSRF
                session[review_quiz_service.GUEST_PHOTOS_KEY] = [photo]
            body = {"detection_id": photo, "species_keys": [species]}
            assert post(visitor, URL, body).status_code == 200
    with quiz_app.test_client() as owner:
        _login(owner)
        page = owner.get("/admin/review/visitor-answers").get_data(as_text=True)
        assert page.count('name="notes"') == 2
        assert "Not " in page and "photo stays open" in page
        review = owner.get("/admin/review").get_data(as_text=True)
        assert "2 visitor answers from the quiz to check" in review
        with db_connection.closing_connection() as conn:
            notes = review_quiz_service.visitor_rejections(conn)
        first, second = notes
        wrong = {**first["accept"], "species_keys": ["Cyanistes_caeruleus"]}
        assert post(owner, URL, wrong).status_code == 409
        accepted = post(owner, URL, first["accept"])
        assert accepted.status_code == 200
        ref = accepted.get_json()["rejection_ref"]
        page = owner.get("/admin/review/visitor-answers").get_data(as_text=True)
        assert page.count('name="notes"') == 1
        # Undo brings the visitor note back to the list.
        assert post(owner, URL + "/undo", {"rejection_ref": ref}).status_code == 200
        page = owner.get("/admin/review/visitor-answers").get_data(as_text=True)
        assert page.count('name="notes"') == 2
        selected = owner.post(
            "/admin/review/visitor-answers",
            data={
                "_csrf_token": CSRF,
                "action": "discard_selected",
                "notes": [second["rejection_ref"]],
            },
        )
        assert "discarded=1" in selected.headers["Location"]
        everything = owner.post(
            "/admin/review/visitor-answers",
            data={"_csrf_token": CSRF, "action": "discard_all"},
        )
        assert "discarded=1" in everything.headers["Location"]
        page = owner.get("/admin/review/visitor-answers").get_data(as_text=True)
        assert "No visitor answers are waiting." in page
    with db_connection.closing_connection() as conn:
        rows = _rows(conn)
    owner_rows = [row for row in rows if row["answered_by"] == "owner"]
    assert [row["accepted_ref"] for row in owner_rows] == [first["rejection_ref"]]
    assert all(row["withdrawn_at"] for row in rows)


def test_removing_a_detection_removes_its_no_notes(quiz_app, monkeypatch):
    ids = _seed_visits()
    with db_connection.closing_connection() as conn:
        record_rejection(
            conn, detection_id=ids["tits"][0], species_keys=["Parus_major"]
        )
        conn.commit()
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("DELETE FROM detections WHERE detection_id = ?", (ids["tits"][0],))
        conn.commit()
        assert _rows(conn) == []


def test_series_skip_ruled_out_species_and_fall_back_to_the_next_photo():
    rows = [
        {
            "detection_id": index,
            "image_filename": f"20260101_10000{index}.jpg",
            "timestamp": f"20260101_10000{index}",
            "proposed_species": "Parus_major",
            "score": 0.9,
            "bbox_x": 0.1,
            "bbox_y": 0.1,
            "bbox_w": 0.3,
            "bbox_h": 0.3,
        }
        for index in (1, 2)
    ]
    geo = _geo(("Parus_major", 0.9, 0.9))
    geography = {1: geo, 2: geo}
    trusted = ["Parus_major"]
    [plain] = build_series(rows, geography=geography, trusted_species=trusted)
    assert plain.question.species == ("Parus_major",)
    # Ruled out for one photo means ruled out for its whole visit.
    assert (
        build_series(
            rows,
            geography=geography,
            trusted_species=trusted,
            ruled_out={1: {"Parus_major"}},
        )
        == []
    )
    # Without a ranking the trusted proposal is not asked once ruled out.
    assert (
        build_series(
            rows,
            geography={},
            trusted_species=trusted,
            ruled_out={2: {"Parus_major"}},
        )
        == []
    )


def test_ruled_out_reads_owner_notes_and_only_this_visitors(quiz_app):
    ids = _seed_visits()
    photo = ids["tits"][0]
    with db_connection.closing_connection() as conn:
        record_rejection(conn, detection_id=photo, species_keys=["Parus_major"])
        record_rejection(
            conn,
            detection_id=photo,
            species_keys=["Cyanistes_caeruleus"],
            visitor="a" * 24,
        )
        conn.commit()
        assert ruled_out(conn, [photo]) == {photo: {"Parus_major"}}
        assert ruled_out(conn, [photo], visitor="a" * 24) == {
            photo: {"Parus_major", "Cyanistes_caeruleus"}
        }
        assert ruled_out(conn, [photo], visitor="b" * 24) == {photo: {"Parus_major"}}
        with pytest.raises(RejectionError):
            record_rejection(conn, detection_id=photo, species_keys=["Parus major x"])


def test_no_downstream_code_reads_quiz_no_notes():
    allowed = {"core/quiz_rejections_core.py"}
    readers = {
        str(path.relative_to(ROOT))
        for folder in ("core", "utils", "web", "detectors", "scripts", "camera")
        for path in (ROOT / folder).rglob("*.py")
        if "quiz_species_rejections" in path.read_text(encoding="utf-8")
    }
    assert readers == allowed


def test_local_dev_serves_the_quiz_no_routes():
    source = (ROOT / "scripts" / "local_dev.py").read_text(encoding="utf-8")
    assert '"review.review_quiz_not_species"' in source
    assert '"review.review_quiz_not_species_undo"' in source
