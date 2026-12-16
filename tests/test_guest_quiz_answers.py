"""Quiz answers from logged-out visitors: marked, stored apart, owner-checked."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from config import get_config
from core.deletion_plan import DEFAULT_SETTINGS, plan_deletions
from core.guest_answers_core import GuestAnswerError
from core.photo_thinning import _day_photos
from core.training_export import answer_revisions
from tests.labeling_helpers import post
from tests.test_review_quiz import _frame, _login, _quiz_settings, _seed_visits
from tests.test_review_quiz import quiz_app as quiz_app  # noqa: F401
from utils.db import connection as db_connection
from utils.path_manager import PathManager
from web.services import review_quiz_service

ROOT = Path(__file__).resolve().parents[1]
CSRF = "test-csrf-token"


def _guest(client, *, exclude: tuple[int, ...] = ()) -> dict:
    """Open the homepage quiz as a logged-out visitor; returns the question."""
    with client.session_transaction() as session:
        session["_csrf_token"] = CSRF
    response = client.get(
        "/api/review/quiz/next?exclude=" + ",".join(str(i) for i in exclude)
    )
    assert response.status_code == 200
    return response.get_json()["question"]


def _rows(conn: sqlite3.Connection) -> list[dict]:
    conn.row_factory = sqlite3.Row
    return [
        dict(row)
        for row in conn.execute(
            "SELECT * FROM guest_quiz_answers ORDER BY guest_answer_id"
        )
    ]


def _downstream(conn: sqlite3.Connection, now: datetime) -> tuple:
    """What admission, deletion, thinning and training would act on."""
    paths = PathManager(get_config()["OUTPUT_DIR"])
    observations = [
        tuple(row)
        for row in conn.execute(
            """SELECT object_key, active, answered, admitted, species_key,
            unknown_bird, decision_state, presence FROM current_observations
            ORDER BY object_key"""
        )
    ]
    plans = [
        repr(plan)
        for plan in plan_deletions(
            conn,
            DEFAULT_SETTINGS,
            now + timedelta(days=400),
            paths=paths,
            automatic_deletion_enabled_at=now - timedelta(days=30),
        )
    ]
    thinning = [
        repr(
            sorted(_day_photos(conn, day, not_before="", best_keys=frozenset()).items())
        )
        for day in (
            datetime.now().date(),
            datetime.now().date() - timedelta(days=1),
        )
    ]
    facts = conn.execute("SELECT COUNT(*) FROM human_label_facts").fetchone()[0]
    return observations, plans, thinning, answer_revisions(conn), facts


def test_guest_answers_are_off_by_default(quiz_app):
    ids = _seed_visits()
    with quiz_app.test_client() as client:
        with client.session_transaction() as session:
            session["_csrf_token"] = CSRF
            session[review_quiz_service.GUEST_PHOTOS_KEY] = [ids["pigeons_a"][0]]
        response = post(
            client,
            "/api/review/quiz/guest-answer",
            {"detection_id": ids["pigeons_a"][0], "answer": "unknown"},
        )
    assert response.status_code == 404
    with db_connection.closing_connection() as conn:
        assert _rows(conn) == []


def test_guest_answer_is_marked_and_changes_nothing_downstream(quiz_app, monkeypatch):
    _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
    now = datetime.now(UTC)
    with db_connection.closing_connection() as conn:
        before = _downstream(conn, now)
    with quiz_app.test_client() as client:
        first = _guest(client)
        species = first["options"][0]["species_key"]
        saved = post(
            client,
            "/api/review/quiz/guest-answer",
            {
                "detection_id": first["cover"]["detection_id"],
                "answer": "species",
                "species_key": species,
            },
        )
        assert saved.status_code == 200, saved.get_data(as_text=True)
        second = _guest(client, exclude=(first["cover"]["detection_id"],))
        no_bird = post(
            client,
            "/api/review/quiz/guest-answer",
            {"detection_id": second["cover"]["detection_id"], "answer": "no_bird"},
        )
        assert no_bird.status_code == 200
        with client.session_transaction() as session:
            visitor = session[review_quiz_service.GUEST_VISITOR_KEY]
    with db_connection.closing_connection() as conn:
        rows = _rows(conn)
        after = _downstream(conn, now)
    assert [(row["answered_by"], row["answer"]) for row in rows] == [
        ("guest", "species"),
        ("guest", "no_bird"),
    ]
    assert rows[0]["species_key"] == species and rows[1]["species_key"] is None
    assert {row["visitor"] for row in rows} == {visitor}
    # A random session name, never the address.
    assert "127.0.0.1" not in repr(rows) and len(visitor) == 24
    # Not admitted, answered, hidden, planned for removal, thinned or exported.
    assert after == before
    assert after[-1] == 0


def test_only_owner_answers_are_labels(quiz_app, monkeypatch):
    ids = _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
    with quiz_app.test_client() as client:
        _login(client)
        response = post(
            client,
            "/api/labels/answer",
            {
                "detection_ids": [ids["pigeons_a"][0]],
                "species_identity": "unknown",
                "review_only": True,
                "origin": "quiz",
            },
        )
        assert response.status_code == 200
        owner_via_guest = post(
            client,
            "/api/review/quiz/guest-answer",
            {"detection_id": ids["pigeons_a"][1], "answer": "unknown"},
        )
        assert owner_via_guest.status_code == 409
    with db_connection.closing_connection() as conn:
        assert _rows(conn) == []
        assert conn.execute("SELECT COUNT(*) FROM human_label_facts").fetchone()[0]


def test_guest_answers_are_checked_before_they_are_kept(quiz_app, monkeypatch):
    ids = _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
    with quiz_app.test_client() as client:
        question = _guest(client)
        cover = question["cover"]["detection_id"]
        asked = {"detection_id": cover, "answer": "unknown"}
        no_csrf = client.post("/api/review/quiz/guest-answer", json=asked)
        assert no_csrf.status_code == 403
        not_asked = next(i for i in ids["pigeons_b"] + ids["tits"] if i != cover)
        for body, status in (
            ({"detection_id": not_asked, "answer": "unknown"}, 404),
            ({"detection_id": str(cover), "answer": "unknown"}, 404),
            ({"detection_id": cover, "answer": "confirmed"}, 409),
            ({"detection_id": cover, "answer": "species"}, 409),
            (
                {"detection_id": cover, "answer": "species", "species_key": "x'--"},
                409,
            ),
            (
                {
                    "detection_id": cover,
                    "answer": "unknown",
                    "species_key": "Pica_pica",
                },
                409,
            ),
        ):
            response = post(client, "/api/review/quiz/guest-answer", body)
            assert response.status_code == status, body
        assert post(client, "/api/review/quiz/guest-answer", asked).status_code == 200
        # One answer per visitor and photo.
        assert post(client, "/api/review/quiz/guest-answer", asked).status_code == 409
    with db_connection.closing_connection() as conn:
        assert len(_rows(conn)) == 1


def test_guest_answers_have_a_budget(quiz_app, monkeypatch):
    _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
    clock = [0.0]
    limiter = review_quiz_service.GuestAnswerLimiter(
        limit=1, window_seconds=60, clock=lambda: clock[0]
    )
    monkeypatch.setattr(review_quiz_service, "guest_answer_limiter", limiter)
    with quiz_app.test_client() as client:
        first = _guest(client)["cover"]["detection_id"]
        second = _guest(client, exclude=(first,))["cover"]["detection_id"]
        url = "/api/review/quiz/guest-answer"
        assert (
            post(client, url, {"detection_id": first, "answer": "unknown"}).status_code
            == 200
        )
        assert (
            post(client, url, {"detection_id": second, "answer": "unknown"}).status_code
            == 429
        )
        clock[0] = 61.0
        assert (
            post(client, url, {"detection_id": second, "answer": "unknown"}).status_code
            == 200
        )


def test_owner_lists_and_discards_guest_answers(quiz_app, monkeypatch):
    _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
    covers = []
    for _ in range(3):
        with quiz_app.test_client() as visitor:
            cover = _guest(visitor)["cover"]["detection_id"]
            covers.append(cover)
            response = post(
                visitor,
                "/api/review/quiz/guest-answer",
                {"detection_id": cover, "answer": "unknown"},
            )
            assert response.status_code == 200
            assert visitor.get("/admin/review/visitor-answers").status_code == 302
    with db_connection.closing_connection() as conn:
        ids = [row["guest_answer_id"] for row in _rows(conn)]
    with quiz_app.test_client() as owner:
        _login(owner)
        page = owner.get("/admin/review/visitor-answers").get_data(as_text=True)
        assert page.count('name="ids"') == 3
        assert "Bird · species unknown" in page
        review = owner.get("/admin/review").get_data(as_text=True)
        assert "3 visitor answers from the quiz to check" in review

        selected = owner.post(
            "/admin/review/visitor-answers",
            data={"_csrf_token": CSRF, "action": "discard_selected", "ids": ids[:1]},
        )
        assert selected.status_code == 302
        assert "discarded=1" in selected.headers["Location"]
        everything = owner.post(
            "/admin/review/visitor-answers",
            data={"_csrf_token": CSRF, "action": "discard_all"},
        )
        assert "discarded=2" in everything.headers["Location"]
        page = owner.get("/admin/review/visitor-answers").get_data(as_text=True)
        assert 'name="ids"' not in page and "No visitor answers are waiting." in page
    with db_connection.closing_connection() as conn:
        rows = _rows(conn)
    # Discarded answers stay on record.
    assert len(rows) == 3 and all(row["discarded_at"] for row in rows)


def test_owner_answer_takes_a_photo_off_the_guest_list(quiz_app, monkeypatch):
    _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
    with quiz_app.test_client() as visitor:
        cover = _guest(visitor)["cover"]["detection_id"]
        assert (
            post(
                visitor,
                "/api/review/quiz/guest-answer",
                {"detection_id": cover, "answer": "no_bird"},
            ).status_code
            == 200
        )
    with db_connection.closing_connection() as conn:
        assert review_quiz_service.visitor_answer_count(conn) == 1
    with quiz_app.test_client() as owner:
        _login(owner)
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
    with db_connection.closing_connection() as conn:
        assert review_quiz_service.visitor_answer_count(conn) == 0
        assert len(_rows(conn)) == 1
        # A photo the owner answered takes no further visitor answers.
        with pytest.raises(GuestAnswerError):
            review_quiz_service.save_guest_answer(
                conn,
                detection_id=cover,
                answer="unknown",
                species_key=None,
                visitor="a" * 24,
            )


def test_removing_a_detection_removes_its_guest_answers(quiz_app, monkeypatch):
    _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
    with quiz_app.test_client() as visitor:
        cover = _guest(visitor)["cover"]["detection_id"]
        post(
            visitor,
            "/api/review/quiz/guest-answer",
            {"detection_id": cover, "answer": "unknown"},
        )
    with db_connection.closing_connection() as conn:
        assert len(_rows(conn)) == 1
        conn.execute("DELETE FROM detections WHERE detection_id = ?", (cover,))
        conn.commit()
        assert _rows(conn) == []


def _one_guest_answer(quiz_app, answer: str = "species") -> tuple[int, dict]:
    """One visitor answer on the first quiz cover; returns its photo and row."""
    with quiz_app.test_client() as visitor:
        question = _guest(visitor)
        cover = question["cover"]["detection_id"]
        body = {"detection_id": cover, "answer": answer}
        if answer == "species":
            body["species_key"] = question["options"][0]["species_key"]
        assert post(visitor, "/api/review/quiz/guest-answer", body).status_code == 200
    with db_connection.closing_connection() as conn:
        return cover, _rows(conn)[-1]


def _accept_body(owner, guest_answer_id: int) -> dict:
    """The Accept button's request, read from the owner's list."""
    with db_connection.closing_connection() as conn:
        listed = review_quiz_service.visitor_answers(conn)
    return next(
        row["accept"] for row in listed if row["guest_answer_id"] == guest_answer_id
    )


def test_owner_accepts_one_visitor_answer_as_own_answer(quiz_app, monkeypatch):
    _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
    cover, row = _one_guest_answer(quiz_app)
    with quiz_app.test_client() as owner:
        _login(owner)
        page = owner.get("/admin/review/visitor-answers").get_data(as_text=True)
        # Accept sits next to the photo, one per answer; there is no Accept all.
        assert page.count(">Accept</button>") == 1
        assert f"/admin/review/visitor-answers/photo/{cover}" in page
        assert "Accept all" not in page
        accepted = post(
            owner, "/api/labels/answer", _accept_body(owner, row["guest_answer_id"])
        )
        assert accepted.status_code == 200, accepted.get_data(as_text=True)
        answer_ref = accepted.get_json()["answer_ref"]
    assert answer_ref.endswith(f"|quiz-guest:{row['guest_answer_id']}")
    with db_connection.closing_connection() as conn:
        species, answered = conn.execute(
            """SELECT species_key, answered FROM current_observations
            WHERE detection_id = ?""",
            (cover,),
        ).fetchone()
        refs = {
            ref
            for (ref,) in conn.execute(
                "SELECT DISTINCT source_ref FROM human_label_facts"
            )
        }
        # The visitor's suggestion stays on record next to the owner answer.
        assert _rows(conn)[-1]["discarded_at"] is None
        assert review_quiz_service.visitor_answer_count(conn) == 0
    assert answered and species == row["species_key"]
    # Every fact of the accepted answer, derived ones too, carries the marker.
    assert answer_ref in refs and all(ref.startswith(answer_ref) for ref in refs)


def test_undoing_an_accepted_visitor_answer_reopens_it(quiz_app, monkeypatch):
    _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
    cover, row = _one_guest_answer(quiz_app, "no_bird")
    with quiz_app.test_client() as owner:
        _login(owner)
        accepted = post(
            owner, "/api/labels/answer", _accept_body(owner, row["guest_answer_id"])
        )
        assert accepted.status_code == 200
        undone = post(
            owner, "/api/labels/undo", {"answer_ref": accepted.get_json()["answer_ref"]}
        )
        assert undone.status_code == 200, undone.get_data(as_text=True)
    with db_connection.closing_connection() as conn:
        answered = conn.execute(
            "SELECT answered FROM current_observations WHERE detection_id = ?",
            (cover,),
        ).fetchone()[0]
        assert not answered
        assert review_quiz_service.visitor_answer_count(conn) == 1


def test_accepting_writes_exactly_the_visitor_answer(quiz_app, monkeypatch):
    ids = _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
    cover, row = _one_guest_answer(quiz_app, "unknown")
    other = next(i for i in ids["pigeons_a"] + ids["pigeons_b"] if i != cover)
    with quiz_app.test_client() as owner:
        _login(owner)
        body = _accept_body(owner, row["guest_answer_id"])
        refused = [
            {
                **body,
                "species_identity": "corrected",
                "species_key": "Columba_palumbus",
            },
            {**body, "detection_ids": [cover, other]},
            {**body, "detection_ids": [other]},
            {**body, "guest_answer_id": row["guest_answer_id"] + 99},
            {**body, "guest_answer_id": "1"},
            {**body, "bbox_quality": "good"},
        ]
        for changed in refused:
            response = post(owner, "/api/labels/answer", changed)
            assert response.status_code == 409, changed
        owner.post(
            "/admin/review/visitor-answers",
            data={"_csrf_token": CSRF, "action": "discard_all"},
        )
        # A discarded visitor answer cannot be accepted any more.
        assert post(owner, "/api/labels/answer", body).status_code == 409
    with db_connection.closing_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM human_label_facts").fetchone()[0] == 0


def test_accept_is_refused_once_the_photo_is_answered(quiz_app, monkeypatch):
    _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
    cover, first = _one_guest_answer(quiz_app, "unknown")
    # A second visitor answers the same photo differently.
    with quiz_app.test_client() as visitor:
        _guest(visitor)
        with visitor.session_transaction() as session:
            session[review_quiz_service.GUEST_PHOTOS_KEY] = [cover]
        assert (
            post(
                visitor,
                "/api/review/quiz/guest-answer",
                {"detection_id": cover, "answer": "no_bird"},
            ).status_code
            == 200
        )
    with db_connection.closing_connection() as conn:
        second = _rows(conn)[-1]
    with quiz_app.test_client() as owner:
        _login(owner)
        first_body = _accept_body(owner, first["guest_answer_id"])
        second_body = _accept_body(owner, second["guest_answer_id"])
        assert post(owner, "/api/labels/answer", first_body).status_code == 200
        # The other visitor's answer is no longer waiting.
        assert post(owner, "/api/labels/answer", second_body).status_code == 409
        # An Accept left open in another tab cannot overwrite a later answer.
        assert post(owner, "/api/labels/answer", first_body).status_code == 409
        # Without review_only the label endpoint would answer an answered photo.
        assert (
            post(
                owner, "/api/labels/answer", {**first_body, "review_only": False}
            ).status_code
            == 409
        )
        owner.post(
            "/admin/review/visitor-answers",
            data={"_csrf_token": CSRF, "action": "discard_all"},
        )
    with db_connection.closing_connection() as conn:
        revisions = conn.execute(
            """SELECT COUNT(DISTINCT source_ref) FROM human_label_facts
            WHERE source_ref NOT LIKE '%|derived:%'"""
        ).fetchone()[0]
        rows = _rows(conn)
    assert revisions == 1
    # Discard all touches only waiting answers: the accepted ones keep no stamp.
    assert [row["discarded_at"] for row in rows] == [None, None]


def test_owner_sees_visitor_photos_with_the_owner_quiz_hidden(quiz_app, monkeypatch):
    _seed_visits()
    _quiz_settings(monkeypatch, logged_in=False, logged_out=True)
    cover, _row = _one_guest_answer(quiz_app, "no_bird")
    with db_connection.closing_connection() as conn:
        filename = conn.execute(
            "SELECT image_filename FROM detections WHERE detection_id = ?", (cover,)
        ).fetchone()[0]
    _frame(
        PathManager(get_config()["OUTPUT_DIR"]).get_original_path(filename), 640, 480
    )
    with quiz_app.test_client() as owner:
        _login(owner)
        page = owner.get("/admin/review/visitor-answers").get_data(as_text=True)
        url = f"/admin/review/visitor-answers/photo/{cover}"
        assert url in page
        photo = owner.get(url)
        assert photo.status_code == 200 and photo.mimetype == "image/webp"
    with quiz_app.test_client() as visitor:
        assert visitor.get(url).status_code == 302


def test_visitors_cannot_accept_their_own_answers(quiz_app, monkeypatch):
    _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
    cover, row = _one_guest_answer(quiz_app, "no_bird")
    with quiz_app.test_client() as visitor:
        _guest(visitor)
        response = post(
            visitor,
            "/api/labels/answer",
            {
                "detection_ids": [cover],
                "object_bird_presence": "absent",
                "review_only": True,
                "origin": "quiz_guest",
                "guest_answer_id": row["guest_answer_id"],
            },
        )
    assert response.status_code in {302, 401, 403}
    with db_connection.closing_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM human_label_facts").fetchone()[0] == 0


def test_no_downstream_code_reads_guest_answers():
    allowed = {"core/guest_answers_core.py"}
    readers = {
        str(path.relative_to(ROOT))
        for folder in ("core", "utils", "web", "detectors", "scripts", "camera")
        for path in (ROOT / folder).rglob("*.py")
        if "guest_quiz_answers" in path.read_text(encoding="utf-8")
    }
    assert readers == allowed
