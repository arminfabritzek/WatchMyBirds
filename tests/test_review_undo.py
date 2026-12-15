"""Contracts for undoing one Review answer as a whole."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from core import human_label_core
from core.human_label_core import (
    HumanLabelError,
    LabelProvenance,
    UndoConflict,
    retract_answer,
    undo_answer,
)
from core.station_observations import validate_review_targets
from tests.labeling_helpers import _reset_test_config, _seed, post
from utils.db import connection as db_connection
from web.web_interface import create_web_interface


@pytest.fixture
def undo_case(monkeypatch, tmp_path):
    _reset_test_config(monkeypatch, tmp_path)
    detection_manager = MagicMock()
    detection_manager.frame_lock = nullcontext()
    detection_manager.latest_raw_timestamp = 0.0
    detection_manager.last_good_frame_timestamp = 0.0
    detection_manager._first_frame_received = False

    with (
        patch(
            "web.services.auth_service.should_require_password_setup",
            return_value=False,
        ),
        patch("web.services.auth_service.is_default_password", return_value=False),
    ):
        app = create_web_interface(detection_manager)
        app.config["TESTING"] = True
        with app.test_client() as client:
            with client.session_transaction() as session:
                session["authenticated"] = True
                session["_csrf_token"] = "test-csrf-token"
            today = datetime.now().strftime("%Y%m%d")
            ids = []
            with db_connection.closing_connection() as conn:
                for index in range(3):
                    filename = f"{today}_12150{index}_undo.jpg"
                    ids.append(
                        _seed(
                            conn,
                            filename=filename,
                            timestamp=f"{today}_12150{index}",
                            species="Cyanistes_caeruleus",
                        )
                    )
            yield client, ids


def _answer(client, payload: dict) -> str:
    response = post(client, "/api/labels/answer", payload)
    assert response.status_code == 200, response.get_data(as_text=True)
    answer_ref = response.get_json()["answer_ref"]
    assert answer_ref.startswith("answer:")
    return answer_ref


def _undo(client, answer_ref: str):
    return post(client, "/api/labels/undo", {"answer_ref": answer_ref})


def _current(detection_id: int) -> dict[str, dict]:
    with db_connection.closing_connection() as conn:
        rows = conn.execute(
            """SELECT * FROM current_human_label_facts
            WHERE scope='object' AND detection_id=?""",
            (detection_id,),
        ).fetchall()
    return {row["fact_type"]: dict(row) for row in rows}


def _fact_count() -> int:
    with db_connection.closing_connection() as conn:
        return conn.execute("SELECT COUNT(*) FROM human_label_facts").fetchone()[0]


def _confirm(client, ids: list[int], species: str = "Cyanistes_caeruleus") -> str:
    return _answer(
        client,
        {
            "detection_ids": ids,
            "review_only": True,
            "species_identity": "corrected",
            "species_key": species,
        },
    )


def test_undo_reopens_every_object_of_a_batch_answer(undo_case) -> None:
    client, ids = undo_case
    answer_ref = _confirm(client, ids)
    assert all(_current(did) for did in ids)

    response = _undo(client, answer_ref)

    assert response.status_code == 200, response.get_data(as_text=True)
    payload = response.get_json()
    assert payload["undone"] == 3
    assert all(not _current(did) for did in ids)
    assert all(
        state["state"] == "unreviewed" for state in payload["review_states"].values()
    )
    with db_connection.closing_connection() as conn:
        # Undo appends; the original answer stays in the history.
        refs = {
            row[0]
            for row in conn.execute(
                "SELECT source_ref FROM human_label_facts WHERE source_ref LIKE 'undo:%'"
            )
        }
        assert refs and all(ref.endswith(f"|of:{answer_ref}") for ref in refs)
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM human_label_facts WHERE source_ref = ?",
                (answer_ref,),
            ).fetchone()[0]
            == 3
        )
        # The objects are open in Review again and can be answered as usual.
        validate_review_targets(conn, ids)
    _confirm(client, ids)


def test_undo_restores_the_previous_answer_instead_of_unknown(undo_case) -> None:
    client, ids = undo_case
    did = ids[0]
    _confirm(client, [did], "Cyanistes_caeruleus")
    second = _answer(
        client,
        {
            "detection_ids": [did],
            "species_identity": "corrected",
            "species_key": "Parus_major",
        },
    )

    assert _undo(client, second).status_code == 200

    current = _current(did)
    assert current["species_identity"]["species_key"] == "Cyanistes_caeruleus"
    assert current["species_identity"]["answer_value"] == "confirmed"
    presence = current["bird_presence"]
    assert presence["answer_value"] == "present"
    assert presence["source_ref"].endswith(human_label_core.DERIVED_FROM_SPECIES_ANSWER)

    # A later withdrawal in Done still takes the restored derived fact along.
    with db_connection.closing_connection() as conn:
        image = conn.execute(
            "SELECT image_filename FROM detections WHERE detection_id=?", (did,)
        ).fetchone()[0]
        retract_answer(
            conn,
            image_filename=image,
            detection_id=did,
            fact_type="species_identity",
            provenance=_provenance(),
        )
    assert not _current(did)


def test_undo_of_a_withdrawal_brings_the_answer_back(undo_case) -> None:
    client, ids = undo_case
    did = ids[0]
    _confirm(client, [did])
    withdrawal = _answer(
        client, {"detection_ids": [did], "retract": "species_identity"}
    )
    assert not _current(did)

    assert _undo(client, withdrawal).status_code == 200

    current = _current(did)
    assert current["species_identity"]["species_key"] == "Cyanistes_caeruleus"
    assert current["bird_presence"]["answer_value"] == "present"


def test_undo_of_no_bird_reopens_the_object(undo_case) -> None:
    client, ids = undo_case
    answer_ref = _answer(
        client,
        {
            "detection_ids": ids[:2],
            "review_only": True,
            "object_bird_presence": "absent",
        },
    )
    assert _undo(client, answer_ref).status_code == 200
    assert not _current(ids[0]) and not _current(ids[1])


def test_undo_of_no_birds_in_full_image_withdraws_image_and_objects(
    undo_case,
) -> None:
    client, ids = undo_case
    with db_connection.closing_connection() as conn:
        image = conn.execute(
            "SELECT image_filename FROM detections WHERE detection_id=?", (ids[0],)
        ).fetchone()[0]
    answer_ref = _answer(client, {"filename": image, "image_bird_presence": "absent"})
    assert _current(ids[0])["bird_presence"]["answer_value"] == "absent"

    assert _undo(client, answer_ref).status_code == 200

    assert not _current(ids[0])
    with db_connection.closing_connection() as conn:
        assert not conn.execute(
            """SELECT 1 FROM current_human_label_facts
            WHERE scope='image' AND image_filename=?""",
            (image,),
        ).fetchone()


def test_undo_changes_nothing_when_a_photo_was_answered_again(undo_case) -> None:
    client, ids = undo_case
    answer_ref = _confirm(client, ids)
    _answer(
        client,
        {
            "detection_ids": [ids[1]],
            "species_identity": "corrected",
            "species_key": "Parus_major",
        },
    )
    before = _fact_count()

    response = _undo(client, answer_ref)

    assert response.status_code == 409
    assert response.get_json()["message"] == (
        "Undo is not possible: 1 object was answered again since. "
        "Correct it under Done."
    )
    assert _fact_count() == before
    assert _current(ids[0])["species_identity"]["species_key"] == "Cyanistes_caeruleus"
    assert _current(ids[1])["species_identity"]["species_key"] == "Parus_major"


def test_second_undo_of_the_same_answer_is_refused(undo_case) -> None:
    client, ids = undo_case
    answer_ref = _confirm(client, ids[:1])
    assert _undo(client, answer_ref).status_code == 200
    before = _fact_count()

    response = _undo(client, answer_ref)

    assert response.status_code == 409
    assert response.get_json()["message"] == "Undo was already applied"
    assert _fact_count() == before


def test_undo_writes_nothing_when_a_restore_fails(undo_case, monkeypatch) -> None:
    client, ids = undo_case
    answer_ref = _confirm(client, ids)
    before = _fact_count()
    real_append = human_label_core.append_fact
    calls = {"count": 0}

    def failing_append(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 3:
            raise HumanLabelError("bird-presence conflict requires explicit resolution")
        return real_append(*args, **kwargs)

    monkeypatch.setattr(human_label_core, "append_fact", failing_append)

    response = _undo(client, answer_ref)

    assert response.status_code == 409
    assert _fact_count() == before
    assert all(_current(did) for did in ids)


@pytest.mark.parametrize(
    "answer_ref, message",
    [
        ("", "Undo reference is invalid"),
        (42, "Undo reference is invalid"),
        ("undo:abc|of:answer:x", "Undo reference is invalid"),
        ("answer:abc|derived:species-answer-implies-bird", "Undo reference is invalid"),
        ("answer:" + "0" * 32, "Undo found nothing to restore"),
    ],
)
def test_undo_rejects_unknown_or_invalid_references(
    undo_case, answer_ref, message
) -> None:
    client, _ = undo_case
    response = _undo(client, answer_ref)
    assert response.status_code == 409
    assert response.get_json()["message"] == message


def test_undo_requires_login_and_csrf(undo_case) -> None:
    client, ids = undo_case
    answer_ref = _confirm(client, ids[:1])

    no_csrf = client.post("/api/labels/undo", json={"answer_ref": answer_ref})
    assert no_csrf.status_code in {400, 403}

    with client.session_transaction() as session:
        session.pop("authenticated", None)
    assert _undo(client, answer_ref).status_code in {302, 401}
    assert _current(ids[0])


def _provenance() -> LabelProvenance:
    return LabelProvenance(
        installation_id="test-installation",
        app_version="test",
        context="normal_correction",
        source_kind="watchmybirds_ui",
        source_ref="withdraw:test",
    )


def test_core_undo_rejects_unknown_reference_without_writing() -> None:
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE human_label_facts (fact_id INTEGER PRIMARY KEY,
        subject_id INTEGER, source_ref TEXT, supersedes_fact_id INTEGER)"""
    )
    conn.execute(
        "CREATE TABLE label_subjects (subject_id INTEGER PRIMARY KEY, scope TEXT, "
        "image_filename TEXT, detection_id INTEGER)"
    )
    with pytest.raises(UndoConflict, match="nothing to restore"):
        undo_answer(conn, "answer:" + "1" * 32, _provenance())


def test_undo_refreshes_the_crop_only_for_an_undone_box_correction(
    undo_case, monkeypatch
) -> None:
    from web.services import human_label_service

    client, ids = undo_case
    with db_connection.closing_connection() as conn:
        image = conn.execute(
            "SELECT image_filename FROM detections WHERE detection_id=?", (ids[0],)
        ).fetchone()[0]
    box_answer = _answer(
        client,
        {
            "filename": image,
            "detection_id": ids[0],
            "bbox_correction": {"x": 0.1, "y": 0.1, "w": 0.4, "h": 0.4},
        },
    )
    species_answer = _confirm(client, ids[1:])
    refreshed: list[list] = []
    monkeypatch.setattr(
        human_label_service,
        "refresh_answer_thumbnails",
        lambda conn, targets, paths: refreshed.append(list(targets)),
    )

    assert _undo(client, species_answer).status_code == 200
    assert refreshed == []

    assert _undo(client, box_answer).status_code == 200
    assert refreshed == [[(image, ids[0])]]
    assert "bbox_correction" not in _current(ids[0])
