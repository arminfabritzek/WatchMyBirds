"""Characterization tests for the index (dashboard ``/``) route.

These pin the *current* behavior of ``index_route`` before it is extracted
from the ``create_web_interface`` factory closure in ``web/web_interface.py``
into ``web/blueprints/index.py``. They build the real app via
``create_web_interface`` and seed a local SQLite DB, mirroring
``tests/test_surface_routes_local_db.py`` and ``tests/test_gallery_blueprint.py``.

The dashboard renders ``stream.html`` with many image-dependent template
context vars. The asset-stripped test repo cannot fully exercise those images,
so instead of asserting on rendered HTML these tests capture the *render
context* (by patching ``render_template``) and assert on the structure of the
context dict the route builds. That is the contract the extraction must
preserve byte-for-byte.
"""

from __future__ import annotations

import re
from contextlib import nullcontext
from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from flask import Flask
from flask.testing import FlaskClient

import config
from utils import path_manager
from utils.db import connection as db_connection
from utils.db import insert_classification, insert_detection, insert_image


def _reset_test_config(monkeypatch, tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    monkeypatch.setenv("OUTPUT_DIR", str(output_dir))
    monkeypatch.setenv("EDIT_PASSWORD", "test-password")
    config._CONFIG = None
    db_connection._schema_initialized_paths.clear()
    path_manager._instance = None
    return output_dir


def _seed_detection(
    conn,
    *,
    filename: str,
    timestamp: str,
    species: str,
    review_status: str = "confirmed_bird",
    detection_status: str = "active",
    decision_state: str | None = None,
    score: float = 0.95,
    bbox: tuple[float, float, float, float] = (0.18, 0.16, 0.22, 0.24),
) -> int:
    insert_image(
        conn,
        {
            "filename": filename,
            "timestamp": timestamp,
            "source_id": 1,
            "content_hash": f"hash-{filename}",
        },
    )
    conn.execute(
        "UPDATE images SET review_status = ? WHERE filename = ?",
        (review_status, filename),
    )
    detection_id = insert_detection(
        conn,
        {
            "image_filename": filename,
            "bbox_x": bbox[0],
            "bbox_y": bbox[1],
            "bbox_w": bbox[2],
            "bbox_h": bbox[3],
            "od_class_name": "bird",
            "od_confidence": 0.93,
            "od_model_id": "yolo-test",
            "created_at": timestamp,
            "score": score,
            "decision_state": decision_state,
            "decision_level": "species",
            "thumbnail_path": filename.replace(".jpg", "_crop_1.webp"),
        },
    )
    conn.execute(
        "UPDATE detections SET status = ? WHERE detection_id = ?",
        (detection_status, detection_id),
    )
    insert_classification(
        conn,
        {
            "detection_id": detection_id,
            "cls_class_name": species,
            "cls_confidence": 0.97,
            "cls_model_id": "cls-test",
            "rank": 1,
            "created_at": timestamp,
        },
    )
    conn.commit()
    return detection_id


@pytest.fixture
def local_db_app(monkeypatch, tmp_path):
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
        from web.web_interface import create_web_interface

        app = create_web_interface(detection_manager)
        app.config["TESTING"] = True
        yield app


def _build_species_board() -> None:
    """Write the nightly Best of Species snapshot for the current database."""
    from core import species_board_snapshot

    species_board_snapshot.refresh()


@pytest.fixture
def seeded_client(local_db_app):
    today_iso = datetime.now().strftime("%Y-%m-%d")
    today_prefix = today_iso.replace("-", "")

    with db_connection.closing_connection() as conn:
        _seed_detection(
            conn,
            filename=f"{today_prefix}_120000_stream.jpg",
            timestamp=f"{today_prefix}_120000",
            species="Parus_major",
            review_status="confirmed_bird",
            decision_state="confirmed",
            score=0.98,
        )
        _seed_detection(
            conn,
            filename=f"{today_prefix}_121000_anchor.jpg",
            timestamp=f"{today_prefix}_121000",
            species="Pica_pica",
            review_status="confirmed_bird",
            decision_state="confirmed",
            score=0.96,
        )
    _build_species_board()

    with local_db_app.test_client() as client:
        with client.session_transaction() as session:
            session["authenticated"] = True
        yield client, today_iso


# The full set of template context keys the dashboard contract guarantees.
_EXPECTED_CONTEXT_KEYS = {
    "title",
    "current_path",
    "visual_summary",
    "today_visitors_board",
    "today_visitors_modal_dets",
    "dashboard_stats",
    "image_width",
    "today_iso",
    "best_species_board",
    "best_species_preview",
    "best_species_modal_dets",
}


def _capture_index_context(client, path="/"):
    """Hit ``/`` while capturing the kwargs passed to ``render_template``.

    Patches the ``render_template`` symbol on whichever module currently owns
    ``index_route`` so the test is agnostic to where the route lives (factory
    today, blueprint after extraction).
    """
    captured = {}

    def _fake_render(template_name, **context):
        captured["template"] = template_name
        captured["context"] = context
        return "OK"

    # Patch render_template at its source in flask so it is intercepted no
    # matter which module imported it.
    import flask

    targets = ["web.web_interface.render_template"]
    try:
        import web.blueprints.index as _index_mod  # noqa: F401

        targets.append("web.blueprints.index.render_template")
    except ImportError:
        pass

    from contextlib import ExitStack

    with ExitStack() as stack:
        patched_any = False
        for target in targets:
            try:
                stack.enter_context(patch(target, _fake_render))
                patched_any = True
            except (AttributeError, ModuleNotFoundError):
                continue
        if not patched_any:
            stack.enter_context(patch.object(flask, "render_template", _fake_render))
        resp = client.get(path)
    return resp, captured


def test_index_route_returns_200(seeded_client):
    client, _ = seeded_client
    resp = client.get("/")
    assert resp.status_code == 200


def test_index_renders_stream_template_with_expected_context_keys(seeded_client):
    client, today_iso = seeded_client
    resp, captured = _capture_index_context(client)

    assert resp.status_code == 200
    assert captured["template"] == "stream.html"

    context = captured["context"]
    missing = _EXPECTED_CONTEXT_KEYS - set(context)
    assert not missing, f"index context dropped keys: {sorted(missing)}"

    assert context["current_path"] == "/"
    assert context["today_iso"] == today_iso
    assert context["image_width"] == 150


def test_page_opens_in_the_format_of_the_camera(seeded_client, monkeypatch):
    from web.blueprints import index

    client, _ = seeded_client
    manager = index._detection_manager
    for frame, aspect in ((np.zeros((3, 4, 3)), 1.333333), (None, None)):
        monkeypatch.setattr(manager, "get_display_frame", lambda frame=frame: frame)
        _, captured = _capture_index_context(client)
        assert captured["context"]["live_aspect"] == aspect


def test_index_context_collection_shapes(seeded_client):
    client, _ = seeded_client
    _, captured = _capture_index_context(client)
    context = captured["context"]

    # The four board/list payloads are always lists.
    for key in (
        "visual_summary",
        "best_species_preview",
        "best_species_modal_dets",
        "today_visitors_modal_dets",
    ):
        assert isinstance(context[key], list), f"{key} should be a list"

    # The two species boards are dicts with featured/grid sections.
    for key in ("today_visitors_board", "best_species_board"):
        board = context[key]
        assert isinstance(board, dict)
        assert "featured" in board and "grid" in board

    # dashboard_stats carries the live counters the header ticker reads.
    stats = context["dashboard_stats"]
    assert isinstance(stats, dict)
    for stat_key in ("total_species", "today_visits"):
        assert stat_key in stats


def test_homepage_does_not_fetch_retired_widget_history(
    seeded_client: tuple[FlaskClient, str],
) -> None:
    from web.services import db_service

    client, _ = seeded_client
    with patch.object(
        db_service,
        "fetch_detections_last_24h",
        side_effect=AssertionError("retired widget"),
    ) as retired:
        response = client.get("/")
    assert response.status_code == 200
    assert retired.call_count == 0


def test_index_title_reflects_today_observation_count(seeded_client):
    client, _ = seeded_client
    _, captured = _capture_index_context(client)
    title = captured["context"]["title"]

    assert title.startswith("Live • ")
    assert title.endswith("Observations Today")


def test_modal_rows_carry_the_image_filename(seeded_client):
    """Every modal row must name its source image.

    ``bird_editor_toolbar.html`` renders ``data-filename`` from
    ``image_filename``/``original_name``, and ``bird_editor.js`` posts that
    value to ``/api/labels/answer``. A row without it renders an empty
    attribute, so confirming a species from the dashboard fails with
    "filename required" while the same bird works from the gallery.
    """
    client, _ = seeded_client
    _, captured = _capture_index_context(client)
    context = captured["context"]

    checked = 0
    for key in (
        "visual_summary",
        "today_visitors_modal_dets",
        "best_species_modal_dets",
    ):
        for row in context[key]:
            name = str(row.get("original_name") or row.get("image_filename") or "")
            assert name.strip(), (
                f"{key} row for detection {row.get('detection_id')} carries no "
                "image filename, so its editor cannot save"
            )
            checked += 1

    assert checked, "fixture produced no modal rows to check"


def test_homepage_shows_current_answers_for_stored_photos_and_siblings(
    seeded_client,
) -> None:
    from core.human_label_core import HumanAnswer, LabelProvenance, record_human_answer

    client, _ = seeded_client
    _, captured = _capture_index_context(client)
    row = captured["context"]["visual_summary"][0]
    detection_id = row["detection_id"]
    with db_connection.closing_connection() as conn:
        filename = conn.execute(
            "SELECT image_filename FROM detections WHERE detection_id = ?",
            (detection_id,),
        ).fetchone()[0]
    provenance = LabelProvenance(
        "test-station", "test", "normal_correction", "watchmybirds_ui"
    )

    _capture_index_context(client, "/homepage/archive")
    for species in (row["species_key"], "Cyanistes_caeruleus"):
        with db_connection.closing_connection() as conn:
            record_human_answer(
                conn,
                HumanAnswer(
                    filename,
                    detection_id=detection_id,
                    object_bird_presence="present",
                    species_identity="confirmed",
                    species_key=species,
                    bbox_quality="suitable",
                ),
                provenance,
            )
            conn.commit()
        if species != row["species_key"]:
            # A relabeled photo joins its new species with the next nightly run.
            _build_species_board()
        checked = []
        for path in ("/", "/homepage/archive"):
            response, captured = _capture_index_context(client, path)
            assert response.status_code == 200
            for key in (
                "visual_summary",
                "today_visitors_modal_dets",
                "best_species_modal_dets",
            ):
                for item in captured["context"][key]:
                    for candidate in (item, *item.get("siblings", [])):
                        if candidate.get("detection_id") == detection_id:
                            checked.append(candidate)
                            assert candidate["human_review_state"] in {
                                "confirmed",
                                "corrected",
                            }
                            assert candidate["human_species_key"] == species
                            assert candidate["human_bbox_verdict"] == "suitable"
                            assert candidate["needs_review"] is False
        assert len(checked) >= 4


def _no_archive_ranking():
    return patch(
        "core.species_board_snapshot.fetch_species_board_snapshot",
        side_effect=AssertionError("archive ranking during a page load"),
    )


@pytest.mark.parametrize("empty_batch", [False, True])
def test_archive_only_hydrates_visible_frame_companions(
    local_db_app: Flask, empty_batch: bool
) -> None:
    from web.services import gallery_service

    with db_connection.closing_connection() as conn:
        for index in range(25):
            _seed_detection(
                conn,
                filename=f"20200101_120000_{index}.jpg",
                timestamp="20200101_120000",
                species="Parus_major",
                decision_state="confirmed",
            )
    _build_species_board()
    with (
        local_db_app.test_client() as client,
        patch.object(
            gallery_service,
            "get_sibling_detections_batch",
            **(
                {"return_value": {}}
                if empty_batch
                else {"wraps": gallery_service.get_sibling_detections_batch}
            ),
        ) as batch,
        patch.object(
            gallery_service,
            "get_sibling_detections",
            wraps=gallery_service.get_sibling_detections,
        ) as single,
        _no_archive_ranking(),
    ):
        with client.session_transaction() as session:
            session["authenticated"] = True
        for _ in range(2):
            response, captured = _capture_index_context(client, "/homepage/archive")
            assert response.status_code == 200
            context = captured["context"]
            modals = context["best_species_modal_dets"]
            frames = context["best_species_board"]["featured"][0]["story_frames"]
            assert {row["detection_id"] for row in modals} == {
                row["detection_id"] for row in frames
            }
            assert len(modals) == 4
            assert all(
                len(row["siblings"]) == (0 if empty_batch else 1) for row in modals
            )
            assert len(batch.call_args.args[0]) == 4
        assert batch.call_count == 2  # Current companions on each response.
        assert single.call_count == 0


def test_homepage_does_not_wait_for_the_archive(
    seeded_client: tuple[FlaskClient, str],
) -> None:
    client, _ = seeded_client
    species_board = client.application.extensions["species_board"]
    with (
        _no_archive_ranking() as ranking,
        patch.object(
            species_board, "load_board", side_effect=AssertionError("board")
        ) as board,
    ):
        response = client.get("/")
    assert response.status_code == 200
    assert b"Loading your archive" in response.data
    assert b"total: 2," in response.data
    assert ranking.call_count == board.call_count == 0


def test_homepage_total_waits_for_the_first_nightly_snapshot(
    local_db_app: Flask,
) -> None:
    today = datetime.now().strftime("%Y%m%d")
    with db_connection.closing_connection() as conn:
        _seed_detection(
            conn,
            filename=f"{today}_120000_first.jpg",
            timestamp=f"{today}_120000",
            species="Parus_major",
            decision_state="confirmed",
        )
    with local_db_app.test_client() as client:
        response = client.get("/")
    assert response.status_code == 200
    assert b"total: null," in response.data


def test_archive_total_counts_stored_and_today_species(
    seeded_client: tuple[FlaskClient, str],
) -> None:
    client, today_iso = seeded_client
    today = today_iso.replace("-", "")
    with db_connection.closing_connection() as conn:
        _seed_detection(
            conn,
            filename=f"{today}_130000_new.jpg",
            timestamp=f"{today}_130000",
            species="Sitta_europaea",
            decision_state="confirmed",
        )
    assert b"total: 3," in client.get("/").data
    with _no_archive_ranking():
        response = client.get("/homepage/archive")
    assert response.status_code == 200
    assert b'data-total-species="3"' in response.data
    assert response.headers["Cache-Control"] == "no-store"


def test_archive_failure_is_retryable_without_breaking_homepage(
    seeded_client: tuple[FlaskClient, str],
) -> None:
    client, _ = seeded_client
    species_board = client.application.extensions["species_board"]
    with patch.object(
        species_board, "load_board", side_effect=RuntimeError("temporary DB error")
    ):
        assert client.get("/").status_code == 200
        assert client.get("/homepage/archive").status_code == 503
    assert client.get("/homepage/archive").status_code == 200


def test_first_start_shows_starred_species_and_requests_one_snapshot(
    local_db_app: Flask,
) -> None:
    from web.services.species_board_service import SpeciesBoardService

    with db_connection.closing_connection() as conn:
        starred = _seed_detection(
            conn,
            filename="20200101_120000_magpie.jpg",
            timestamp="20200101_120000",
            species="Pica_pica",
            decision_state="confirmed",
        )
        _seed_detection(
            conn,
            filename="20200101_130000_tit.jpg",
            timestamp="20200101_130000",
            species="Parus_major",
            decision_state="confirmed",
        )
        conn.execute(
            "UPDATE detections SET is_favorite = 1 WHERE detection_id = ?", (starred,)
        )
        conn.commit()
    requests: list[str] = []
    local_db_app.extensions["species_board"] = SpeciesBoardService(
        request_rebuild=lambda: requests.append("snapshot")
    )
    with local_db_app.test_client() as client:
        for _ in range(2):
            response, captured = _capture_index_context(client, "/homepage/archive")
            assert response.status_code == 200
            board = captured["context"]["best_species_board"]
            cards = board["featured"] + board["grid"]
            assert [card["species_key"] for card in cards] == ["Pica_pica"]
            assert cards[0]["detection_id"] == starred
            assert captured["context"]["best_species_preparing"] is False
    assert requests == ["snapshot"]


def test_first_start_without_stars_says_the_board_is_being_prepared(
    local_db_app: Flask,
) -> None:
    from web.services.species_board_service import SpeciesBoardService

    with db_connection.closing_connection() as conn:
        _seed_detection(
            conn,
            filename="20200101_120000_tit.jpg",
            timestamp="20200101_120000",
            species="Parus_major",
            decision_state="confirmed",
        )
    local_db_app.extensions["species_board"] = SpeciesBoardService(
        request_rebuild=lambda: None
    )
    with local_db_app.test_client() as client:
        html = client.get("/homepage/archive").get_data(as_text=True)
    assert "Best of Species is being prepared" in html
    assert "data-homepage-archive-modals" in html
    assert "data-total-species" not in html


def test_manual_archive_photo_has_a_shared_editable_dialog(local_db_app: Flask) -> None:
    with db_connection.closing_connection() as conn:
        filename = "20200101_120000_manual.jpg"
        conn.execute(
            "INSERT INTO images(filename,timestamp) VALUES (?, '20200101_120000')",
            (filename,),
        )
        conn.execute(
            """INSERT INTO manual_objects(image_filename,bbox_x,bbox_y,bbox_w,bbox_h,
            species_key,species_state,created_at,updated_at)
            VALUES (?,.1,.1,.3,.3,'Picus_viridis','identified','now','now')""",
            (filename,),
        )
        conn.commit()
    _build_species_board()
    with local_db_app.test_client() as client:
        with client.session_transaction() as session:
            session["authenticated"] = True
        response, captured = _capture_index_context(client, "/homepage/archive")
        assert response.status_code == 200
        row = captured["context"]["best_species_modal_dets"][0]
        assert row["manual_object_id"] == 1
        assert row["object_kind"] == "manual"
        assert row["detection_id"] == -1
        html = client.get("/homepage/archive").get_data(as_text=True)
        assert 'id="modal-stream-best--1"' in html
        assert 'data-bs-target="#modal-stream-best--1"' in html


def test_todays_visitors_include_a_bird_added_by_hand(seeded_client) -> None:
    """A manual bird next to a detection is a visit of its own species today."""
    from web.services.filter_service import FilterContext, resolve_filtered_ids

    client, today_iso = seeded_client
    filename = f"{today_iso.replace('-', '')}_120000_stream.jpg"
    with db_connection.closing_connection() as conn:
        conn.execute(
            """INSERT INTO manual_objects(image_filename,bbox_x,bbox_y,bbox_w,bbox_h,
            species_key,species_state,created_at,updated_at)
            VALUES (?,.6,.6,.1,.1,'Cyanistes_caeruleus','identified','now','now')""",
            (filename,),
        )
        conn.commit()

    _, captured = _capture_index_context(client)
    context = captured["context"]
    board = context["today_visitors_board"]
    tiles = {item["species_key"]: item for item in board["featured"] + board["grid"]}
    assert set(tiles) == {"Parus_major", "Pica_pica", "Cyanistes_caeruleus"}
    assert tiles["Cyanistes_caeruleus"]["detection_id"] == -1
    assert context["dashboard_stats"]["today_visits"] == 3
    assert context["title"] == "Live • 3 Observations Today"
    manual_tile = next(d for d in context["visual_summary"] if d["detection_id"] == -1)
    # The tile's dialog must open the manual object, never a synthetic detection.
    assert manual_tile["manual_object_id"] == 1
    assert manual_tile["object_key"] == "manual:1"
    assert manual_tile["object_kind"] == "manual"

    # Batch actions on the day gallery still select detector objects only.
    selection = resolve_filtered_ids(
        FilterContext(surface="gallery", date=today_iso, min_score=0.0)
    )
    assert selection.detection_ids
    assert all(det_id > 0 for det_id in selection.detection_ids)

    gallery = client.get(f"/gallery/{today_iso}")
    assert gallery.status_code == 200
    html = gallery.get_data(as_text=True)
    assert 'data-modal-target="#modal-obs3--1"' in html
    assert "Species 0/0" not in html
    # Tiles of a hand-added bird offer no detection-only actions.
    stream = client.get("/").get_data(as_text=True)
    # The detail modal's editor rail keeps its controls and disables them per
    # active box in JavaScript, so only the tile toolbox markup is checked.
    tile_action = re.compile(
        r'(class="wm-toolbox__btn[^"]*"\s*|role="menuitem" )'
        r'data-action="(favorite|move-trash|change-species)" data-detection-id="-1"'
    )
    for page in (html, stream):
        assert 'data-detection-id="-1"' in page
        assert not tile_action.search(page)
