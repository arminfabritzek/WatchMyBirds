"""Homepage ranking preserves visit counts and reports the complete species total."""

from pathlib import Path

import pytest

from core.gallery_core import person_checked_photo_key
from core.human_label_core import HumanAnswer, LabelProvenance, record_human_answer
from tests.labeling_helpers import _reset_test_config
from tests.test_index_blueprint import _seed_detection
from utils.db.connection import closing_connection
from utils.db.detections import (
    fetch_favorite_sample,
    fetch_species_story_board_candidates,
)


def test_board_totals_precede_card_limit_and_visits_preserve_invalid_time_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _reset_test_config(monkeypatch, tmp_path)
    with closing_connection() as conn:
        examples = {
            "Parus_major": [
                "20260101_120000",
                "20260101_123000",
                "20260101_130001",
                "invalid",
            ],
            "Pica_pica": ["invalid", "invalid"],
            "Picus_viridis": ["20260101_120000"],
        }
        for species, timestamps in examples.items():
            for i, stamp in enumerate(timestamps):
                _seed_detection(
                    conn,
                    filename=f"20260101_120000_{species}_{i}.jpg",
                    timestamp=stamp,
                    species=species,
                    decision_state="confirmed",
                )
        rows = fetch_species_story_board_candidates(
            conn, total_limit=1, frames_per_species=2
        )
        assert len(rows) == 2
        assert {row["total_species_count"] for row in rows} == {3}
        all_rows = fetch_species_story_board_candidates(
            conn, total_limit=3, frames_per_species=1
        )
        assert {row["species_key"]: row["visit_count"] for row in all_rows} == {
            "Parus_major": 2,
            "Pica_pica": 2,
            "Picus_viridis": 1,
        }
        excluded = fetch_species_story_board_candidates(
            conn, excluded_species={"Pica_pica"}
        )
        assert {row["total_species_count"] for row in excluded} == {2}


def _seed_visits(conn, species: str, count: int, first_hour: int) -> list[int]:
    # One photo per hour keeps every photo a separate visit.
    return [
        _seed_detection(
            conn,
            filename=f"20260101_{species}_{i}.jpg",
            timestamp=f"20260101_{first_hour + i:02}0000",
            species=species,
            decision_state="confirmed",
            score=0.95 - i * 0.01,
        )
        for i in range(count)
    ]


def test_person_checked_species_and_photos_lead_while_total_counts_all(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _reset_test_config(monkeypatch, tmp_path)
    with closing_connection() as conn:
        _seed_visits(conn, "Parus_major", 5, 0)
        starred = _seed_visits(conn, "Pica_pica", 2, 6)
        confirmed = _seed_visits(conn, "Sitta_europaea", 3, 9)
        conn.execute(
            "UPDATE detections SET is_favorite = 1 WHERE detection_id = ?",
            (starred[1],),
        )
        record_human_answer(
            conn,
            HumanAnswer(
                image_filename="20260101_Sitta_europaea_2.jpg",
                detection_id=confirmed[2],
                species_identity="confirmed",
                species_key="Sitta_europaea",
            ),
            LabelProvenance(
                "synthetic", "test", "normal_correction", "watchmybirds_ui"
            ),
        )
        conn.commit()
        rows = fetch_species_story_board_candidates(
            conn, total_limit=2, frames_per_species=3
        )

    frames: dict[str, list[int]] = {}
    for row in rows:
        frames.setdefault(row["species_key"], []).append(row["detection_id"])
    assert list(frames) == ["Pica_pica", "Sitta_europaea"]
    assert frames["Pica_pica"][0] == starred[1]
    assert frames["Sitta_europaea"][0] == confirmed[2]
    assert {row["total_species_count"] for row in rows} == {3}
    assert [r["detection_id"] for r in rows if person_checked_photo_key(r)[1]] == [
        confirmed[2]
    ]
    flags = {
        row["species_key"]: (row["is_favorite_available"], row["human_confirmed"])
        for row in rows
    }
    assert flags == {"Pica_pica": (1, 0), "Sitta_europaea": (0, 1)}


def test_favorite_sample_lists_only_starred_photos_the_species_pages_show(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _reset_test_config(monkeypatch, tmp_path)
    with closing_connection() as conn:
        shown = _seed_visits(conn, "Parus_major", 3, 0)
        unstarred = _seed_visits(conn, "Pica_pica", 1, 6)[0]
        unresolved = _seed_detection(
            conn,
            filename="20260101_unresolved.jpg",
            timestamp="20260101_100000",
            species="Cyanocitta_cristata",
            decision_state="uncertain",
        )
        conn.executemany(
            "UPDATE detections SET is_favorite = 1 WHERE detection_id = ?",
            [(det_id,) for det_id in (*shown, unresolved)],
        )
        conn.commit()
        sample = fetch_favorite_sample(conn, limit=10)
        limited = fetch_favorite_sample(conn, limit=2)

    assert sorted(row["detection_id"] for row in sample) == sorted(shown)
    assert unstarred not in {row["detection_id"] for row in sample}
    assert len(limited) == 2
    assert all(row.get("thumbnail_path_virtual") for row in sample)


def test_more_starred_species_than_cards_rotate_between_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _reset_test_config(monkeypatch, tmp_path)
    starred_species = [
        "Pica_pica",
        "Sitta_europaea",
        "Erithacus_rubecula",
        "Turdus_merula",
    ]
    with closing_connection() as conn:
        _seed_visits(conn, "Parus_major", 6, 0)
        for hour, species in enumerate(starred_species, start=8):
            (det_id,) = _seed_visits(conn, species, 1, hour)
            conn.execute(
                "UPDATE detections SET is_favorite = 1 WHERE detection_id = ?",
                (det_id,),
            )
        conn.commit()
        drawn = {
            frozenset(
                row["species_key"]
                for row in fetch_species_story_board_candidates(
                    conn, total_limit=2, frames_per_species=1
                )
            )
            for _ in range(40)
        }

    assert all(len(pair) == 2 and pair <= set(starred_species) for pair in drawn)
    assert len(drawn) > 1
