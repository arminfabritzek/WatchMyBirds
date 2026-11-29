"""The nightly Best of Species snapshot and the live reads a page load uses."""

from pathlib import Path

import pytest

from core.human_label_core import HumanAnswer, LabelProvenance, record_human_answer
from tests.labeling_helpers import _reset_test_config
from tests.test_index_blueprint import _seed_detection
from utils.db.connection import closing_connection
from utils.db.detections import (
    fetch_observations_by_keys,
    fetch_species_board_snapshot,
    fetch_starred_observations,
)

_PROVENANCE = LabelProvenance(
    "synthetic", "test", "normal_correction", "watchmybirds_ui"
)


def test_snapshot_counts_every_species_and_visits_keep_the_invalid_time_fallback(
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
        snapshot = fetch_species_board_snapshot(
            conn, frames_per_species=2, visited_limit=1
        )

    assert {entry["species_key"]: entry["visit_count"] for entry in snapshot} == {
        "Parus_major": 2,
        "Pica_pica": 2,
        "Picus_viridis": 1,
    }
    assert [entry["visit_rank"] for entry in snapshot] == [1, 2, 3]
    # Only the most visited species keeps photos while nobody starred or confirmed.
    assert [len(entry["frames"]) for entry in snapshot] == [2, 0, 0]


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


def test_snapshot_keeps_starred_then_person_checked_photos_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _reset_test_config(monkeypatch, tmp_path)
    with closing_connection() as conn:
        _seed_visits(conn, "Parus_major", 5, 0)
        starred = _seed_visits(conn, "Pica_pica", 2, 6)
        confirmed = _seed_visits(conn, "Sitta_europaea", 3, 9)
        _seed_visits(conn, "Picus_viridis", 1, 13)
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
            _PROVENANCE,
        )
        conn.commit()
        snapshot = {
            entry["species_key"]: entry
            for entry in fetch_species_board_snapshot(
                conn, frames_per_species=3, visited_limit=1
            )
        }

    assert snapshot["Pica_pica"]["frames"][0] == f"detection:{starred[1]}"
    assert snapshot["Sitta_europaea"]["frames"][0] == f"detection:{confirmed[2]}"
    assert len(snapshot["Parus_major"]["frames"]) == 3
    assert snapshot["Picus_viridis"]["frames"] == []
    assert {key: entry["confirmed"] for key, entry in snapshot.items()} == {
        "Parus_major": False,
        "Pica_pica": False,
        "Sitta_europaea": True,
        "Picus_viridis": False,
    }


def test_star_read_lists_only_starred_photos_the_species_pages_show(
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
        starred = fetch_starred_observations(conn)
        hydrated = fetch_observations_by_keys(
            conn, [row["object_key"] for row in starred], starred=True
        )
        plan = " ".join(
            str(row[-1])
            for row in conn.execute(
                "EXPLAIN QUERY PLAN SELECT detection_id FROM detections "
                "WHERE is_favorite != 0"
            )
        )

    assert sorted(row["detection_id"] for row in starred) == sorted(shown)
    assert unstarred not in {row["detection_id"] for row in starred}
    assert sorted(row["detection_id"] for row in hydrated) == sorted(shown)
    assert all(row.get("thumbnail_path_virtual") for row in hydrated)
    assert "idx_detections_favorite" in plan


def test_live_key_read_drops_removed_and_relabeled_photos(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _reset_test_config(monkeypatch, tmp_path)
    with closing_connection() as conn:
        kept, deleted, rejected, no_bird, relabeled = _seed_visits(
            conn, "Parus_major", 5, 0
        )
        keys = fetch_species_board_snapshot(conn)[0]["frames"]
        conn.execute("DELETE FROM detections WHERE detection_id = ?", (deleted,))
        conn.execute(
            "UPDATE detections SET status = 'rejected' WHERE detection_id = ?",
            (rejected,),
        )
        for detection_id, answer in (
            (no_bird, {"object_bird_presence": "absent"}),
            (
                relabeled,
                {"species_identity": "corrected", "species_key": "Cyanistes_caeruleus"},
            ),
        ):
            filename = conn.execute(
                "SELECT image_filename FROM detections WHERE detection_id = ?",
                (detection_id,),
            ).fetchone()[0]
            record_human_answer(
                conn,
                HumanAnswer(filename, detection_id=detection_id, **answer),
                _PROVENANCE,
            )
        conn.commit()
        rows = fetch_observations_by_keys(conn, [*keys, "detection:x", "other:1"])

    assert len(keys) == 5
    assert {row["detection_id"]: row["species_key"] for row in rows} == {
        kept: "Parus_major",
        relabeled: "Cyanistes_caeruleus",
    }
    assert {row["detection_id"]: row["person_checked"] for row in rows} == {
        kept: 0,
        relabeled: 1,
    }
