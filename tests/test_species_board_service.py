"""Best of Species combines the nightly snapshot with live stars and checks."""

from __future__ import annotations

import json
import random
import threading
from pathlib import Path

import pytest

from core import species_board_snapshot
from core.human_label_core import HumanAnswer, LabelProvenance, record_human_answer
from tests.labeling_helpers import _reset_test_config
from tests.test_index_blueprint import _seed_detection
from utils.db.connection import closing_connection
from web import view_helpers
from web.services.species_board_service import SpeciesBoardService


@pytest.fixture
def station(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _reset_test_config(monkeypatch, tmp_path)


def _seed(species: str, count: int, *, first_hour: int = 0) -> list[int]:
    with closing_connection() as conn:
        return [
            _seed_detection(
                conn,
                filename=f"20260101_{species}_{first_hour + i:02}.jpg",
                timestamp=f"20260101_{first_hour + i:02}0000",
                species=species,
                decision_state="confirmed",
                score=0.99 - i * 0.01,
            )
            for i in range(count)
        ]


def _star(detection_id: int, value: int = 1) -> None:
    with closing_connection() as conn:
        conn.execute(
            "UPDATE detections SET is_favorite = ? WHERE detection_id = ?",
            (value, detection_id),
        )
        conn.commit()


def _confirm(detection_id: int, species: str) -> None:
    with closing_connection() as conn:
        filename = conn.execute(
            "SELECT image_filename FROM detections WHERE detection_id = ?",
            (detection_id,),
        ).fetchone()[0]
        record_human_answer(
            conn,
            HumanAnswer(
                filename,
                detection_id=detection_id,
                species_identity="confirmed",
                species_key=species,
            ),
            LabelProvenance(
                "synthetic", "test", "normal_correction", "watchmybirds_ui"
            ),
        )
        conn.commit()


def _board(service: SpeciesBoardService | None = None, **options: object):
    return (service or SpeciesBoardService(request_rebuild=lambda: None)).load_board(
        rng=random.Random(1), **options
    )


def _species(board) -> list[str]:
    return [pool["species_key"] for pool in board.pools]


def test_a_new_star_leads_its_species_although_the_night_did_not_store_it(
    station: None,
) -> None:
    photos = _seed("Parus_major", 25)
    species_board_snapshot.refresh()
    _star(photos[-1])  # The lowest ranked photo, outside the stored 20.

    board = _board()
    rendered = view_helpers.render_best_species_board(board.pools)

    assert _species(board) == ["Parus_major"]
    assert board.pools[0]["is_favorite_available"] is True
    assert rendered["featured"][0]["primary_detection"]["detection_id"] == photos[-1]


def test_a_first_star_puts_its_species_on_the_board_at_once(station: None) -> None:
    _seed("Parus_major", 5)
    _seed("Pica_pica", 1, first_hour=8)
    species_board_snapshot.refresh()
    assert _species(_board()) == ["Parus_major", "Pica_pica"]

    (new_species,) = _seed("Sitta_europaea", 1, first_hour=10)
    _star(new_species)
    board = _board(today_last_seen={"Sitta_europaea": "20260101_100000"})

    assert _species(board) == ["Sitta_europaea"]
    assert board.pools[0]["visit_count"] == 0
    assert board.pools[0]["last_seen_timestamp"] == "20260101_100000"


def test_losing_the_last_star_drops_a_species_unless_confirmed(station: None) -> None:
    (magpie,) = _seed("Pica_pica", 1)
    (nuthatch,) = _seed("Sitta_europaea", 1, first_hour=2)
    _seed("Parus_major", 4, first_hour=4)
    _star(magpie)
    _star(nuthatch)
    _confirm(nuthatch, "Sitta_europaea")
    species_board_snapshot.refresh()
    assert sorted(_species(_board())) == ["Pica_pica", "Sitta_europaea"]

    _star(magpie, 0)
    _star(nuthatch, 0)

    assert _species(_board()) == ["Sitta_europaea"]


def test_species_whose_stored_photos_are_gone_are_replaced(station: None) -> None:
    species = [f"Species_{index:02}" for index in range(20)]
    photos = {
        key: _seed(key, 1, first_hour=hour)[0] for hour, key in enumerate(species)
    }
    for key in species:
        _confirm(photos[key], key)
    species_board_snapshot.refresh()
    gone = species[:8]  # More than the spare species drawn with the first batch.
    with closing_connection() as conn:
        conn.executemany(
            "UPDATE detections SET status = 'rejected' WHERE detection_id = ?",
            [(photos[key],) for key in gone],
        )
        conn.commit()

    assert sorted(_species(_board())) == species[8:]


def test_without_stars_or_confirmations_the_most_visited_species_lead(
    station: None,
) -> None:
    _seed("Pica_pica", 1)
    _seed("Parus_major", 3, first_hour=2)
    species_board_snapshot.refresh()

    assert _species(_board()) == ["Parus_major", "Pica_pica"]


def test_starred_species_rotate_between_loads(station: None) -> None:
    starred = ["Pica_pica", "Sitta_europaea", "Erithacus_rubecula", "Turdus_merula"]
    _seed("Parus_major", 6)
    for hour, key in enumerate(starred, start=8):
        _star(_seed(key, 1, first_hour=hour)[0])
    species_board_snapshot.refresh()
    service = SpeciesBoardService(request_rebuild=lambda: None)

    drawn = {
        frozenset(_species(service.load_board(rng=random.Random(seed), limit=2)))
        for seed in range(40)
    }

    assert all(len(pair) == 2 and pair <= set(starred) for pair in drawn)
    assert len(drawn) > 1


def test_the_favorites_row_rechecks_each_star(station: None) -> None:
    first, second = _seed("Pica_pica", 2)
    _star(first)
    _star(second)
    service = SpeciesBoardService(request_rebuild=lambda: None)
    starred = _board(service).starred
    _star(second, 0)

    assert [row["detection_id"] for row in service.starred_photos(starred)] == [first]


def test_a_missing_snapshot_is_requested_once_per_retry_window() -> None:
    now = [0.0]
    requests: list[float] = []
    service = SpeciesBoardService(
        load_snapshot=lambda: None,
        request_rebuild=lambda: requests.append(now[0]),
        clock=lambda: now[0],
    )

    assert service.species_keys() is None
    now[0] = 899.0
    assert service.species_keys() is None
    now[0] = 900.0
    service.snapshot()

    assert requests == [0.0, 900.0]


def test_a_failing_request_does_not_break_the_page() -> None:
    def fail() -> None:
        raise RuntimeError("hub unavailable")

    service = SpeciesBoardService(load_snapshot=lambda: None, request_rebuild=fail)

    assert service.snapshot() is None


def test_snapshot_file_round_trips_and_rejects_damage(
    station: None, tmp_path: Path
) -> None:
    _seed("Parus_major", 2)
    path = tmp_path / "board.json"
    assert species_board_snapshot.load(path) is None

    assert species_board_snapshot.refresh(path) == {"species": 1, "photos": 2}
    stored = species_board_snapshot.load(path)
    assert stored is not None
    assert stored["species"][0]["species_key"] == "Parus_major"
    assert list(path.parent.glob("*.tmp")) == []
    assert all(":" in key for key in stored["species"][0]["frames"])

    for damage in (
        "{",
        json.dumps({**stored, "version": 0}),
        json.dumps({**stored, "species": [{"species_key": "Parus_major"}]}),
    ):
        path.write_text(damage, encoding="utf-8")
        assert species_board_snapshot.load(path) is None


def test_a_replaced_database_does_not_reuse_the_old_photo_keys(station: None) -> None:
    import os
    import shutil

    from config import get_config

    _seed("Parus_major", 1)
    species_board_snapshot.refresh()
    assert species_board_snapshot.load() is not None
    database = Path(get_config()["OUTPUT_DIR"]) / "images.db"
    shutil.copy(database, database.with_suffix(".restored"))
    os.replace(database.with_suffix(".restored"), database)

    assert species_board_snapshot.load() is None


def test_nightly_job_writes_the_snapshot_without_waiting_for_the_night(
    station: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from web.services.nightly_jobs import SpeciesBoardJob

    _seed("Parus_major", 1)
    reported: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        "web.services.nightly_jobs.species_board_job.update_progress",
        lambda name, progress: reported.append((name, progress)),
    )
    job = SpeciesBoardJob()

    assert job.requires_night_pause is False
    assert job.run(threading.Event(), "test") == 0
    assert reported == [("species_board", {"species": 1, "photos": 1})]
    assert species_board_snapshot.load() is not None


def test_a_board_without_snapshot_starts_the_registered_job(station: None) -> None:
    from web.services import nightly_job_hub
    from web.services.nightly_jobs import SpeciesBoardJob

    _seed("Parus_major", 1)
    nightly_job_hub.register_job(SpeciesBoardJob())
    try:
        board = _board(SpeciesBoardService())
        nightly_job_hub._registry["species_board"].thread.join(timeout=10)
        status = nightly_job_hub.status("species_board")
    finally:
        nightly_job_hub.unregister_job("species_board")

    assert board.preparing
    assert status is not None
    assert (status["last_reason"], status["last_result"]) == (
        "snapshot missing",
        "succeeded",
    )
    assert status["progress"] == {"species": 1, "photos": 1}
    assert _board().species_keys == {"Parus_major"}
