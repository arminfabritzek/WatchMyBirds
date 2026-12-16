"""Personal photo scorer: method, decision, storage and nightly integration."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from core import photo_preference as pp
from scripts import aesthetic_tag_nightly as tagger
from utils.db.connection import _init_schema

MODEL = tagger.EMBEDDING_MODEL
NOW = datetime(2026, 12, 15, 3, tzinfo=UTC)


def unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def synthetic_set(
    *,
    groups: int,
    signal: float,
    seed: int = 0,
    per_group: int = 8,
) -> tuple[pp.TrainingSet, np.ndarray, np.ndarray]:
    """Groups of one favorite and ``per_group - 1`` others.

    Favorites lean along a hidden "taste" direction; the prompt direction is
    unrelated to it. Each group also has its own offset (species, light).
    """
    rng = np.random.default_rng(seed)
    taste = unit(rng.normal(size=pp.EMBEDDING_DIM))
    prompt = 100 * unit(rng.normal(size=pp.EMBEDDING_DIM)) * 0.05
    vectors, labels, group_ids, days = [], [], [], []
    for group in range(groups):
        offset = rng.normal(size=pp.EMBEDDING_DIM) * 0.5
        for member in range(per_group):
            favorite = member == 0
            vector = offset + rng.normal(size=pp.EMBEDDING_DIM) * 0.2
            if favorite:
                vector = vector + signal * taste
            vectors.append(unit(vector))
            labels.append(int(favorite))
            group_ids.append(group)
            days.append(f"202606{group % 28 + 1:02d}")
    data = pp.TrainingSet(
        detection_ids=np.arange(len(labels)),
        vectors=np.array(vectors),
        labels=np.array(labels),
        groups=np.array(group_ids),
        days=np.array(days),
    )
    return data, prompt, taste


# --- method ---------------------------------------------------------------------


def test_vectors_round_trip_as_compact_float16() -> None:
    vector = unit(np.arange(1, pp.EMBEDDING_DIM + 1, dtype=float))
    blob = pp.encode_vector(vector)
    assert len(blob) == 2 * pp.EMBEDDING_DIM
    assert np.allclose(pp.decode_vectors([blob, blob])[1], vector, atol=1e-3)
    with pytest.raises(ValueError):
        pp.encode_vector(np.zeros(3))


def test_learned_direction_finds_favorites_the_prompt_misses() -> None:
    data, prompt, _ = synthetic_set(groups=60, signal=0.6)
    evaluation = pp.cross_validate(data, prompt)

    assert evaluation.groups == 60
    assert evaluation.days == 28
    assert evaluation.personal["pair_auc"] > 0.8
    assert evaluation.prompt["pair_auc"] < 0.7
    assert evaluation.lower_bound > 0
    assert pp.decide(60, 60, 28, evaluation, currently_active=False)[0]


def test_without_a_taste_signal_the_gate_stays_closed() -> None:
    data, prompt, _ = synthetic_set(groups=60, signal=0.0, seed=3)
    evaluation = pp.cross_validate(data, prompt)

    passed, reason = pp.decide(60, 60, 28, evaluation, currently_active=False)
    assert not passed
    assert "not reliably better" in reason


def test_scorer_ranks_unseen_photos_and_stays_in_unit_range() -> None:
    data, prompt, taste = synthetic_set(groups=40, signal=0.6)
    scorer = pp.fit(data.vectors, data.labels, data.groups, prompt)
    plain = unit(np.ones(pp.EMBEDDING_DIM))
    liked = unit(plain + 0.6 * taste)

    values = scorer.score(np.array([plain, liked]))
    assert values[1] > values[0]
    assert np.all((values > 0) & (values < 1))


def test_fit_needs_both_favorites_and_comparisons() -> None:
    with pytest.raises(ValueError):
        pp.fit(
            np.eye(2, pp.EMBEDDING_DIM),
            np.array([1, 1]),
            np.array([0, 0]),
            np.ones(pp.EMBEDDING_DIM),
        )


@pytest.mark.parametrize(
    ("favorites", "groups", "days", "phrase"),
    [
        (pp.MIN_FAVORITES - 1, 99, 99, "favorites"),
        (99, pp.MIN_GROUPS - 1, 99, "species-days"),
        (99, 99, pp.MIN_DAYS - 1, "capture days"),
    ],
)
def test_minimum_counts_come_before_any_evaluation(
    favorites: int, groups: int, days: int, phrase: str
) -> None:
    data, prompt, _ = synthetic_set(groups=60, signal=0.6)
    evaluation = pp.cross_validate(data, prompt)
    passed, reason = pp.decide(
        favorites, groups, days, evaluation, currently_active=True
    )
    assert not passed
    assert phrase in reason


def test_active_scorer_has_hysteresis() -> None:
    weak = pp.Evaluation(
        favorites=80,
        groups=60,
        days=30,
        prompt={},
        personal={},
        mean_gain=0.01,
        gain_se=0.02,
    )
    assert weak.lower_bound < 0
    assert not pp.decide(80, 60, 30, weak, currently_active=False)[0]
    assert pp.decide(80, 60, 30, weak, currently_active=True)[0]
    worse = pp.Evaluation(80, 60, 30, {}, {}, mean_gain=-0.001, gain_se=0.02)
    assert not pp.decide(80, 60, 30, worse, currently_active=True)[0]


# --- station database ---------------------------------------------------------------


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    _init_schema(connection)
    yield connection
    connection.close()


def add_detection(
    conn: sqlite3.Connection,
    detection_id: int,
    *,
    day: str = "20260601",
    species: str = "Parus_major",
    favorite: bool = False,
    score: float | None = None,
    decision: str = "confirmed",
) -> None:
    filename = f"{day}_{detection_id:06d}_000000.jpg"
    conn.execute(
        "INSERT INTO images(filename, timestamp) VALUES (?, ?)",
        (filename, f"{day}_{detection_id % 24:02d}0000"),
    )
    conn.execute(
        """INSERT INTO detections(detection_id, image_filename, thumbnail_path,
               od_class_name, status, decision_state, decision_level, created_at,
               is_favorite, aesthetic_score, aesthetic_score_at,
               bbox_x, bbox_y, bbox_w, bbox_h)
           VALUES (?, ?, ?, 'bird', 'active', ?, 'species', ?, ?, ?, ?,
                   0.1, 0.1, 0.5, 0.5)""",
        (
            detection_id,
            filename,
            f"{filename[:-4]}_crop_1.webp",
            decision,
            f"{day[:4]}-{day[4:6]}-{day[6:]}T10:00:00+00:00",
            int(favorite),
            score,
            None if score is None else NOW.isoformat(),
        ),
    )
    conn.execute(
        """INSERT INTO classifications(detection_id, cls_class_name, rank, status)
           VALUES (?, ?, 1, 'active')""",
        (detection_id, species),
    )


def vector_for(detection_id: int, favorite: bool) -> np.ndarray:
    rng = np.random.default_rng(detection_id)
    base = rng.normal(size=pp.EMBEDDING_DIM) * 0.2
    base[0] += 1.0 if favorite else 0.0
    return unit(base)


def test_backlog_puts_training_photos_before_other_scored_photos(conn) -> None:
    add_detection(conn, 1, favorite=True)
    for detection_id in range(2, 30):
        add_detection(conn, detection_id)  # same species-day: comparisons
    add_detection(conn, 40, day="20260602", score=0.4)  # scored, no favorite
    add_detection(conn, 41, day="20260602", species="Pica_pica", score=0.2)
    add_detection(conn, 42, day="20260602", decision="uncertain", score=None)

    backlog = pp.embedding_backlog(conn, MODEL, 100)
    ids = [row["detection_id"] for row in backlog]

    training = ids[: 1 + pp.COMPARISONS_PER_GROUP]
    assert 1 in training
    assert set(training) <= set(range(1, 30))
    assert ids[len(training) :] == [41, 40]
    assert pp.backlog_counts(conn, MODEL) == {
        "training": 1 + pp.COMPARISONS_PER_GROUP,
        "scored": 2,
    }
    # The comparison sample is stable from night to night.
    assert ids == [
        row["detection_id"] for row in pp.embedding_backlog(conn, MODEL, 100)
    ]
    assert len(pp.embedding_backlog(conn, MODEL, 5)) == 5


def test_unreadable_crops_leave_the_backlog_but_never_train(conn) -> None:
    add_detection(conn, 1, favorite=True)
    add_detection(conn, 2)
    pp.store_missing(conn, 2, MODEL)
    pp.store_embedding(conn, 1, MODEL, vector_for(1, True), 0.3)

    assert pp.backlog_counts(conn, MODEL)["training"] == 0
    assert pp.load_training_set(conn, MODEL).detection_ids.size == 0


def test_features_follow_their_detection(conn) -> None:
    add_detection(conn, 1)
    pp.store_embedding(conn, 1, MODEL, vector_for(1, False), 0.25)
    assert (
        conn.execute("SELECT clip_prompt_score FROM detections").fetchone()[0] == 0.25
    )

    conn.execute("DELETE FROM detections WHERE detection_id = 1")
    assert conn.execute("SELECT COUNT(*) FROM photo_embeddings").fetchone()[0] == 0

    conn.commit()  # the pragma is ignored inside a transaction
    conn.execute("PRAGMA foreign_keys=OFF")
    add_detection(conn, 2)
    pp.store_embedding(conn, 2, MODEL, vector_for(2, False), 0.25)
    conn.execute("DELETE FROM detections WHERE detection_id = 2")
    assert pp.prune_orphan_embeddings(conn) == 1


def seed_station(conn: sqlite3.Connection, *, groups: int) -> None:
    """``groups`` species-days, each with one favorite and five others."""
    detection_id = 0
    start = datetime(2026, 5, 1)
    for group in range(groups):
        day = (start + timedelta(days=group)).strftime("%Y%m%d")
        for member in range(6):
            detection_id += 1
            favorite = member == 0
            add_detection(conn, detection_id, day=day, favorite=favorite, score=0.05)
            pp.store_embedding(
                conn, detection_id, MODEL, vector_for(detection_id, favorite), 0.05
            )


def prompt_direction() -> np.ndarray:
    # Unrelated to the favorites' first feature.
    direction = np.zeros(pp.EMBEDDING_DIM)
    direction[1] = 20.0
    return direction


def test_too_few_favorites_keep_the_prompt_pair(conn) -> None:
    seed_station(conn, groups=10)

    result = pp.update_scorer(conn, MODEL, prompt_direction, now=NOW)

    assert result["trained"] and not result["active"]
    assert f"10 of {pp.MIN_FAVORITES} favorites" in result["reason"]
    assert pp.active_scorer(conn) is None
    status = pp.preference_status(conn)
    assert status["phase"] == "collecting"
    assert status["favorites"] == 10
    # Unchanged favorites: nothing to do the next night.
    later = pp.update_scorer(conn, MODEL, prompt_direction, now=NOW + timedelta(days=1))
    assert not later["trained"]


def test_personal_scorer_takes_over_and_falls_back(conn) -> None:
    seed_station(conn, groups=45)
    calls: list[int] = []

    def direction() -> np.ndarray:
        calls.append(1)
        return prompt_direction()

    result = pp.update_scorer(conn, MODEL, direction, now=NOW)
    assert calls == [1]
    assert result["active"], result
    scorer = pp.active_scorer(conn)
    assert scorer is not None and scorer.label.startswith(pp.PERSONAL_PREFIX)
    # The owner sees "active" only once the scores were rewritten.
    assert pp.preference_status(conn)["phase"] == "testing"

    stats = pp.apply_scorer(conn, scorer, MODEL)
    assert stats == {"rescored": 270, "pending": 0}
    rows = conn.execute(
        """SELECT is_favorite, aesthetic_score, clip_prompt_score, aesthetic_scorer
           FROM detections"""
    ).fetchall()
    assert {row["aesthetic_scorer"] for row in rows} == {scorer.label}
    assert {row["clip_prompt_score"] for row in rows} == {0.05}
    favorite_mean = np.mean([r["aesthetic_score"] for r in rows if r["is_favorite"]])
    other_mean = np.mean([r["aesthetic_score"] for r in rows if not r["is_favorite"]])
    assert favorite_mean > other_mean
    # Applying the same scorer again rewrites nothing.
    assert pp.apply_scorer(conn, scorer, MODEL) == {"rescored": 0, "pending": 0}

    restored = pp.apply_scorer(conn, None, MODEL)
    assert restored["rescored"] == 270
    assert {
        (row[0], row[1])
        for row in conn.execute(
            "SELECT aesthetic_score, aesthetic_scorer FROM detections"
        )
    } == {(0.05, "prompt")}


def test_activation_waits_until_every_scored_photo_has_features(conn) -> None:
    seed_station(conn, groups=45)
    add_detection(conn, 999, day="20260901", score=0.5)

    result = pp.update_scorer(conn, MODEL, prompt_direction, now=NOW)

    assert result["passed"] and not result["active"]
    assert "waiting for features of 1 scored photos" in result["reason"]
    pp.store_embedding(conn, 999, MODEL, vector_for(999, False), 0.5)
    # A passed but waiting decision is checked again the next night.
    again = pp.update_scorer(conn, MODEL, prompt_direction, now=NOW + timedelta(days=1))
    assert again["active"]


def test_photos_without_features_lose_their_score_until_embedded(conn) -> None:
    seed_station(conn, groups=45)
    pp.update_scorer(conn, MODEL, prompt_direction, now=NOW)
    scorer = pp.active_scorer(conn)
    # A photo merged from a backup after activation, scored by the prompt pair.
    add_detection(conn, 999, day="20260901", score=0.5)

    assert pp.apply_scorer(conn, scorer, MODEL)["pending"] == 1
    row = conn.execute(
        """SELECT aesthetic_score, clip_prompt_score, aesthetic_scorer
           FROM detections WHERE detection_id = 999"""
    ).fetchone()
    assert tuple(row) == (None, 0.5, pp.PENDING_SCORER)
    assert [r["detection_id"] for r in pp.embedding_backlog(conn, MODEL, 10)] == [999]

    pp.apply_scorer(conn, None, MODEL)
    row = conn.execute(
        "SELECT aesthetic_score, aesthetic_scorer FROM detections WHERE detection_id = 999"
    ).fetchone()
    assert tuple(row) == (0.5, "prompt")


def test_active_scorer_retrains_at_most_weekly(conn) -> None:
    seed_station(conn, groups=45)
    pp.update_scorer(conn, MODEL, prompt_direction, now=NOW)
    conn.execute(
        "UPDATE detections SET is_favorite = 1 WHERE detection_id IN (2, 8, 14)"
    )

    assert not pp.update_scorer(
        conn, MODEL, prompt_direction, now=NOW + timedelta(days=6)
    )["trained"]
    assert pp.update_scorer(conn, MODEL, prompt_direction, now=NOW + timedelta(days=7))[
        "trained"
    ]


def test_ai_pick_floor_stays_on_the_prompt_scale(conn) -> None:
    add_detection(conn, 1, score=0.95)
    add_detection(conn, 2, score=0.95)
    # Personal scores are high, but only detection 1 passes the prompt floor.
    conn.execute(
        """UPDATE detections SET aesthetic_scorer = 'personal:1',
               clip_prompt_score = CASE detection_id WHEN 1 THEN 0.5 ELSE 0.01 END"""
    )
    stats = tagger.apply_auto_favorites(conn, "2026-01-01", dry_run=False)
    assert stats["total_tagged"] == 1
    assert (
        conn.execute(
            "SELECT detection_id FROM detections WHERE is_gallery_eligible = 1"
        ).fetchall()[0][0]
        == 1
    )
    # Scores written before this change count as prompt values.
    conn.execute(
        "UPDATE detections SET aesthetic_scorer = NULL, clip_prompt_score = NULL, "
        "is_gallery_eligible = 0"
    )
    assert (
        tagger.apply_auto_favorites(conn, "2026-01-01", dry_run=True)["total_tagged"]
        == 2
    )


# --- nightly integration -----------------------------------------------------------


def test_nightly_step_embeds_backlog_and_reports_scorer(
    conn, monkeypatch, tmp_path
) -> None:
    seed_station(conn, groups=45)
    conn.execute("DELETE FROM photo_embeddings WHERE detection_id IN (1, 2, 3)")
    crop = tmp_path / "crop.webp"
    crop.write_bytes(b"x")
    monkeypatch.setattr(
        tagger,
        "resolve_crop_path",
        lambda thumb, image: None if image.startswith("20260501_000003") else crop,
    )
    loads: list[int] = []

    def get_clip():
        loads.append(1)
        return "model", "preprocess", "text", "cpu"

    embedded: list[int] = []
    # A write transaction left open during inference blocks every other
    # writer of the station for the whole batch.
    locked_during_inference: list[bool] = []

    def fake_embed(model, preprocess, text, path: Path, device: str):
        locked_during_inference.append(conn.in_transaction)
        embedded.append(1)
        return 0.05, vector_for(len(embedded), favorite=len(embedded) == 1)

    monkeypatch.setattr(tagger, "embed_image", fake_embed)
    monkeypatch.setattr(tagger, "prompt_direction", lambda text: prompt_direction())

    label = tagger.run_personal_step(conn, get_clip, backfill_limit=10)

    assert len(embedded) == 2
    assert locked_during_inference == [False, False]
    assert (
        conn.execute(
            "SELECT length(vector) FROM photo_embeddings WHERE detection_id = 3"
        ).fetchone()[0]
        == 0
    )
    assert label.startswith(pp.PERSONAL_PREFIX)
    assert loads  # CLIP was needed for the backlog and the prompt direction
    # Next night: nothing to embed, nothing due, CLIP stays unloaded.
    loads.clear()
    assert tagger.run_personal_step(conn, get_clip, backfill_limit=10) == label
    assert loads == []


def test_write_scored_uses_the_active_scorer(conn) -> None:
    seed_station(conn, groups=45)
    pp.update_scorer(conn, MODEL, prompt_direction, now=NOW)
    scorer = pp.active_scorer(conn)
    add_detection(conn, 500, day="20261214")

    tagger.write_scored(conn, 500, 0.02, vector_for(500, True), scorer, NOW.isoformat())

    row = conn.execute(
        """SELECT aesthetic_score, clip_prompt_score, aesthetic_scorer, aesthetic_score_at
           FROM detections WHERE detection_id = 500"""
    ).fetchone()
    assert row["clip_prompt_score"] == 0.02
    assert row["aesthetic_scorer"] == scorer.label
    assert row["aesthetic_score"] == pytest.approx(
        scorer.score(vector_for(500, True))[0], rel=1e-3
    )
    assert row["aesthetic_score_at"] == NOW.isoformat()

    tagger.write_scored(conn, 500, 0.02, vector_for(500, True), None, NOW.isoformat())
    row = conn.execute(
        "SELECT aesthetic_score, aesthetic_scorer FROM detections WHERE detection_id = 500"
    ).fetchone()
    assert tuple(row) == (0.02, "prompt")


# --- owner choice, announcement and deletion delay ----------------------------------


def activate(conn: sqlite3.Connection, now: datetime = NOW) -> dict:
    seed_station(conn, groups=45)
    pp.update_scorer(conn, MODEL, prompt_direction, now=now)
    return pp.apply_current_scorer(conn, MODEL, now=now)


def test_switch_is_recorded_with_examples_and_announced(conn) -> None:
    assert pp.applied_scorer(conn) is None
    result = activate(conn)

    assert result["switched"] and result["rescored"] == 270
    state = pp.read_state(conn)
    assert state["applied"] == result["label"] == pp.active_scorer(conn).label
    assert state["switched_at"] == NOW.isoformat()
    assert pp.applied_scorer(conn).label == result["label"]
    examples = json.loads(state["examples"])
    assert 0 < len(examples) <= pp.NOTICE_EXAMPLES
    assert all(e["before"] != e["after"] for e in examples)

    notice = pp.switch_notice(conn, NOW + timedelta(days=1))
    assert notice is not None
    assert notice["examples"][0]["before"].startswith("/uploads/derivatives/thumbs/")
    assert pp.switch_notice(conn, NOW + timedelta(days=pp.NOTICE_DAYS + 1)) is None
    pp.dismiss_notice(conn, NOW + timedelta(hours=2))
    assert pp.switch_notice(conn, NOW + timedelta(days=1)) is None
    # A later run with the same scorer is not a new switch.
    assert not pp.apply_current_scorer(conn, MODEL, now=NOW + timedelta(days=1))[
        "switched"
    ]


def test_standard_choice_restores_now_and_stays_until_turned_back_on(conn) -> None:
    activate(conn)
    conn.execute("UPDATE detections SET is_gallery_eligible = 1 WHERE detection_id < 5")
    conn.commit()

    assert pp.choose_standard(conn, NOW + timedelta(hours=1)) == 270
    assert {
        tuple(row)
        for row in conn.execute(
            "SELECT aesthetic_score, aesthetic_scorer, is_gallery_eligible FROM detections"
        )
    } == {(0.05, "prompt", 0)}
    assert pp.active_scorer(conn) is None
    assert pp.read_state(conn)["picks_scorer"] == ""
    assert pp.preference_status(conn)["phase"] == "standard"
    assert pp.switch_notice(conn, NOW + timedelta(hours=2)) is None

    # The test still passes on later nights, but the station stays standard.
    later = NOW + timedelta(days=8)
    conn.execute("UPDATE detections SET is_favorite = 1 WHERE detection_id = 2")
    assert pp.update_scorer(conn, MODEL, prompt_direction, now=later)["passed"]
    assert pp.apply_current_scorer(conn, MODEL, now=later)["label"] == "prompt"

    pp.choose_personal(conn, later)
    result = pp.apply_current_scorer(conn, MODEL, now=later + timedelta(days=1))
    assert result["switched"]
    assert pp.read_state(conn)["switched_at"] == (later + timedelta(days=1)).isoformat()


def test_deletion_follows_a_new_scorer_only_from_the_next_night(conn) -> None:
    assert pp.deletion_uses_stored_scores(conn, NOW)
    activate(conn)
    assert not pp.deletion_uses_stored_scores(conn, NOW + timedelta(minutes=20))
    assert pp.deletion_uses_stored_scores(conn, NOW + timedelta(days=1))
    pp.choose_standard(conn, NOW + timedelta(minutes=30))
    assert pp.deletion_uses_stored_scores(conn, NOW + timedelta(minutes=40))


def test_a_switch_shortly_before_midnight_still_waits_for_the_next_night(
    conn,
) -> None:
    late = datetime(2026, 12, 15, 23, 50).astimezone()
    pp.write_state(
        conn, late, applied="personal:x", switched_at=late.isoformat(), choice="auto"
    )
    assert not pp.deletion_uses_stored_scores(conn, late + timedelta(minutes=20))
    assert pp.deletion_uses_stored_scores(conn, late + timedelta(hours=14))


def test_best_originals_keep_prompt_ranking_on_the_switch_day(conn) -> None:
    from core.best_originals import best_original_keys

    add_detection(conn, 1, score=0.9)
    add_detection(conn, 2, score=0.1)
    # The new scorer also made detection 1 an AI pick tonight.
    conn.execute(
        """UPDATE detections SET aesthetic_scorer = 'personal:x',
               is_gallery_eligible = detection_id = 1,
               clip_prompt_score = CASE detection_id WHEN 1 THEN 0.01 ELSE 0.5 END"""
    )
    today = datetime.now(UTC)
    pp.write_state(conn, today, applied="personal:x", switched_at=today.isoformat())
    assert best_original_keys(conn, 1) == {"detection:2"}

    yesterday = (today - timedelta(days=1)).isoformat()
    pp.write_state(conn, today, switched_at=yesterday)
    assert best_original_keys(conn, 1) == {"detection:1"}


def test_thinning_ranks_by_prompt_pair_on_the_switch_night(conn) -> None:
    from core import photo_thinning
    from utils.db.connection import get_or_create_default_source

    source = get_or_create_default_source(conn)
    add_detection(conn, 1, score=0.9)
    add_detection(conn, 2, score=0.1)
    conn.execute("UPDATE images SET source_id = ?", (source,))
    conn.execute(
        """UPDATE detections SET aesthetic_scorer = 'personal:x',
               is_gallery_eligible = detection_id = 1,
               clip_prompt_score = CASE detection_id WHEN 1 THEN 0.01 ELSE 0.5 END"""
    )

    def scores(stored: bool) -> dict[int, tuple[int, float]]:
        photos = photo_thinning._day_photos(
            conn,
            datetime(2026, 6, 1).date(),
            not_before="20260101_000000",
            best_keys=frozenset(),
            stored_scores=stored,
        )
        return {
            int(name.split("_")[1]): photo.keys["Parus_major"][3:5]
            for name, photo in photos.items()
        }

    # (AI pick, score): the pick chosen by the new scorer counts only later.
    assert scores(True) == {1: (1, 0.9), 2: (0, 0.1)}
    assert scores(False) == {1: (0, 0.01), 2: (0, 0.5)}


def test_nightly_run_rechooses_ai_picks_after_a_scorer_change(
    conn, monkeypatch, tmp_path
) -> None:
    activate(conn)
    # A pick chosen on the prompt scale; no new photo arrives tonight.
    conn.execute("UPDATE detections SET is_gallery_eligible = 1 WHERE detection_id = 3")
    conn.commit()
    db = tmp_path / "images.db"
    conn.execute("VACUUM INTO ?", (str(db),))
    monkeypatch.setattr(tagger, "DB_PATH", db)
    monkeypatch.setattr(tagger, "LOG_PATH", tmp_path / "tagger.log")
    monkeypatch.setenv("WMB_AESTHETIC_NICE", "0")
    monkeypatch.setenv("WMB_AESTHETIC_TORCH_THREADS", "0")

    assert tagger.main_with_args(["--since", "2026-01-01", "--skip-personal"]) == 0

    copy = sqlite3.connect(db)
    copy.row_factory = sqlite3.Row
    state = pp.read_state(copy)
    stale = copy.execute(
        "SELECT is_gallery_eligible FROM detections WHERE detection_id = 3"
    ).fetchone()[0]
    copy.close()
    assert state["applied"].startswith(pp.PERSONAL_PREFIX)
    assert state["picks_scorer"] == state["applied"]
    assert stale == 0


def test_feature_backfill_keeps_the_prompt_value_of_scored_photos(conn) -> None:
    add_detection(conn, 1, score=0.55)
    add_detection(conn, 2)
    vector = vector_for(1, favorite=False)

    pp.store_embedding(conn, 1, MODEL, vector, 0.02, keep_prompt_score=True)
    pp.store_embedding(conn, 2, MODEL, vector, 0.3, keep_prompt_score=True)
    assert dict(
        conn.execute("SELECT detection_id, clip_prompt_score FROM detections")
    ) == {1: 0.55, 2: 0.3}

    # A fresh score of the current crop replaces the value.
    pp.store_embedding(conn, 1, MODEL, vector, 0.02)
    assert (
        conn.execute(
            "SELECT clip_prompt_score FROM detections WHERE detection_id = 1"
        ).fetchone()[0]
        == 0.02
    )


@pytest.fixture
def station_db(tmp_path) -> Iterator[tuple[Path, sqlite3.Connection]]:
    path = tmp_path / "images.db"
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    _init_schema(connection)
    yield path, connection
    connection.close()


def test_night_continuation_embeds_the_whole_backlog_in_rounds(
    station_db, monkeypatch, tmp_path
) -> None:
    path, conn = station_db
    for detection_id in range(1, 8):
        add_detection(conn, detection_id, score=0.2)
    conn.commit()
    crop = tmp_path / "crop.webp"
    crop.write_bytes(b"x")
    # Photo 4 has no readable crop: it is marked once and leaves the backlog.
    monkeypatch.setattr(
        tagger,
        "resolve_crop_path",
        lambda thumb, image: None if image.startswith("20260601_000004") else crop,
    )
    embedded: list[int] = []

    def fake_embed(model, preprocess, text, path: Path, device: str):
        embedded.append(1)
        return 0.05, vector_for(len(embedded), favorite=False)

    monkeypatch.setattr(tagger, "embed_image", fake_embed)
    rounds: list[dict] = []

    result = tagger.run_feature_continuation(
        lambda: True,
        progress=rounds.append,
        get_clip=lambda: ("model", "preprocess", "text", "cpu"),
        db_path=path,
        chunk=3,
    )

    assert result == {"embedded": 6, "missing": 1, "left": 0, "exhausted": True}
    assert len(rounds) == 3
    assert pp.backlog_counts(conn, MODEL) == {"training": 0, "scored": 0}
    # Features only: no scorer is trained or applied in the continuation.
    assert conn.execute("SELECT COUNT(*) FROM photo_scorer_models").fetchone()[0] == 0


def test_night_continuation_stops_when_asked_and_keeps_the_rest(
    station_db, monkeypatch, tmp_path
) -> None:
    path, conn = station_db
    for detection_id in range(1, 6):
        add_detection(conn, detection_id, score=0.2)
    conn.commit()
    crop = tmp_path / "crop.webp"
    crop.write_bytes(b"x")
    monkeypatch.setattr(tagger, "resolve_crop_path", lambda thumb, image: crop)
    monkeypatch.setattr(
        tagger,
        "embed_image",
        lambda *args: (0.05, vector_for(1, favorite=False)),
    )
    answers = iter([True, True, False])

    result = tagger.run_feature_continuation(
        lambda: next(answers),
        get_clip=lambda: ("model", "preprocess", "text", "cpu"),
        db_path=path,
    )

    assert result == {"embedded": 2, "missing": 0, "left": 3, "exhausted": False}
