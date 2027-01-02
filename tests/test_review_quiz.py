"""Contracts for the homepage Review quiz."""

from __future__ import annotations

import json
import random
from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from core import review_quiz_core as quiz
from core.review_quiz_core import (
    QuizMember,
    QuizQuestion,
    QuizSeries,
    draw_series,
    local_candidates,
    question_for,
    species_group,
)
from core.station_observations import grouped_review
from tests.labeling_helpers import _reset_test_config, _seed, post
from utils.db import connection as db_connection
from web import quiz_examples
from web.quiz_examples import (
    ExampleImage,
    quiz_example_image,
)
from web.services import review_quiz_service
from web.web_interface import create_web_interface

ROOT = Path(__file__).resolve().parents[1]


def _geo(*entries: tuple[str, float, float]) -> str:
    return json.dumps(
        {
            "ranking": [
                {
                    "species": species,
                    "image_score": weighted,
                    "occurrence_score": occurrence,
                    "weighted_score": weighted,
                }
                for species, weighted, occurrence in entries
            ]
        }
    )


def _series(
    species: tuple[str, ...],
    photos: int,
    cover: int,
    *,
    share: float = 0.0,
    sharp: bool = True,
    bird_seen: bool = True,
) -> QuizSeries:
    kind = "pair" if len(species) == 2 else "yes"
    return QuizSeries(
        cover_detection_id=cover,
        question=QuizQuestion(kind, species, share),
        members=tuple(
            QuizMember(cover + index, f"{cover + index}.jpg", "20261215_120000", "", 1)
            for index in range(photos)
        ),
        day="2026-12-15",
        start="20261215_120000",
        end="20261215_120500",
        sharp=sharp,
        bird_seen=bird_seen,
    )


# ── Question choice ─────────────────────────────────────────────────


def test_local_candidates_skip_background_rare_and_broken_entries():
    geography = _geo(
        ("Columba_palumbus", 0.6, 0.9),
        ("background", 0.3, 0.9),
        ("Columba_livia", 0.2, 0.3),
        ("Zenaida_macroura", 0.5, 0.01),
    )
    assert local_candidates(geography) == [
        ("Columba_palumbus", 0.6),
        ("Columba_livia", 0.2),
    ]
    assert local_candidates(None) is None
    assert local_candidates("not json") is None
    assert local_candidates(json.dumps({"ranking": "x"})) is None


def test_question_is_pair_only_when_runner_up_is_close_enough():
    pair = question_for([("Columba_palumbus", 0.6), ("Columba_livia", 0.2)], "", ())
    assert pair == QuizQuestion("pair", ("Columba_palumbus", "Columba_livia"), 0.25)
    assert pair.close and pair.topic == "pair:Columba_livia|Columba_palumbus"

    single = question_for([("Columba_palumbus", 0.95), ("Columba_livia", 0.05)], "", ())
    assert single == QuizQuestion("yes", ("Columba_palumbus",))
    assert question_for([], "Parus_major", {"Parus_major"}) is None


def test_without_local_ranking_only_trusted_species_are_asked():
    assert question_for(None, "Parus_major", {"Parus_major"}) == QuizQuestion(
        "yes", ("Parus_major",)
    )
    assert question_for(None, "Parus_major", set()) is None
    assert question_for(None, "Unknown_species", {"Unknown_species"}) is None


def test_fallback_trusts_local_species_and_repeated_confirmations_only():
    window = [
        _geo(("Parus_major", 0.8, 0.9), ("Picoides_pubescens", 0.1, 0.0)),
        None,
    ]
    trusted = quiz.trusted_fallback_species(
        window,
        {
            # One click is not enough (the Spottdrossel on a German station).
            "Mimus_polyglottos": 1,
            "Sitta_europaea": 4,
            "Pica_pica": quiz.FALLBACK_MIN_CONFIRMATIONS,
            # Confirmed often, but the geography knows it and finds it non-local.
            "Picoides_pubescens": 6,
        },
    )
    assert trusted == {"Parus_major", "Pica_pica"}
    assert question_for(None, "Mimus_polyglottos", trusted) is None
    assert question_for(None, "Picoides_pubescens", trusted) is None
    assert question_for(None, "Parus_major", trusted) == QuizQuestion(
        "yes", ("Parus_major",)
    )


def test_quiz_asks_the_clearest_photo_of_a_series():
    bird = {"detection_id": 1, "score": 0.71, "sharpness_score": 1175.0}
    soft_bird = {"detection_id": 2, "score": 0.68, "sharpness_score": 300.0}
    # Grass has more edges than any bird; the detector barely sees a bird.
    grass = {"detection_id": 3, "score": 0.05, "sharpness_score": 6700.0}
    blurred = {"detection_id": 4, "score": 0.99, "quality_gallery_ok": 0}
    # No sharpness value yet: the aesthetic score decides among these.
    pretty = {"detection_id": 5, "score": 0.5, "aesthetic_score": 0.4}
    plain = {"detection_id": 6, "score": 0.9}
    rows = [grass, blurred, plain, soft_bird, bird, pretty]
    ranked = sorted(rows, key=quiz.quiz_rank_key, reverse=True)
    assert [row["detection_id"] for row in ranked] == [1, 2, 5, 6, 3, 4]


@pytest.mark.parametrize(
    ("size", "bbox"),
    [
        ((2560, 1440), (0.72, 0.60, 0.13, 0.30)),
        ((2560, 1440), (0.0, 0.0, 0.05, 0.05)),
        ((2560, 1440), (0.95, 0.9, 0.05, 0.1)),
        ((1920, 1080), (0.1, 0.0, 0.8, 1.0)),
        ((400, 300), (0.4, 0.4, 0.1, 0.1)),
    ],
)
def test_context_crop_keeps_the_bird_inside_the_image(size, bbox):
    from utils.image_ops import context_crop_box

    width, height = size
    x1, y1, x2, y2 = context_crop_box(width, height, bbox)
    assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
    bx, by, bw, bh = bbox
    assert x1 <= bx * width + 1 and (bx + bw) * width - 1 <= x2
    assert y1 <= by * height + 1 and (by + bh) * height - 1 <= y2
    if (x2 - x1) < width and (y2 - y1) < height:
        assert abs((x2 - x1) / (y2 - y1) - 4 / 3) < 0.02


def test_species_group_is_the_genus_everywhere():
    # No hand-made regional groups: the same rule in Europe and New Zealand.
    assert species_group("Columba_livia") == "Columba"
    assert species_group("Streptopelia_decaocto") == "Streptopelia"
    assert species_group("Prosthemadera_novaeseelandiae") == "Prosthemadera"
    assert quiz.topic_group("pair:Columba_livia|Columba_palumbus") == "Columba"
    assert not hasattr(quiz, "QUIZ_SPECIES_GROUPS")


# ── Variety ─────────────────────────────────────────────────────────


def _pool() -> list[QuizSeries]:
    return [
        _series(("Columba_palumbus",), 120, 1000),
        _series(("Columba_palumbus",), 80, 2000),
        _series(("Columba_livia", "Columba_palumbus"), 40, 3000, share=0.3),
        _series(("Passer_domesticus",), 60, 4000),
        _series(("Parus_major",), 12, 5000),
        _series(("Cyanistes_caeruleus", "Parus_major"), 8, 6000, share=0.2),
        _series(("Sitta_europaea",), 4, 7000),
        _series(("Erithacus_rubecula",), 1, 8000),
    ]


def _sequence(seed: int, count: int = 40) -> list[QuizSeries]:
    rng = random.Random(seed)
    recent_topics: list[str] = []
    recent_series: list[int] = []
    drawn = []
    for _ in range(count):
        item = draw_series(
            _pool(),
            rng=rng,
            recent_topics=recent_topics,
            recent_series=recent_series,
        )
        assert item is not None
        drawn.append(item)
        recent_topics = (recent_topics + [item.question.topic])[-10:]
        recent_series = (recent_series + [item.cover_detection_id])[-3:]
    return drawn


@pytest.mark.parametrize("seed", range(8))
def test_sequential_draws_never_repeat_a_topic_within_two_questions(seed):
    topics = [item.question.topic for item in _sequence(seed)]
    for index in range(2, len(topics)):
        assert topics[index] not in topics[index - 2 : index]


def test_sequential_draws_spread_over_topics_and_prefer_series():
    drawn = [item for seed in range(5) for item in _sequence(seed)]
    topics = {item.question.topic for item in drawn}
    assert len(topics) >= 6
    # The one-photo series only comes up when nothing bigger is left.
    assert all(len(item.members) >= quiz.MIN_SERIES_PHOTOS for item in drawn)
    # The biggest topic is asked most, but nowhere near its photo share (~75 %).
    pigeons = sum(item.question.topic == "yes:Columba_palumbus" for item in drawn)
    assert 0.1 < pigeons / len(drawn) < 0.4


def test_draw_prefers_examples_and_skips_recent_series():
    rng = random.Random(3)
    item = draw_series(
        _pool(), rng=rng, has_example=lambda species: species == "Sitta_europaea"
    )
    assert item is not None and item.question.species == ("Sitta_europaea",)
    # A station without any example picture is still asked (names only).
    assert draw_series(_pool(), rng=rng, has_example=lambda species: False)

    two = [_series(("Parus_major",), 5, 10), _series(("Parus_major",), 5, 20)]
    for seed in range(10):
        chosen = draw_series(two, rng=random.Random(seed), recent_series=[10])
        assert chosen is not None and chosen.cover_detection_id == 20


def test_sharp_series_come_before_blurred_ones():
    blurred = [
        _series(("Columba_palumbus",), 120, 1000, sharp=False),
        _series(("Passer_domesticus",), 60, 4000, sharp=False),
    ]
    sharp = _series(("Erithacus_rubecula",), 1, 8000)
    for seed in range(20):
        chosen = draw_series([*blurred, sharp], rng=random.Random(seed))
        assert chosen is sharp
    # With only blurred series left the quiz still asks.
    assert draw_series(blurred, rng=random.Random(1)) in blurred


def test_series_with_a_seen_bird_come_before_likely_empty_ones():
    twigs = _series(("Sturnus_vulgaris", "Passer_domesticus"), 3, 1000, bird_seen=False)
    blurred_bird = _series(("Erithacus_rubecula",), 1, 8000, sharp=False)
    for seed in range(20):
        chosen = draw_series([twigs, blurred_bird], rng=random.Random(seed))
        assert chosen is blurred_bird
    assert draw_series([twigs], rng=random.Random(1)) is twigs


def test_series_photos_start_selected_only_for_their_clear_species():
    pigeons = _geo(("Columba_palumbus", 0.6, 0.9), ("Columba_livia", 0.4, 0.5))
    tits = _geo(("Cyanistes_caeruleus", 0.6, 0.9), ("Parus_major", 0.3, 0.9))
    mixed_up = {frozenset(("Cyanistes_caeruleus", "Parus_major"))}
    precheck = quiz.precheck_species
    # A close rank 2 alone keeps the photo selected (pigeon visits stay as they were).
    assert precheck(pigeons, "Columba_livia", mixed_up) == "Columba_palumbus"
    # Rank 1 and 2 the station often mixes up: the person decides.
    assert precheck(tits, "Cyanistes_caeruleus", mixed_up) is None
    assert precheck(tits, None, ()) == "Cyanistes_caeruleus"
    # No local species: nothing is known.
    assert precheck(_geo(("Parus_major", 0.9, 0.0)), "Parus_major", ()) is None
    # No coordinates: the proposal, unless the station mixes it up with anything.
    assert precheck(None, "Columba_palumbus", mixed_up) == "Columba_palumbus"
    assert precheck(None, "Parus_major", mixed_up) is None
    assert precheck(None, "background", ()) is None
    assert quiz.often_confused(tits, None, mixed_up)
    assert not quiz.often_confused(pigeons, None, mixed_up)
    assert quiz.often_confused(None, "Parus_major", mixed_up)
    assert quiz._likely_species(tits, "Parus_major") == "Cyanistes_caeruleus"
    assert quiz._likely_species(None, "Parus_major") == "Parus_major"


def test_single_photos_are_asked_when_no_series_is_left():
    only = [_series(("Erithacus_rubecula",), 1, 8000)]
    assert draw_series(only, rng=random.Random(1)).cover_detection_id == 8000


def test_presented_pair_sides_vary():
    question = QuizQuestion("pair", ("Columba_livia", "Columba_palumbus"), 0.3)
    firsts = {
        quiz.presented_options(question, random.Random(seed))[0] for seed in range(20)
    }
    assert firsts == {"Columba_livia", "Columba_palumbus"}


# ── Example pictures ────────────────────────────────────────────────


def test_example_prefers_reference_photo_then_favorite_then_genus_art():
    favorites = {
        "Columba_palumbus": {"url": "/uploads/palumbus.webp"},
        "Columba_oenas": {"url": "/uploads/oenas.webp"},
    }
    reference = quiz_example_image("Columba_palumbus", favorites=favorites)
    assert reference is not None and reference.source == "reference_photo"
    assert reference.url == "/assets/reference_species/Columba_palumbus.webp"
    assert reference.label == "Example"
    assert reference.credit is not None and reference.credit.license == "CC BY 2.0"
    favorite = quiz_example_image("Columba_oenas", favorites=favorites)
    assert favorite == ExampleImage(
        "/uploads/oenas.webp", "station_favorite", "Your station"
    )
    genus = quiz_example_image("Columba_oenas", favorites={})
    assert genus is not None and genus.source == "genus_art"
    assert genus.url == "/assets/review_species/Columba_sp..webp"
    assert quiz_example_image("Nonexistentus_birdus", favorites={}) is None
    assert quiz_example_image("../etc_passwd", favorites={}) is None


def test_identical_example_pictures_fall_back_to_names_only():
    pair = ["Columba_oenas", "Columba_junoniae"]
    examples = quiz_examples.quiz_examples(pair, favorites={})
    assert examples == {"Columba_oenas": None, "Columba_junoniae": None}
    mixed = quiz_examples.quiz_examples(
        pair, favorites={"Columba_oenas": {"url": "/uploads/fav.webp"}}
    )
    assert mixed["Columba_oenas"].source == "station_favorite"
    assert mixed["Columba_junoniae"].source == "genus_art"
    both = quiz_examples.quiz_examples(
        ["Columba_livia", "Columba_palumbus"], favorites={}
    )
    assert {image.source for image in both.values()} == {"reference_photo"}


ALLOWED_LICENSES = {
    "CC0",
    "Public domain",
    "CC BY 2.0",
    "CC BY 2.5",
    "CC BY 3.0",
    "CC BY 4.0",
    "CC BY-SA 1.0",
    "CC BY-SA 2.0",
    "CC BY-SA 2.0 de",
    "CC BY-SA 2.5",
    "CC BY-SA 3.0",
    "CC BY-SA 3.0 de",
    "CC BY-SA 4.0",
}


def _classifier_keys() -> set[str]:
    """Keys of the pinned iNaturalist classifier, from the offline fixture."""
    lines = (ROOT / "tests" / "fixtures" / "inat_classifier_keys.txt").read_text(
        "utf-8"
    )
    return {line for line in lines.splitlines() if line and not line.startswith("#")}


def _reference_entries() -> list[dict]:
    folder = ROOT / "assets" / "reference_species"
    return json.loads((folder / "credits.json").read_text("utf-8"))


def test_every_reference_photo_is_credited_and_unaltered_in_shape():
    folder = ROOT / "assets" / "reference_species"
    entries = json.loads((folder / "credits.json").read_text("utf-8"))
    photos = sorted(path.name for path in folder.glob("*.webp"))
    assert photos == sorted(entry["image"] for entry in entries)
    assert len(photos) >= 55
    known = set(
        json.loads((ROOT / "assets" / "common_names_DE.json").read_text("utf-8"))
    )
    known |= {
        entry["scientific"]
        for entry in json.loads(
            (ROOT / "assets" / "extended_species_global.json").read_text("utf-8")
        )
    }
    known |= _classifier_keys()
    credits_md = (folder / "CREDITS.md").read_text("utf-8")
    from PIL import Image

    for entry in entries:
        assert entry["image"] == entry["species"] + ".webp"
        assert entry["license"] in ALLOWED_LICENSES
        assert entry["artist"] and entry["title"]
        assert not any(mark in entry["artist"] for mark in ("\n", "@", "[AT]", "http"))
        # The photo must reach a key the app actually uses.
        assert {entry["species"], *entry.get("aliases", [])} & known, entry["species"]
        assert entry["source_url"].startswith(
            "https://commons.wikimedia.org/wiki/File:"
        )
        # Only a public-domain photo has no licence to link.
        if entry["license"] != "Public domain":
            assert entry["license_url"].startswith("https://creativecommons.org/")
        assert entry["source_url"] in credits_md and entry["artist"] in credits_md
        with Image.open(folder / entry["image"]) as image:
            assert max(image.size) <= 640
    assert set(quiz_examples.reference_photos()) == {
        key
        for entry in entries
        for key in (entry["species"], *entry.get("aliases", []))
    }


def test_classifier_checked_photos_use_classifier_keys_and_clean_credits():
    entries = _reference_entries()
    classifier = _classifier_keys()
    assert len(classifier) == 964
    checked = [entry for entry in entries if "check" in entry]
    assert len(checked) >= 700
    for entry in checked:
        assert entry["check"] in {"classifier", "eye"}
        # A photo the classifier cannot name would never be asked about.
        assert entry["species"] in classifier, entry["species"]
        assert "aliases" not in entry
        artist = entry["artist"]
        assert len(artist) <= 80, artist
        for mark in ("www.", "(talk", "( talk", "User:", "assumed", "taken by"):
            assert mark not in artist, artist
        assert "NC" not in entry["license"] and "ND" not in entry["license"]
        assert "512 px" in entry["changes"]
    # The hand-curated photos stay as they were checked.
    assert sum("check" not in entry for entry in entries) == 55


def test_reference_photo_keys_never_collide():
    keys = [
        key
        for entry in _reference_entries()
        for key in (entry["species"], *entry.get("aliases", []))
    ]
    assert len(keys) == len(set(keys))


def test_classifier_key_fixture_matches_the_pinned_labels():
    from detectors.classifier_backends import inat_tflite

    source = (ROOT / "tests" / "fixtures" / "inat_classifier_keys.txt").read_text(
        "utf-8"
    )
    assert "INAT_LABELS_SHA256" in source and "INAT_SOURCE_COMMIT" in source
    # Same parser as the classifier, so the fixture spells keys as it does.
    assert inat_tflite.parse_inat_label("Anas strepera (Gadwall)") == (
        "Anas_strepera",
        "Gadwall",
    )
    assert (
        inat_tflite.parse_inat_label(
            "Petroica australis australis (South Island Robin)"
        )[0]
        in _classifier_keys()
    )


@pytest.mark.parametrize(
    ("key", "image"),
    [
        ("Picoides_pubescens", "Dryobates_pubescens.webp"),
        ("Dryobates_pubescens", "Dryobates_pubescens.webp"),
        ("Picoides_villosus", "Leuconotopicus_villosus.webp"),
        ("Dryobates_villosus", "Leuconotopicus_villosus.webp"),
        ("squirrel", "Sciurus_vulgaris.webp"),
        ("Sciurus_vulgaris", "Sciurus_vulgaris.webp"),
        ("Troglodytes_troglodytes", "Troglodytes_troglodytes.webp"),
    ],
)
def test_reference_photo_aliases_cover_the_app_keys(key, image):
    example = quiz_example_image(key, favorites={})
    assert example is not None and example.source == "reference_photo"
    assert example.url == f"/assets/reference_species/{image}"


def test_example_sources_are_pluggable():
    licensed = lambda key, favorites: ExampleImage("/x.webp", "licensed", "© someone")  # noqa: E731
    image = quiz_example_image(
        "Parus_major",
        favorites={},
        sources=(quiz_examples.station_favorite, licensed),
    )
    assert image is not None and image.source == "licensed"


# ── Station data and routes ─────────────────────────────────────────


@pytest.fixture
def quiz_app(monkeypatch, tmp_path):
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
        yield app


def _login(client) -> None:
    with client.session_transaction() as session:
        session["authenticated"] = True
        session["_csrf_token"] = "test-csrf-token"


def _seed_visits() -> dict[str, list[int]]:
    """Two pigeon visits today, a tit visit yesterday, an old one outside the window."""
    now = datetime.now()
    visits = {
        "pigeons_a": (now.replace(hour=9, minute=0), "Columba_palumbus", 4),
        "pigeons_b": (now.replace(hour=11, minute=0), "Columba_palumbus", 3),
        "tits": ((now - timedelta(days=1)).replace(hour=10), "Parus_major", 3),
        "old": ((now - timedelta(days=45)).replace(hour=10), "Parus_major", 3),
    }
    ids: dict[str, list[int]] = {}
    with db_connection.closing_connection() as conn:
        for name, (start, species, count) in visits.items():
            ids[name] = []
            for index in range(count):
                moment = start + timedelta(seconds=20 * index)
                stamp = moment.strftime("%Y%m%d_%H%M%S")
                did = _seed(
                    conn,
                    filename=f"{stamp}_{name}.jpg",
                    timestamp=stamp,
                    species=species,
                )
                partner = (
                    "Columba_livia"
                    if species.startswith("Columba")
                    else "Cyanistes_caeruleus"
                )
                conn.execute(
                    "UPDATE detections SET geography_json = ?, score = ? WHERE detection_id = ?",
                    (
                        _geo((species, 0.6, 0.9), (partner, 0.3, 0.5)),
                        0.5 + index / 10,
                        did,
                    ),
                )
                ids[name].append(did)
        conn.commit()
    return ids


# Stations elsewhere: only BirdNET's occurrence for the station decides.
_STATIONS = {
    "new_zealand": {
        "proposals": ["Turdus_merula", "Prosthemadera_novaeseelandiae", "Parus_major"],
        "geography": _geo(
            ("Parus_major", 0.5, 0.0),
            ("Prosthemadera_novaeseelandiae", 0.3, 0.8),
            ("Turdus_merula", 0.2, 0.6),
            ("Cyanistes_caeruleus", 0.1, 0.0),
        ),
        "local": {"Prosthemadera_novaeseelandiae", "Turdus_merula"},
    },
    "india": {
        "proposals": ["Acridotheres_tristis", "Passer_domesticus", "Columba_palumbus"],
        "geography": _geo(
            ("Columba_palumbus", 0.6, 0.01),
            ("Acridotheres_tristis", 0.3, 0.9),
            ("Passer_domesticus", 0.2, 0.7),
            ("Psittacula_krameri", 0.1, 0.5),
        ),
        "local": {"Acridotheres_tristis", "Passer_domesticus", "Psittacula_krameri"},
    },
}


def _seed_station(species: list[str], geography: str | None) -> None:
    now = datetime.now().replace(hour=8, minute=0)
    with db_connection.closing_connection() as conn:
        for visit, proposal in enumerate(species):
            for index in range(3):
                moment = now + timedelta(hours=visit, seconds=20 * index)
                stamp = moment.strftime("%Y%m%d_%H%M%S")
                did = _seed(
                    conn,
                    filename=f"{stamp}_{visit}.jpg",
                    timestamp=stamp,
                    species=proposal,
                )
                conn.execute(
                    "UPDATE detections SET geography_json = ? WHERE detection_id = ?",
                    (geography, did),
                )
        conn.commit()


@pytest.mark.parametrize("station", sorted(_STATIONS))
def test_stations_elsewhere_are_asked_only_about_birdnet_local_species(
    quiz_app, station
):
    setup = _STATIONS[station]
    _seed_station(setup["proposals"], setup["geography"])
    with db_connection.closing_connection() as conn:
        series = quiz.load_quiz_series(conn, today=datetime.now().date())
        conn.rollback()
    asked = {species for item in series for species in item.question.species}
    assert series and asked <= setup["local"]
    with quiz_app.test_client() as client:
        _login(client)
        for _ in range(10):
            question = client.get("/api/review/quiz/next").get_json()["question"]
            assert question is not None
            assert {o["species_key"] for o in question["options"]} <= setup["local"]


def test_station_without_coordinates_asks_only_repeatedly_identified_species(
    quiz_app,
):
    _seed_station(["Parus_major", "Mimus_polyglottos"], None)
    old = (datetime.now() - timedelta(days=60)).replace(hour=9, minute=0)
    known: dict[str, list[int]] = {}
    with db_connection.closing_connection() as conn:
        for species in ("Parus_major", "Mimus_polyglottos"):
            known[species] = []
            for index in range(quiz.FALLBACK_MIN_CONFIRMATIONS):
                stamp = (old + timedelta(minutes=index)).strftime("%Y%m%d_%H%M%S")
                known[species].append(
                    _seed(
                        conn,
                        filename=f"{stamp}_{species}.jpg",
                        timestamp=stamp,
                        species=species,
                    )
                )
        conn.commit()

    def asked() -> set[str]:
        with db_connection.closing_connection() as conn:
            series = quiz.load_quiz_series(conn, today=datetime.now().date())
            conn.rollback()
        return {species for item in series for species in item.question.species}

    # No coordinates and no answers: rather no question than a wrong one.
    assert asked() == set()
    with quiz_app.test_client() as client:
        _login(client)
        assert client.get("/api/review/quiz/next").get_json()["question"] is None

        def confirm(species: str, ids: list[int]) -> None:
            response = post(
                client,
                "/api/labels/answer",
                {
                    "detection_ids": ids,
                    "species_identity": "confirmed",
                    "species_key": species,
                },
            )
            assert response.status_code == 200, response.get_json()

        confirm("Mimus_polyglottos", known["Mimus_polyglottos"][:1])
        confirm("Parus_major", known["Parus_major"][:-1])
        assert asked() == set()  # one, and four, identifications are not enough
        confirm("Parus_major", known["Parus_major"][-1:])
        assert asked() == {"Parus_major"}


def test_precheck_mix_ups_need_a_share_of_the_identifications(quiz_app, monkeypatch):
    monkeypatch.setattr(quiz, "PRECHECK_CONFUSION_MIN_CORRECTIONS", 2)
    start = datetime.now().replace(hour=7, minute=0)
    ids: dict[str, list[int]] = {}
    plan = {
        # 2 of 2 identifications corrected between the tits: a mix-up.
        "tits": ("Parus_major", 2),
        # 2 corrections among 41 identifications (4.9 %): no mix-up.
        "pigeons": ("Columba_livia", 2),
        "pigeons_ok": ("Columba_palumbus", 39),
        # Rate high, but only one correction: not enough.
        "once": ("Sitta_europaea", 1),
        # Empty-frame corrections are no species mix-up.
        "empty": ("background", 2),
    }
    with db_connection.closing_connection() as conn:
        for name, (proposal, count) in plan.items():
            ids[name] = []
            for index in range(count):
                stamp = (start + timedelta(minutes=len(ids) * 60 + index)).strftime(
                    "%Y%m%d_%H%M%S"
                )
                ids[name].append(
                    _seed(
                        conn,
                        filename=f"{stamp}_{name}.jpg",
                        timestamp=stamp,
                        species=proposal,
                    )
                )
        conn.commit()
    answers = {
        "tits": ("corrected", "Cyanistes_caeruleus"),
        "pigeons": ("corrected", "Columba_palumbus"),
        "pigeons_ok": ("confirmed", "Columba_palumbus"),
        "once": ("corrected", "Certhia_familiaris"),
        "empty": ("corrected", "Passer_domesticus"),
    }
    with quiz_app.test_client() as client:
        _login(client)
        for name, (value, species) in answers.items():
            response = post(
                client,
                "/api/labels/answer",
                {
                    "detection_ids": ids[name],
                    "species_identity": value,
                    "species_key": species,
                },
            )
            assert response.status_code == 200, response.get_json()
    with db_connection.closing_connection() as conn:
        pairs = quiz.load_precheck_confusions(conn)
    assert pairs == {frozenset(("Parus_major", "Cyanistes_caeruleus"))}


def test_quiz_series_match_review_cards(quiz_app):
    ids = _seed_visits()
    with db_connection.closing_connection() as conn:
        series = quiz.load_quiz_series(conn, today=datetime.now().date())
        conn.rollback()
    review = grouped_review(answered=False, selection={}, day="all")
    cards = [
        sorted(row["detection_id"] for row in group["rows"] if row.get("detection_id"))
        for group in review["groups"]
    ]
    quiz_sets = [sorted(item.detection_ids) for item in series]
    assert sorted(quiz_sets) == sorted(
        card for card in cards if card != sorted(ids["old"])
    )
    assert sorted(ids["old"]) not in quiz_sets
    # The clearest photo is asked; every series is a close pair here.
    by_ids = {tuple(sorted(item.detection_ids)): item for item in series}
    pigeons = by_ids[tuple(sorted(ids["pigeons_a"]))]
    assert pigeons.cover_detection_id == ids["pigeons_a"][-1]
    assert pigeons.question.topic == "pair:Columba_livia|Columba_palumbus"


def test_quiz_route_requires_login_and_hides_the_proposal(quiz_app):
    _seed_visits()
    with quiz_app.test_client() as client:
        assert client.get("/api/review/quiz/next").status_code in {302, 401}
        _login(client)
        response = client.get(
            "/api/review/quiz/next?recent="
            + ",".join(["pair:x|y"] * 50 + ["<script>"])
            + "&recent_series=a,-3,"
            + ",".join(str(n) for n in range(2000))
            + "&exclude=abc"
        )
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "private, no-store"
    question = response.get_json()["question"]
    assert question["kind"] == "pair"
    assert {option["species_key"] for option in question["options"]} in (
        {"Columba_livia", "Columba_palumbus"},
        {"Parus_major", "Cyanistes_caeruleus"},
    )
    assert all(
        set(option) == {"species_key", "name", "scientific", "example"}
        for option in question["options"]
    )
    for option in question["options"]:
        credit = option["example"]["credit"]
        assert option["example"]["source"] == "reference_photo"
        assert credit["source_url"].startswith("https://commons.wikimedia.org/")
        assert credit["artist"] and credit["license"]
    serialized = json.dumps(question)
    for hidden in ("proposed_species", "favorites", "geography", "score"):
        assert hidden not in serialized
    # The series dialog needs each other photo's own view; the asked one has none.
    assert not {"precheck_species", "likely_species"} & set(question["cover"])
    for member in question["others"]:
        assert member["photo_url"].endswith(f"/quiz/photo/{member['detection_id']}")
        assert member["precheck_species"] in {"Columba_palumbus", "Parus_major"}
    assert len(question["others"]) + 1 == len(
        {
            question["cover"]["detection_id"],
            *(m["detection_id"] for m in question["others"]),
        }
    )


def test_quiz_skips_excluded_photos_and_reports_nothing_left(quiz_app):
    ids = _seed_visits()
    everything = [did for name, values in ids.items() for did in values]
    with db_connection.closing_connection() as conn:
        assert (
            review_quiz_service.next_question(
                conn,
                today=datetime.now().date(),
                exclude=everything,
                rng=random.Random(1),
            )
            is None
        )
        conn.rollback()


def test_favorite_example_never_comes_from_the_asked_series(quiz_app):
    ids = _seed_visits()
    favorites = [ids["pigeons_a"][0], ids["pigeons_b"][0]]
    with quiz_app.test_client() as client:
        _login(client)
        # A favourite counts with the species the station shows for it.
        confirmed = post(
            client,
            "/api/labels/answer",
            {
                "detection_ids": favorites,
                "species_identity": "confirmed",
                "species_key": "Columba_palumbus",
            },
        )
        assert confirmed.status_code == 200, confirmed.get_data(as_text=True)
    with db_connection.closing_connection() as conn:
        conn.execute(
            "UPDATE detections SET is_favorite = 1 WHERE detection_id IN (?, ?)",
            (ids["pigeons_a"][0], ids["pigeons_b"][0]),
        )
        conn.commit()
        examples = quiz.favorite_examples(
            conn, ["Columba_palumbus"], avoid=ids["pigeons_a"]
        )
        assert examples["Columba_palumbus"]["detection_id"] == ids["pigeons_b"][0]
        assert (
            quiz.favorite_examples(
                conn, ["Columba_palumbus"], avoid=ids["pigeons_a"] + ids["pigeons_b"]
            )
            == {}
        )
        conn.rollback()


def test_quiz_answers_are_tagged_without_client_text(quiz_app):
    ids = _seed_visits()
    with quiz_app.test_client() as client:
        _login(client)
        first = post(
            client,
            "/api/labels/answer",
            {
                "detection_ids": [ids["pigeons_a"][0]],
                "species_identity": "corrected",
                "species_key": "Columba_palumbus",
                "review_only": True,
                "origin": "quiz",
            },
        )
        assert first.status_code == 200, first.get_data(as_text=True)
        quiz_ref = first.get_json()["answer_ref"]
        assert quiz_ref.endswith("|quiz")
        series = post(
            client,
            "/api/labels/answer",
            {
                "detection_ids": ids["pigeons_a"][1:],
                "species_identity": "corrected",
                "species_key": "Columba_palumbus",
                "review_only": True,
                "origin": "quiz_series",
                "quiz_answer_ref": quiz_ref,
            },
        )
        assert series.status_code == 200, series.get_data(as_text=True)
        uuid_hex = quiz_ref.removeprefix("answer:")[:32]
        assert series.get_json()["answer_ref"].endswith(f"|quiz-series:{uuid_hex}")

        for bad in (
            {"origin": "quiz|evil"},
            {"origin": "quiz_series", "quiz_answer_ref": "answer:../../x"},
            {"origin": "quiz_series"},
            {"origin": ["quiz"]},
        ):
            response = post(
                client,
                "/api/labels/answer",
                {
                    "detection_ids": [ids["pigeons_b"][0]],
                    "species_identity": "unknown",
                    **bad,
                },
            )
            assert response.status_code == 409, bad
            assert response.get_json()["message"].startswith("answer origin"), bad

        # Review-only refuses a photo answered meanwhile, e.g. in another tab.
        again = post(
            client,
            "/api/labels/answer",
            {
                "detection_ids": [ids["pigeons_a"][0]],
                "species_identity": "unknown",
                "review_only": True,
                "origin": "quiz",
            },
        )
        assert again.status_code == 409
    with db_connection.closing_connection() as conn:
        refs = {
            row[0]
            for row in conn.execute(
                "SELECT source_ref FROM human_label_facts WHERE source_ref LIKE 'answer:%'"
            )
        }
    assert all("evil" not in ref and ".." not in ref for ref in refs)


def _quiz_settings(monkeypatch, *, logged_in: bool, logged_out: bool) -> None:
    from config import get_config

    monkeypatch.setitem(get_config(), "REVIEW_QUIZ_LOGGED_IN", logged_in)
    monkeypatch.setitem(get_config(), "REVIEW_QUIZ_LOGGED_OUT", logged_out)


def test_quiz_settings_keep_the_owner_only_default():
    from config import DEFAULTS

    assert DEFAULTS["REVIEW_QUIZ_LOGGED_IN"] is True
    assert DEFAULTS["REVIEW_QUIZ_LOGGED_OUT"] is False
    shown = review_quiz_service.quiz_shown
    assert shown(logged_in=True, settings={}) is True
    assert shown(logged_in=False, settings={}) is False
    # Only a real True opens the quiz to visitors.
    assert shown(logged_in=False, settings={"REVIEW_QUIZ_LOGGED_OUT": "true"}) is False
    assert shown(logged_in=False, settings={"REVIEW_QUIZ_LOGGED_OUT": True}) is True
    assert shown(logged_in=True, settings={"REVIEW_QUIZ_LOGGED_IN": False}) is False


def test_quiz_settings_are_editable_runtime_switches(quiz_app):
    from config import RUNTIME_KEYS, get_settings_payload, validate_runtime_updates
    from web.blueprints import pages

    for key in ("REVIEW_QUIZ_LOGGED_IN", "REVIEW_QUIZ_LOGGED_OUT"):
        assert key in RUNTIME_KEYS and key in pages.RUNTIME_BOOL_KEYS
        assert key in pages.RUNTIME_KEYS_ORDER and key in pages.SETTING_LABELS
        assert get_settings_payload()[key]["editable"] is True
        valid, errors = validate_runtime_updates({key: "false"})
        assert valid[key] is False and not errors
        valid, _ = validate_runtime_updates({key: "true"})
        assert valid[key] is True
    with quiz_app.test_client() as client:
        _login(client)
        page = client.get("/settings").get_data(as_text=True)
    assert '<select name="REVIEW_QUIZ_LOGGED_IN"' in page
    assert '<select name="REVIEW_QUIZ_LOGGED_OUT"' in page


def test_saving_the_logged_out_setting_opens_the_quiz_at_once(quiz_app):
    _seed_visits()
    with quiz_app.test_client() as client:
        assert 'id="reviewQuiz"' not in client.get("/").get_data(as_text=True)
        _login(client)
        saved = post(client, "/api/v1/settings", {"REVIEW_QUIZ_LOGGED_OUT": "true"})
        assert saved.status_code == 200, saved.get_data(as_text=True)
        with client.session_transaction() as session:
            session.pop("authenticated")
        assert "data-quiz-guest" in client.get("/").get_data(as_text=True)
        assert client.get("/api/review/quiz/next").status_code == 200


@pytest.mark.parametrize("logged_in", [True, False])
@pytest.mark.parametrize("logged_out", [True, False])
def test_quiz_card_follows_both_settings(quiz_app, monkeypatch, logged_in, logged_out):
    _seed_visits()
    _quiz_settings(monkeypatch, logged_in=logged_in, logged_out=logged_out)
    with quiz_app.test_client() as client:
        anonymous = client.get("/").get_data(as_text=True)
        _login(client)
        owner = client.get("/").get_data(as_text=True)
    assert ('id="reviewQuiz"' in anonymous) is logged_out
    assert ("review_quiz.js" in anonymous) is logged_out
    assert ('id="reviewQuiz"' in owner) is logged_in
    assert ("review_quiz.js" in owner) is logged_in
    if logged_out:
        assert "data-quiz-guest" in anonymous and "data-quiz-login" in anonymous
        assert (
            anonymous.index('id="last24hSummarySection"')
            < anonymous.index('id="reviewQuiz"')
            < anonymous.index('id="homepageArchive"')
        )
    if logged_in:
        assert "data-quiz-guest" not in owner and "data-quiz-login" not in owner
        # Today's Visitors first, then the quiz, then Best of Species.
        assert (
            owner.index('id="last24hSummarySection"')
            < owner.index('id="reviewQuiz"')
            < owner.index('id="homepageArchive"')
        )
    # The tracking overlay polls a protected status route: owner only.
    assert "tracking_overlay.js" not in anonymous
    assert "tracking_overlay.js" in owner


def test_logged_out_quiz_stays_closed_by_default(quiz_app):
    ids = _seed_visits()
    with quiz_app.test_client() as client:
        for url in (
            "/api/review/quiz/next",
            f"/api/review/quiz/photo/{ids['pigeons_a'][0]}",
        ):
            response = client.get(url)
            assert response.status_code == 302
            assert "/login" in response.headers["Location"]


def test_owner_quiz_routes_close_when_hidden_for_the_owner(quiz_app, monkeypatch):
    ids = _seed_visits()
    _quiz_settings(monkeypatch, logged_in=False, logged_out=True)
    with quiz_app.test_client() as client:
        _login(client)
        assert client.get("/api/review/quiz/next").status_code == 404
        photo = client.get(f"/api/review/quiz/photo/{ids['pigeons_a'][0]}")
        assert photo.status_code == 404


def test_guests_see_only_the_asked_photo_and_cannot_write_labels(quiz_app, monkeypatch):
    ids = _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
    monkeypatch.setattr(
        review_quiz_service, "quiz_photo", lambda conn, detection_id, output_dir: b"x"
    )
    with quiz_app.test_client() as client:
        with client.session_transaction() as session:
            session["_csrf_token"] = "test-csrf-token"
        response = client.get("/api/review/quiz/next")
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "private, no-store"
        question = response.get_json()["question"]
        cover = question["cover"]["detection_id"]
        visit = next(visit for visit in ids.values() if cover in visit)
        # No other photos of the visit and none of their selection hints.
        assert question["others"] == []
        assert question["visit_photos"] == len(visit)
        assert "precheck_species" not in json.dumps(question)

        assert client.get(question["cover"]["photo_url"]).status_code == 200
        for other in [*visit, *ids["old"]]:
            if other != cover:
                photo = client.get(f"/api/review/quiz/photo/{other}")
                assert photo.status_code == 404, other

        answer = post(
            client,
            "/api/labels/answer",
            {
                "detection_ids": [cover],
                "species_identity": "unknown",
                "review_only": True,
                "origin": "quiz",
            },
        )
        assert answer.status_code == 302
        undo = post(client, "/api/labels/undo", {"answer_ref": "answer:" + "0" * 32})
        assert undo.status_code == 302
    with db_connection.closing_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM human_label_facts").fetchone()[0] == 0


def test_guest_photo_list_stays_short_and_ignores_bad_values():
    shown: list[object] = ["7", -1, "x", True]
    for detection_id in range(1, 30):
        shown = review_quiz_service.remember_guest_photo(shown, detection_id)
    assert shown == list(range(10, 30))
    assert review_quiz_service.guest_may_see(shown, 29)
    assert not review_quiz_service.guest_may_see(shown, 9)
    assert not review_quiz_service.guest_may_see("29", 29)
    assert not review_quiz_service.guest_may_see(None, 29)


def test_no_guest_quiz_while_the_first_password_is_missing(quiz_app, monkeypatch):
    _seed_visits()
    _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
    with patch(
        "web.services.auth_service.should_require_password_setup", return_value=True
    ):
        assert review_quiz_service.quiz_visible(logged_in=False) is False
        with quiz_app.test_client() as client:
            response = client.get("/api/review/quiz/next")
    assert response.status_code == 302
    assert "/setup" in response.headers["Location"]


def test_local_development_allows_the_quiz_route():
    source = (ROOT / "scripts" / "local_dev.py").read_text(encoding="utf-8")
    assert '"review.review_quiz_next"' in source
    assert '"review.review_quiz_guest_answer"' in source
    assert '"review.review_visitor_answers"' in source
    assert '"review.review_visitor_answer_photo"' in source


def _frame(path: Path, width: int, height: int) -> None:
    import cv2
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((height, width, 3), 120, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def test_quiz_photo_prefers_the_original_then_the_optimized_frame(quiz_app):
    import cv2
    import numpy as np

    from utils.path_manager import PathManager

    ids = _seed_visits()
    detection_id = ids["pigeons_a"][0]
    with db_connection.closing_connection() as conn:
        filename = conn.execute(
            "SELECT image_filename FROM detections WHERE detection_id = ?",
            (detection_id,),
        ).fetchone()[0]
    from config import get_config

    paths = PathManager(get_config()["OUTPUT_DIR"])

    def decoded(data: bytes) -> tuple[int, int]:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return image.shape[1], image.shape[0]

    with db_connection.closing_connection() as conn:
        # Neither file: the card keeps the stored thumbnail.
        assert quiz.quiz_photo(conn, detection_id, paths) is None
        _frame(paths.get_derivative_path(filename, "optimized"), 1920, 1080)
        optimized = decoded(quiz.quiz_photo(conn, detection_id, paths))
        _frame(paths.get_original_path(filename), 2560, 1440)
        original = decoded(quiz.quiz_photo(conn, detection_id, paths))
    # The bird box is 30 % of the frame: its crop is wider from the original.
    assert original[0] > optimized[0] > 512


def test_quiz_photo_route_serves_the_crop_or_404(quiz_app):
    from config import get_config
    from utils.path_manager import PathManager

    ids = _seed_visits()
    detection_id = ids["pigeons_a"][0]
    with quiz_app.test_client() as client:
        url = f"/api/review/quiz/photo/{detection_id}"
        assert client.get(url).status_code in {302, 401}
        _login(client)
        assert client.get(url).status_code == 404
        with db_connection.closing_connection() as conn:
            filename = conn.execute(
                "SELECT image_filename FROM detections WHERE detection_id = ?",
                (detection_id,),
            ).fetchone()[0]
        paths = PathManager(get_config()["OUTPUT_DIR"])
        _frame(paths.get_derivative_path(filename, "optimized"), 1920, 1080)
        response = client.get(url)
        assert response.status_code == 200
        assert response.mimetype == "image/webp"
        assert "max-age" in response.headers["Cache-Control"]
        question = client.get("/api/review/quiz/next").get_json()["question"]
        assert question["cover"]["photo_url"] == (
            f"/api/review/quiz/photo/{question['cover']['detection_id']}"
        )


def test_guests_are_not_asked_about_photos_from_a_false_alarm_area(quiz_app):
    _seed_station(["Parus_major"], _geo(("Parus_major", 0.9, 0.9)))

    def store(reasons: str) -> None:
        with db_connection.closing_connection() as conn:
            conn.execute("UPDATE detections SET decision_reasons = ?", (reasons,))
            conn.commit()

    def asked(guest: bool) -> bool:
        with db_connection.closing_connection() as conn:
            today = datetime.now().date()
            return bool(quiz.load_quiz_series(conn, today=today, guest=guest))

    store('["FALSE_POSITIVE_REGION"]')
    assert asked(guest=False) and not asked(guest=True)
    store("[]")
    assert asked(guest=True)


def test_quiz_route_asks_the_owner_but_no_guest_about_an_area(quiz_app, monkeypatch):
    _seed_station(["Parus_major"], _geo(("Parus_major", 0.9, 0.9)))
    _quiz_settings(monkeypatch, logged_in=True, logged_out=True)
    with db_connection.closing_connection() as conn:
        conn.execute(
            "UPDATE detections SET decision_reasons = '[\"FALSE_POSITIVE_REGION\"]'"
        )
        conn.commit()

    def question(client) -> dict | None:
        return client.get("/api/review/quiz/next").get_json()["question"]

    with quiz_app.test_client() as client:
        assert question(client) is None
        _login(client)
        assert question(client) is not None
