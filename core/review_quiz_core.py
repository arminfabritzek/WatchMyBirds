"""Review quiz: choose one open Review series and the question to ask about it.

A series is exactly what Review shows as one event card: open detector objects
of one day, grouped by ``build_bird_events`` with the model proposal as the
species. The question is taken from the clearest photo of the series and uses
the station-local species ranking (``geography_json``), never rank 2 of the
raw global classifier.

Works the same for every station on earth: whether a species lives near the
station comes only from BirdNET's occurrence for the station's coordinates and
date (stored in ``geography_json``) and from the station's own answers. There
are no species lists or regions here, and every threshold is one global value
with its measurement below.

Choosing is a weighted random draw in two stages, topic first, then series, so
the quiz varies instead of asking about one common species all day. The draw
takes an injected ``random.Random`` so tests can seed it.
"""

from __future__ import annotations

import json
import math
import random
import sqlite3
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from urllib.parse import quote

from core.events import build_bird_events
from core.quiz_rejections_core import ruled_out as ruled_out_species
from utils.db.browse import DAY, begin_browse, browse_source
from utils.db.detections import effective_bbox_projection_sql
from utils.db.ptz_regions import held_by_area
from utils.image_ops import encode_context_crop
from utils.path_manager import PathManager

QUIZ_WINDOW_DAYS = 30
# BirdNET occurrence at the station's coordinates and date from which a
# species counts as living there. Measured on a station copy (1922 hand
# identifications with a ranking): 0.05 sets aside 7 of them (0.4 %), all of
# them wrong (Downy Woodpecker, Northern Mockingbird in Germany); any value
# from 0.01 to 0.1 sets aside the same 7.
LOCAL_MIN_OCCURRENCE = 0.05
# Without a local ranking a species is asked only when the station knows it:
# local in the window's geography, or identified by hand this often (and not
# known to BirdNET as non-local). Measured on the same copy: every species
# with 1 to 4 hand identifications was either rare or wrong (Black Vulture,
# Northern Mockingbird once each); one click is not enough.
FALLBACK_MIN_CONFIRMATIONS = 5
# Detector score from which a photo counts as clearly showing a bird when the
# clearest photo of a series is chosen. Measured on 8476 bird-presence
# answers, share answered "No bird": below 0.2 25 %, 0.2-0.3 26 %, 0.3-0.4
# 13 %, from 0.4 4.5 %. At 0.2 the station still asked "Is this a
# Haussperling?" about photos showing only a stump. The sharpest photo alone
# would have been grass or twigs instead of a seen bird in 27 of 724 series.
# Series whose best photo stays below it (478 of 720) are asked after the
# rest, never dropped.
QUIZ_BIRD_MIN_SCORE = 0.4
# Series dialog: another photo of the visit starts selected only when its own
# local rank 1 is the answered species, and not when the station itself often
# mixes up its rank 1 and rank 2. A rank-2 share alone is no reason: on the
# station copy it would have unselected 17 % of the photos in Wood Pigeon
# visits (Collared Dove or Rock Dove second), pairs the station corrects in
# 0.2 % and 1.6 % of identifications. The mix-up rate is
# corrections between the two divided by their hand identifications. Measured
# on a station copy: Great/Blue Tit 771 / 4454 = 0.173 (mixed tit visits),
# Magpie/Great Tit 0.071, every other local pair 0.016 or less (pigeons).
# Measured on one station only. At least this many corrections, so one slip
# on a young station does not count. Checked against the station's 3239
# corrections: of the 29 Great/Blue Tit ones with a ranking, rank 1 alone
# would have started 28 selected for the wrong tit, this rule none.
PRECHECK_CONFUSION_MIN_RATE = 0.05
PRECHECK_CONFUSION_MIN_CORRECTIONS = 10
PAIR_MIN_SHARE = 0.10
CLOSE_PAIR_SHARE = 0.25
CONFUSION_MIN_CORRECTIONS = 2
CONFUSION_BONUS = 1.5
CLOSE_BONUS = 1.2
RECENT_TOPIC_WINDOW = 10
RECENT_TOPIC_BRAKE = 0.3
GROUP_WINDOW = 3
GROUP_BRAKE = 0.5
LOCKED_RECENT_TOPICS = 2
# A series answers several photos at once; single photos only come up when no
# bigger series is left. Measured on a station copy: 78 % of questions then
# reach a series of 5 or more photos instead of 29 %.
MIN_SERIES_PHOTOS = 3
MAX_RECENT_TOPICS = 10
MAX_RECENT_SERIES = 3
MAX_EXCLUDED = 500

_NOT_SPECIES = frozenset({"", "background", "Unknown_species"})


@dataclass(frozen=True)
class QuizQuestion:
    """``pair`` asks which of two species; ``yes`` asks about one species."""

    kind: str
    species: tuple[str, ...]
    share: float = 0.0

    @property
    def topic(self) -> str:
        if self.kind == "pair":
            return "pair:" + "|".join(sorted(self.species))
        return "yes:" + self.species[0]

    @property
    def close(self) -> bool:
        return self.kind == "pair" and self.share >= CLOSE_PAIR_SHARE


@dataclass(frozen=True)
class QuizMember:
    detection_id: int
    image_filename: str
    timestamp: str
    thumbnail_url: str
    birds_in_photo: int
    # The species this photo may start selected for in the series dialog, if
    # any (``precheck_species``), and its own most likely local species.
    precheck_species: str | None = None
    likely_species: str | None = None
    # Unselected because the station often mixes up its likely species.
    often_confused: bool = False


@dataclass(frozen=True)
class QuizSeries:
    cover_detection_id: int
    question: QuizQuestion
    members: tuple[QuizMember, ...]
    day: str
    start: str
    end: str
    # The asked photo passes the station's own sharpness floor
    # (``quality_gallery_ok``); unscored photos count as sharp.
    sharp: bool = True
    # The asked photo reaches ``QUIZ_BIRD_MIN_SCORE``: the detector sees a bird.
    bird_seen: bool = True

    @property
    def detection_ids(self) -> tuple[int, ...]:
        return tuple(member.detection_id for member in self.members)


def species_group(species_key: str) -> str:
    """The genus: the app ships no family taxonomy for all birds on earth
    (the GBIF reference holds species synonyms only)."""
    return species_key.split("_", 1)[0]


def topic_group(topic: str) -> str:
    species = topic.split(":", 1)[-1].split("|", 1)[0]
    return species_group(species)


def local_candidates(geography_json: str | None) -> list[tuple[str, float]] | None:
    """Return station-local species by weighted score, or ``None`` without data."""
    if not geography_json:
        return None
    try:
        ranking = json.loads(geography_json).get("ranking")
    except (TypeError, ValueError, AttributeError):
        return None
    if not isinstance(ranking, list):
        return None
    candidates: list[tuple[str, float]] = []
    for entry in ranking:
        if not isinstance(entry, dict):
            continue
        species = str(entry.get("species") or "")
        occurrence = entry.get("occurrence_score")
        weighted = entry.get("weighted_score")
        if (
            species in _NOT_SPECIES
            or not isinstance(occurrence, int | float)
            or not isinstance(weighted, int | float)
            or occurrence < LOCAL_MIN_OCCURRENCE
        ):
            continue
        candidates.append((species, float(weighted)))
    return sorted(candidates, key=lambda item: item[1], reverse=True)


def _without(
    candidates: list[tuple[str, float]] | None, ruled_out: set[str]
) -> list[tuple[str, float]] | None:
    if candidates is None or not ruled_out:
        return candidates
    return [item for item in candidates if item[0] not in ruled_out]


def question_for(
    candidates: list[tuple[str, float]] | None,
    proposed_species: str | None,
    trusted_species: Iterable[str],
) -> QuizQuestion | None:
    """Choose the question for one photo, or none when it cannot be asked fairly."""
    if candidates is None:
        # Without a local ranking the model proposal is asked only for a
        # species the station knows (see ``trusted_fallback_species``).
        proposed = str(proposed_species or "")
        if (
            proposed
            and proposed not in _NOT_SPECIES
            and proposed in set(trusted_species)
        ):
            return QuizQuestion("yes", (proposed,))
        return None
    if not candidates:
        return None
    if len(candidates) >= 2:
        (first, w1), (second, w2) = candidates[0], candidates[1]
        share = w2 / (w1 + w2) if w1 + w2 > 0 else 0.0
        if share >= PAIR_MIN_SHARE:
            return QuizQuestion("pair", (first, second), round(share, 4))
    return QuizQuestion("yes", (candidates[0][0],))


def _geography_ranking(value: str | None) -> list[dict]:
    try:
        ranking = json.loads(value).get("ranking") if value else None
    except (TypeError, ValueError, AttributeError):
        return []
    return [entry for entry in ranking or () if isinstance(entry, dict)]


def trusted_fallback_species(
    geography_values: Iterable[str | None],
    confirmations: Mapping[str, int],
) -> set[str]:
    """Species the fallback may ask about without a local ranking.

    Local species of the window's geography always count. Hand confirmations
    count from ``FALLBACK_MIN_CONFIRMATIONS`` on, but not for a species the
    geography knows and never finds local: six confirmations of the Downy
    Woodpecker on a German station are wrong answers, not a visitor.
    """
    local: set[str] = set()
    ranked: set[str] = set()
    for value in geography_values:
        for entry in _geography_ranking(value):
            species = str(entry.get("species") or "")
            occurrence = entry.get("occurrence_score")
            if species in _NOT_SPECIES or not isinstance(occurrence, int | float):
                continue
            ranked.add(species)
            if occurrence >= LOCAL_MIN_OCCURRENCE:
                local.add(species)
    confirmed = {
        species
        for species, count in confirmations.items()
        if count >= FALLBACK_MIN_CONFIRMATIONS and species not in ranked - local
    }
    return local | confirmed


def _passes_sharpness_floor(row: Mapping[str, object]) -> bool:
    value = row.get("quality_gallery_ok")
    return value is None or float(value) != 0


def quiz_rank_key(row: Mapping[str, object]) -> tuple:
    """The clearest photo first: the sharpest one that shows a bird.

    Above the station's sharpness floor, then a detector score of at least
    ``QUIZ_BIRD_MIN_SCORE``, then crop sharpness. Without a sharpness value
    the aesthetic score, detector score, box quality and the newest ID decide.
    """
    sharpness = row.get("sharpness_score")
    aesthetic = row.get("aesthetic_score")
    score = float(row.get("score") or 0.0)
    return (
        int(_passes_sharpness_floor(row)),
        int(score >= QUIZ_BIRD_MIN_SCORE),
        -1.0 if sharpness is None else float(sharpness),
        -1.0 if aesthetic is None else float(aesthetic),
        score,
        float(row.get("bbox_quality") or 0.0),
        int(row.get("detection_id") or 0),
    )


def precheck_species(
    geography_json: str | None,
    proposed: object = None,
    confusions: Iterable[frozenset[str]] = (),
) -> str | None:
    """The answer for which this photo may start selected, or ``None``.

    Its local rank 1, unless the station often confuses rank 1 and rank 2
    (``load_precheck_confusions``). Without a ranking (no coordinates) the
    classifier proposal, unless the station often confuses it with any
    species. No local species at all: nothing starts selected.
    """
    pairs = set(confusions)
    candidates = local_candidates(geography_json)
    if candidates is None:
        species = str(proposed or "")
        if not species or species in _NOT_SPECIES:
            return None
        return None if any(species in pair for pair in pairs) else species
    if not candidates:
        return None
    first = candidates[0][0]
    if len(candidates) > 1 and frozenset((first, candidates[1][0])) in pairs:
        return None
    return first


def often_confused(
    geography_json: str | None,
    proposed: object = None,
    confusions: Iterable[frozenset[str]] = (),
) -> bool:
    """Whether ``precheck_species`` withholds the photo for a station mix-up."""
    pairs = set(confusions)
    candidates = local_candidates(geography_json)
    if candidates is None:
        species = str(proposed or "")
        return species not in _NOT_SPECIES and any(species in pair for pair in pairs)
    return len(candidates) > 1 and (
        frozenset((candidates[0][0], candidates[1][0])) in pairs
    )


def _thumbnail_url(row: Mapping[str, object]) -> str:
    stamp = str(row.get("timestamp") or "").replace("-", "")
    name = str(row.get("thumbnail_path") or "") or str(
        row.get("image_filename") or ""
    ).replace(".jpg", "_crop_1.webp")
    if len(stamp) < 8 or not name:
        return ""
    day = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
    return "/uploads/derivatives/thumbs/" + quote(f"{day}/{name}")


def photo_thumbnail_url(row: Mapping[str, object]) -> str:
    """The stored crop thumbnail of a detection row, or an empty string."""
    return _thumbnail_url(row)


def build_series(
    rows: Sequence[Mapping[str, object]],
    *,
    geography: Mapping[int, str | None],
    trusted_species: Iterable[str],
    exclude: Iterable[int] = (),
    precheck_confusions: Iterable[frozenset[str]] = (),
    ruled_out: Mapping[int, Iterable[str]] | None = None,
) -> list[QuizSeries]:
    """Group open Review rows into series exactly like Review's event cards.

    ``ruled_out`` holds the quiz "No" notes per photo. A species ruled out for
    one photo is not asked again anywhere in that visit: the next photo of the
    same visit almost always shows the same bird.
    """
    trusted = set(trusted_species)
    confusions = set(precheck_confusions)
    excluded = set(exclude)
    birds: dict[str, int] = {}
    for row in rows:
        if row.get("detection_id"):
            name = str(row.get("image_filename") or "")
            birds[name] = birds.get(name, 0) + 1
    by_day: dict[str, list[Mapping[str, object]]] = {}
    for row in rows:
        stamp = str(row.get("timestamp") or "").replace("-", "")
        by_day.setdefault(stamp[:8], []).append(row)

    series: list[QuizSeries] = []
    for day, day_rows in by_day.items():
        # Local indexes, as in Review, so manual objects never collide.
        events = build_bird_events(
            [
                {
                    **row,
                    "detection_id": index + 1,
                    "species_key": row.get("proposed_species"),
                }
                for index, row in enumerate(day_rows)
            ]
        )
        for event in events:
            members = [
                day_rows[index - 1]
                for index in event.detection_ids
                if day_rows[index - 1].get("detection_id")
            ]
            if not members:
                continue
            members.sort(
                key=lambda row: (str(row["timestamp"]), int(row["detection_id"]))
            )
            ranked = sorted(
                (row for row in members if int(row["detection_id"]) not in excluded),
                key=quiz_rank_key,
                reverse=True,
            )
            if not ranked:
                continue
            not_these = {
                str(species)
                for row in members
                for species in (ruled_out or {}).get(int(row["detection_id"]), ())
            }
            cover, question = None, None
            # Only a "No" moves the question on to the visit's next photo.
            for candidate in ranked if not_these else ranked[:1]:
                candidate_id = int(candidate["detection_id"])
                question = question_for(
                    _without(local_candidates(geography.get(candidate_id)), not_these),
                    str(candidate.get("proposed_species") or ""),
                    trusted - not_these,
                )
                if question is not None:
                    cover = candidate
                    break
            if cover is None or question is None:
                continue
            cover_id = int(cover["detection_id"])
            series.append(
                QuizSeries(
                    cover_detection_id=cover_id,
                    question=question,
                    members=tuple(
                        QuizMember(
                            detection_id=int(row["detection_id"]),
                            image_filename=str(row["image_filename"]),
                            timestamp=str(row["timestamp"]),
                            thumbnail_url=_thumbnail_url(row),
                            birds_in_photo=birds.get(str(row["image_filename"]), 1),
                            precheck_species=precheck_species(
                                geography.get(int(row["detection_id"])),
                                row.get("proposed_species"),
                                confusions,
                            ),
                            likely_species=_likely_species(
                                geography.get(int(row["detection_id"])),
                                row.get("proposed_species"),
                            ),
                            often_confused=often_confused(
                                geography.get(int(row["detection_id"])),
                                row.get("proposed_species"),
                                confusions,
                            ),
                        )
                        for row in members
                    ),
                    day=f"{day[:4]}-{day[4:6]}-{day[6:8]}",
                    start=str(members[0]["timestamp"]),
                    end=str(members[-1]["timestamp"]),
                    sharp=_passes_sharpness_floor(cover),
                    bird_seen=float(cover.get("score") or 0.0) >= QUIZ_BIRD_MIN_SCORE,
                )
            )
    return series


def topic_weight(
    topic: str,
    *,
    photos: int,
    close: bool,
    confusion: bool,
    recent_topics: Sequence[str],
) -> float:
    """Weight one topic: big topics count more, but only logarithmically."""
    weight = math.log2(1 + photos)
    if confusion:
        weight *= CONFUSION_BONUS
    if close:
        weight *= CLOSE_BONUS
    weight *= RECENT_TOPIC_BRAKE ** list(recent_topics[-RECENT_TOPIC_WINDOW:]).count(
        topic
    )
    group = topic_group(topic)
    weight *= GROUP_BRAKE ** sum(
        topic_group(recent) == group for recent in recent_topics[-GROUP_WINDOW:]
    )
    return weight


def draw_series(
    series: Sequence[QuizSeries],
    *,
    rng: random.Random,
    recent_topics: Sequence[str] = (),
    recent_series: Iterable[int] = (),
    confusion_pairs: Iterable[frozenset[str]] = (),
    has_example: Callable[[str], bool] = lambda species: True,
) -> QuizSeries | None:
    """Draw a topic, then a series in it; ``recent_topics`` is oldest first.

    Before the draw the open series are narrowed step by step, each step only
    while something is left: photos in which the detector sees a bird first,
    then sharp photos, then series with an example picture for every option,
    then series of ``MIN_SERIES_PHOTOS`` or more. The other series are asked
    later, never dropped.
    """
    confusions = set(confusion_pairs)
    askable = list(series)
    for preferred in (
        lambda item: item.bird_seen,
        lambda item: item.sharp,
        lambda item: all(has_example(species) for species in item.question.species),
        lambda item: len(item.members) >= MIN_SERIES_PHOTOS,
    ):
        askable = [item for item in askable if preferred(item)] or askable
    topics: dict[str, list[QuizSeries]] = {}
    for item in askable:
        topics.setdefault(item.question.topic, []).append(item)
    if not topics:
        return None

    locked = set(recent_topics[-LOCKED_RECENT_TOPICS:])
    names = sorted(name for name in topics if name not in locked) or sorted(topics)
    weights = [
        topic_weight(
            name,
            photos=sum(len(item.members) for item in topics[name]),
            close=any(item.question.close for item in topics[name]),
            confusion=topics[name][0].question.kind == "pair"
            and frozenset(topics[name][0].question.species) in confusions,
            recent_topics=recent_topics,
        )
        for name in names
    ]
    topic = rng.choices(names, weights=weights, k=1)[0]

    recent = set(recent_series)
    pool = [
        item for item in topics[topic] if not recent.intersection(item.detection_ids)
    ] or topics[topic]
    pool.sort(key=lambda item: item.cover_detection_id)
    return rng.choices(
        pool,
        weights=[
            len(item.members) * (CLOSE_BONUS if item.question.close else 1.0)
            for item in pool
        ],
        k=1,
    )[0]


def presented_options(question: QuizQuestion, rng: random.Random) -> list[str]:
    """Shuffle pair sides so the model's favourite is not always first."""
    options = list(question.species)
    rng.shuffle(options)
    return options


def load_quiz_series(
    conn: sqlite3.Connection,
    *,
    today: date,
    exclude: Iterable[int] = (),
    visitor: str | None = None,
    guest: bool = False,
) -> list[QuizSeries]:
    """Load open Review series of the last ``QUIZ_WINDOW_DAYS`` days.

    The owner's quiz "No" notes always count; a visitor's only for that
    visitor (``visitor`` is their session name). A guest is not asked about
    photos from a false-alarm area: most show no bird, and the owner chose to
    look at them first.
    """
    begin_browse(conn)
    source = browse_source(conn)
    cutoff = (today - timedelta(days=QUIZ_WINDOW_DAYS)).strftime("%Y%m%d")
    rows = [
        dict(row)
        for row in conn.execute(
            f"SELECT * FROM {source} WHERE active AND NOT answered AND NOT admitted "
            f"AND {DAY} >= ? ORDER BY timestamp, object_key",
            (cutoff,),
        )
        if not (guest and held_by_area(row["decision_reasons"]))
    ]
    ids = [int(row["detection_id"]) for row in rows if row.get("detection_id")]
    geography: dict[int, str | None] = {}
    sharpness: dict[int, float | None] = {}
    for start in range(0, len(ids), 400):
        batch = ids[start : start + 400]
        for detection_id, geography_json, sharpness_score in conn.execute(
            "SELECT detection_id, geography_json, sharpness_score FROM detections "
            "WHERE detection_id IN (" + ",".join("?" for _ in batch) + ")",
            batch,
        ):
            geography[int(detection_id)] = geography_json
            sharpness[int(detection_id)] = sharpness_score
    for row in rows:
        if row.get("detection_id"):
            row["sharpness_score"] = sharpness.get(int(row["detection_id"]))
    confirmations = {
        str(species): int(count)
        for species, count in conn.execute(
            """SELECT species_key, COUNT(*) FROM current_human_label_facts
            WHERE scope = 'object' AND fact_type = 'species_identity'
              AND answer_value IN ('confirmed', 'corrected')
              AND species_key IS NOT NULL
            GROUP BY species_key"""
        )
    }
    return build_series(
        rows,
        geography=geography,
        trusted_species=trusted_fallback_species(geography.values(), confirmations),
        exclude=exclude,
        precheck_confusions=load_precheck_confusions(conn),
        ruled_out=ruled_out_species(conn, ids, visitor=visitor),
    )


def _likely_species(geography_json: str | None, proposed: object) -> str | None:
    candidates = local_candidates(geography_json)
    if candidates:
        return candidates[0][0]
    if candidates is None and str(proposed or "") not in _NOT_SPECIES:
        return str(proposed)
    return None


def load_precheck_confusions(conn: sqlite3.Connection) -> set[frozenset[str]]:
    """Species pairs the station often corrects into each other (see
    ``PRECHECK_CONFUSION_MIN_RATE``)."""
    corrections: dict[frozenset[str], int] = {}
    identifications: dict[str, int] = {}
    for proposal, answer, value, count in conn.execute(
        """SELECT proposal_species_key, species_key, answer_value, COUNT(*)
        FROM current_human_label_facts
        WHERE scope = 'object' AND fact_type = 'species_identity'
          AND answer_value IN ('confirmed', 'corrected')
          AND species_key IS NOT NULL
        GROUP BY 1, 2, 3"""
    ):
        identifications[str(answer)] = identifications.get(str(answer), 0) + int(count)
        if (
            value == "corrected"
            and proposal
            and proposal != answer
            and str(proposal) not in _NOT_SPECIES
            and str(answer) not in _NOT_SPECIES
        ):
            pair = frozenset((str(proposal), str(answer)))
            corrections[pair] = corrections.get(pair, 0) + int(count)
    return {
        pair
        for pair, count in corrections.items()
        if count >= PRECHECK_CONFUSION_MIN_CORRECTIONS
        and count / max(sum(identifications.get(species, 0) for species in pair), 1)
        >= PRECHECK_CONFUSION_MIN_RATE
    }


def load_confusion_pairs(conn: sqlite3.Connection) -> set[frozenset[str]]:
    """Species pairs the station has corrected into each other repeatedly."""
    counts: dict[frozenset[str], int] = {}
    for proposal, answer, count in conn.execute(
        """SELECT proposal_species_key, species_key, COUNT(*)
        FROM current_human_label_facts
        WHERE scope = 'object' AND fact_type = 'species_identity'
          AND answer_value = 'corrected'
          AND proposal_species_key IS NOT NULL AND species_key IS NOT NULL
          AND proposal_species_key != species_key
        GROUP BY 1, 2"""
    ):
        pair = frozenset((str(proposal), str(answer)))
        counts[pair] = counts.get(pair, 0) + int(count)
    return {
        pair for pair, count in counts.items() if count >= CONFUSION_MIN_CORRECTIONS
    }


def favorite_species(conn: sqlite3.Connection) -> set[str]:
    """Species with at least one starred photo at this station."""
    source = browse_source(conn)
    return {
        str(row[0])
        for row in conn.execute(
            f"SELECT DISTINCT species_key FROM {source} "
            "WHERE COALESCE(is_favorite, 0) != 0 AND species_key IS NOT NULL"
        )
    }


def favorite_examples(
    conn: sqlite3.Connection,
    species_keys: Iterable[str],
    *,
    avoid: Iterable[int] = (),
) -> dict[str, dict[str, object]]:
    """The station's own starred photo per species, never one being asked about."""
    keys = sorted({key for key in species_keys if key})
    avoided = set(avoid)
    examples: dict[str, dict[str, object]] = {}
    source = browse_source(conn)
    for key in keys:
        for row in conn.execute(
            f"""SELECT detection_id, image_filename, timestamp, thumbnail_path
            FROM {source}
            WHERE species_key = ? AND COALESCE(is_favorite, 0) != 0
              AND detection_id IS NOT NULL AND active
            ORDER BY answered DESC, COALESCE(aesthetic_score, -1) DESC,
                     COALESCE(score, 0) DESC, detection_id DESC
            LIMIT 20""",
            (key,),
        ):
            if int(row[0]) in avoided:
                continue
            url = _thumbnail_url(
                {
                    "timestamp": row[2],
                    "thumbnail_path": row[3],
                    "image_filename": row[1],
                }
            )
            if url:
                examples[key] = {"detection_id": int(row[0]), "url": url}
                break
    return examples


def quiz_photo(
    conn: sqlite3.Connection, detection_id: int, paths: PathManager
) -> bytes | None:
    """The asked photo at the best stored resolution, cropped with context.

    Reads the original when it is still there, otherwise the optimized full
    frame; never the 512 px crop thumbnail, which looks blurred when enlarged.
    """
    bbox_columns, join_sql = effective_bbox_projection_sql(conn)
    row = conn.execute(
        f"""SELECT d.image_filename, {", ".join(bbox_columns)}
        FROM detections d {join_sql}
        WHERE d.detection_id = ?""",
        (int(detection_id),),
    ).fetchone()
    if row is None or any(value is None for value in row[1:]):
        return None
    filename = str(row[0])
    bbox = (float(row[1]), float(row[2]), float(row[3]), float(row[4]))
    if bbox[2] <= 0 or bbox[3] <= 0:
        return None
    for candidate, root in (
        (paths.get_original_path(filename), paths.originals_dir),
        (paths.get_derivative_path(filename, "optimized"), paths.optimized_dir),
    ):
        path = paths.contained_path(candidate, root)
        if path is not None and path.is_file():
            data = encode_context_crop(path, bbox)
            if data:
                return data
    return None
