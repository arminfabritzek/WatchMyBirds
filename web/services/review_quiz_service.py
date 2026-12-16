"""Use case: the next Review quiz question for the homepage card."""

from __future__ import annotations

import random
import sqlite3
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict
from datetime import date

from config import get_config
from core.review_quiz_core import (
    MAX_EXCLUDED,
    MAX_RECENT_SERIES,
    MAX_RECENT_TOPICS,
    draw_series,
    favorite_examples,
    favorite_species,
    load_confusion_pairs,
    load_quiz_series,
    presented_options,
    topic_group,
)
from core.review_quiz_core import quiz_photo as _quiz_photo
from web.services import auth_service, path_service

# Station photos a logged-out visitor was shown, newest last. Their crops are
# the only ones a guest may load, so guests cannot walk through every photo.
GUEST_PHOTOS_KEY = "review_quiz_guest_photos"
MAX_GUEST_PHOTOS = 20


def quiz_shown(*, logged_in: bool, settings: Mapping[str, object]) -> bool:
    """Whether the homepage Review quiz is shown to this visitor.

    Unset keeps the original behaviour: shown when logged in, hidden when
    logged out. Only a real ``True`` opens it, so a stray string never does.
    """
    key = "REVIEW_QUIZ_LOGGED_IN" if logged_in else "REVIEW_QUIZ_LOGGED_OUT"
    return settings.get(key, logged_in) is True


def quiz_visible(*, logged_in: bool) -> bool:
    """``quiz_shown`` for this station's settings.

    While a Raspberry Pi still waits for its first password, guests get no
    quiz: protected pages are locked until then.
    """
    if not logged_in and auth_service.should_require_password_setup():
        return False
    return quiz_shown(logged_in=logged_in, settings=get_config())


def for_guest(question: dict) -> dict:
    """The question without the other photos of the visit.

    Guests cannot answer, so they never reach the series dialog that lists
    them, nor the selection hints it carries.
    """
    return {**question, "others": []}


def remember_guest_photo(shown: Sequence[object], detection_id: int) -> list[int]:
    """The guest's allowed photos after showing ``detection_id``."""
    ids = [
        value
        for value in _bounded_ids(shown, MAX_GUEST_PHOTOS)
        if value != detection_id
    ]
    return [*ids, detection_id][-MAX_GUEST_PHOTOS:]


def guest_may_see(shown: object, detection_id: int) -> bool:
    """Whether a guest was shown this photo by the quiz."""
    if not isinstance(shown, list):
        return False
    return detection_id in _bounded_ids(shown, MAX_GUEST_PHOTOS)


def _bounded_ids(values: Iterable[object], limit: int) -> list[int]:
    ids: list[int] = []
    for value in values:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            ids.append(value)
        elif isinstance(value, str) and value.isdigit() and int(value) > 0:
            ids.append(int(value))
        if len(ids) >= limit:
            break
    return ids


def _bounded_topics(values: Iterable[object]) -> list[str]:
    topics = [
        value
        for value in values
        if isinstance(value, str)
        and len(value) <= 160
        and (value.startswith("pair:") or value.startswith("yes:"))
    ]
    return topics[-MAX_RECENT_TOPICS:]


def next_question(
    conn: sqlite3.Connection,
    *,
    today: date,
    recent_topics: Sequence[object] = (),
    recent_series: Sequence[object] = (),
    exclude: Sequence[object] = (),
    has_static_example: Callable[[str], bool] = lambda species: False,
    rng: random.Random | None = None,
) -> dict | None:
    """Draw one open series and describe its question, or ``None``."""
    rng = rng or random.Random()
    topics = _bounded_topics(recent_topics)
    series = load_quiz_series(
        conn, today=today, exclude=_bounded_ids(exclude, MAX_EXCLUDED)
    )
    favorites_known = favorite_species(conn)
    chosen = draw_series(
        series,
        rng=rng,
        recent_topics=topics,
        recent_series=_bounded_ids(recent_series, MAX_RECENT_SERIES),
        confusion_pairs=load_confusion_pairs(conn),
        has_example=lambda species: (
            species in favorites_known or has_static_example(species)
        ),
    )
    if chosen is None:
        return None
    cover = next(
        member
        for member in chosen.members
        if member.detection_id == chosen.cover_detection_id
    )
    return {
        "kind": chosen.question.kind,
        "topic": chosen.question.topic,
        "group": topic_group(chosen.question.topic),
        "options": presented_options(chosen.question, rng),
        # The asked photo never carries the model's view of it.
        "cover": {
            key: value
            for key, value in asdict(cover).items()
            if key not in {"precheck_species", "likely_species", "often_confused"}
        },
        "others": [
            asdict(member)
            for member in chosen.members
            if member.detection_id != chosen.cover_detection_id
        ],
        "visit_photos": len(chosen.members),
        "day": chosen.day,
        "start": chosen.start,
        "end": chosen.end,
        "favorites": favorite_examples(
            conn, chosen.question.species, avoid=chosen.detection_ids
        ),
    }


def quiz_photo(
    conn: sqlite3.Connection, detection_id: int, *, output_dir: str
) -> bytes | None:
    """WebP of the asked bird at the best stored resolution, or ``None``."""
    return _quiz_photo(conn, detection_id, path_service.get_path_manager(output_dir))
