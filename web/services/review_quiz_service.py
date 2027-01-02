"""Use case: the next Review quiz question for the homepage card."""

from __future__ import annotations

import random
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict
from datetime import date

from config import get_config
from core.guest_answers_core import (
    discard_guest_answers,
    label_payload,
    pending_guest_answer_count,
    pending_guest_answers,
    record_guest_answer,
)
from core.quiz_rejections_core import (
    OWNER,
    RejectionError,
    discard_guest_rejections,
    guest_rejection,
    pending_guest_rejections,
    record_rejection,
    withdraw_rejection,
)
from core.review_quiz_core import (
    MAX_EXCLUDED,
    MAX_RECENT_SERIES,
    MAX_RECENT_TOPICS,
    draw_series,
    favorite_examples,
    favorite_species,
    load_confusion_pairs,
    load_quiz_series,
    photo_thumbnail_url,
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

    Guests answer one photo at a time, so they never reach the series dialog
    that lists them, nor the selection hints it carries.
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
    visitor: str | None = None,
    guest: bool = False,
) -> dict | None:
    """Draw one open series and describe its question, or ``None``.

    ``visitor`` is a logged-out visitor's session name: their own "No" notes
    count for them as well as the owner's.
    """
    rng = rng or random.Random()
    topics = _bounded_topics(recent_topics)
    series = load_quiz_series(
        conn,
        today=today,
        exclude=_bounded_ids(exclude, MAX_EXCLUDED),
        visitor=visitor,
        guest=guest,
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


# ── Visitor answers ─────────────────────────────────────────────────────
# A logged-out visitor's answer is a note for the owner in its own table
# (core.guest_answers_core); nothing that admits, thins, deletes or exports a
# photo reads it. The budget only keeps one browser from flooding that list.
GUEST_VISITOR_KEY = "review_quiz_visitor"
GUEST_ANSWER_LIMIT = 30
GUEST_ANSWER_WINDOW_SECONDS = 600.0


class GuestAnswerLimiter:
    """Answers per key in a sliding window, kept in memory only."""

    def __init__(
        self,
        limit: int = GUEST_ANSWER_LIMIT,
        window_seconds: float = GUEST_ANSWER_WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._limit = limit
        self._window = window_seconds
        self._clock = clock
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def allow(self, *keys: str) -> bool:
        """Count one answer for every key unless any key is over budget."""
        now = self._clock()
        with self._lock:
            for key in list(self._hits):
                recent = [t for t in self._hits[key] if now - t < self._window]
                if recent:
                    self._hits[key] = recent
                else:
                    del self._hits[key]
            if any(len(self._hits.get(key, ())) >= self._limit for key in keys):
                return False
            for key in keys:
                self._hits.setdefault(key, []).append(now)
            return True


guest_answer_limiter = GuestAnswerLimiter()


def visitor_token(current: object) -> str:
    """The session's visitor name: random, never derived from an address."""
    if isinstance(current, str) and 16 <= len(current) <= 64 and current.isalnum():
        return current
    return secrets.token_hex(12)


def save_guest_answer(
    conn: sqlite3.Connection,
    *,
    detection_id: int,
    answer: object,
    species_key: object,
    visitor: str,
) -> int:
    """Store one visitor answer; raises ``GuestAnswerError`` when refused."""
    answer_id = record_guest_answer(
        conn,
        detection_id=detection_id,
        answer=answer,
        species_key=species_key,
        visitor=visitor,
    )
    conn.commit()
    return answer_id


def visitor_answers(conn: sqlite3.Connection) -> list[dict]:
    """Pending visitor answers for the owner's list, newest first."""
    return [
        {
            **asdict(row),
            "thumbnail_url": photo_thumbnail_url(asdict(row)),
            # What Accept writes as the owner's own answer for this photo.
            "accept": {
                "detection_ids": [row.detection_id],
                **label_payload(row.answer, row.species_key),
                "review_only": True,
                "origin": "quiz_guest",
                "guest_answer_id": row.guest_answer_id,
            },
            "visitor_tag": row.visitor[:6],
        }
        for row in pending_guest_answers(conn)
    ]


def visitor_answer_count(conn: sqlite3.Connection) -> int:
    return pending_guest_answer_count(conn) + len(pending_guest_rejections(conn))


def save_rejection(
    conn: sqlite3.Connection,
    *,
    detection_id: int,
    species_keys: object,
    visitor: str | None = None,
    accept: object = None,
) -> str:
    """Store a quiz "No"; raises ``RejectionError`` when refused.

    With ``accept`` the owner takes over a waiting visitor note, which must
    name the same photo and species.
    """
    accepted_ref = None
    if accept is not None:
        note = guest_rejection(conn, accept)
        if note.detection_id != detection_id or set(note.species_keys) != set(
            species_keys if isinstance(species_keys, list) else ()
        ):
            raise RejectionError("accepting writes the visitor note unchanged")
        accepted_ref = note.rejection_ref
    ref = record_rejection(
        conn,
        detection_id=detection_id,
        species_keys=species_keys,
        visitor=visitor,
        accepted_ref=accepted_ref,
    )
    conn.commit()
    return ref


def withdraw_owner_rejection(conn: sqlite3.Connection, rejection_ref: object) -> None:
    """Undo of the owner's quiz "No": the quiz may ask the species again."""
    withdraw_rejection(conn, rejection_ref, answered_by=OWNER)
    conn.commit()


def visitor_rejections(conn: sqlite3.Connection) -> list[dict]:
    """Waiting visitor "No" notes for the owner's list, newest first."""
    return [
        {
            **asdict(note),
            "thumbnail_url": photo_thumbnail_url(asdict(note)),
            # What Accept writes as the owner's own "No" for this photo.
            "accept": {
                "detection_id": note.detection_id,
                "species_keys": list(note.species_keys),
                "accept": note.rejection_ref,
            },
            "visitor_tag": note.visitor[:6],
        }
        for note in pending_guest_rejections(conn)
    ]


def discard_visitor_rejections(
    conn: sqlite3.Connection, rejection_refs: list[str] | None
) -> int:
    count = discard_guest_rejections(conn, rejection_refs)
    conn.commit()
    return count


def discard_visitor_answers(
    conn: sqlite3.Connection, guest_answer_ids: list[int] | None
) -> int:
    """Discard the given visitor answers, or all with ``None``."""
    count = discard_guest_answers(conn, guest_answer_ids)
    conn.commit()
    return count
