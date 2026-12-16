"""Quiz answers from logged-out visitors, kept apart from the owner's labels.

The owner's answers are ``human_label_facts`` and need the login. A visitor's
answer is only a note for the owner: it lives in ``guest_quiz_answers``, which
no gallery, retention, thinning, deletion, training or scorer code reads. So a
visitor can never admit, hide, thin, delete or export a photo; that waits
until the owner answers the photo the usual way.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime

from utils.species_names import canonical_species_key, is_known_species

GUEST_ANSWERS = frozenset({"species", "unknown", "no_bird"})


class GuestAnswerError(ValueError):
    """A visitor's answer that cannot be stored."""


@dataclass(frozen=True)
class GuestAnswer:
    guest_answer_id: int
    detection_id: int
    answer: str
    species_key: str | None
    visitor: str
    created_at: str
    image_filename: str
    timestamp: str
    thumbnail_path: str | None


def init_guest_answer_schema(conn: sqlite3.Connection) -> None:
    """Install the visitor answer table.

    ``answered_by`` is always ``guest``: the column marks the rows as visitor
    answers wherever they are read or exported. ``visitor`` is a random token
    of one browser session, never an IP address. A discarded answer keeps its
    row with ``discarded_at`` so the record stays reconstructable. Removing the
    detection removes its visitor answers, like its labels.
    """
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS guest_quiz_answers (
            guest_answer_id INTEGER PRIMARY KEY AUTOINCREMENT,
            detection_id INTEGER NOT NULL
                REFERENCES detections(detection_id) ON DELETE CASCADE,
            answered_by TEXT NOT NULL DEFAULT 'guest'
                CHECK(answered_by = 'guest'),
            answer TEXT NOT NULL
                CHECK(answer IN ('species', 'unknown', 'no_bird')),
            species_key TEXT,
            visitor TEXT NOT NULL CHECK(length(visitor) BETWEEN 8 AND 64),
            created_at TEXT NOT NULL,
            discarded_at TEXT,
            CHECK((answer = 'species') = (species_key IS NOT NULL)),
            UNIQUE(detection_id, visitor)
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_guest_quiz_answers_pending "
        "ON guest_quiz_answers(created_at) WHERE discarded_at IS NULL"
    )


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def photo_is_open(conn: sqlite3.Connection, detection_id: int) -> bool:
    """Whether the photo is still waiting for the owner's answer in Review."""
    row = conn.execute(
        "SELECT active, answered FROM current_observations WHERE detection_id = ?",
        (int(detection_id),),
    ).fetchone()
    return row is not None and bool(row[0]) and not bool(row[1])


def record_guest_answer(
    conn: sqlite3.Connection,
    *,
    detection_id: int,
    answer: object,
    species_key: object,
    visitor: str,
) -> int:
    """Store one visitor answer; one per visitor and photo."""
    if answer not in GUEST_ANSWERS:
        raise GuestAnswerError("unknown answer")
    if answer == "species":
        if not isinstance(species_key, str) or not is_known_species(species_key):
            raise GuestAnswerError("unknown species")
        species_key = canonical_species_key(species_key)
    elif species_key is not None:
        raise GuestAnswerError("only a species answer names a species")
    if not photo_is_open(conn, detection_id):
        raise GuestAnswerError("photo is no longer open")
    try:
        cursor = conn.execute(
            """INSERT INTO guest_quiz_answers
            (detection_id, answer, species_key, visitor, created_at)
            VALUES (?, ?, ?, ?, ?)""",
            (int(detection_id), answer, species_key, visitor, _now()),
        )
    except sqlite3.IntegrityError as exc:
        raise GuestAnswerError("already answered") from exc
    return int(cursor.lastrowid)


_PENDING_SQL = """
    FROM guest_quiz_answers g
    JOIN current_observations o ON o.detection_id = g.detection_id
    WHERE g.discarded_at IS NULL AND o.active AND NOT o.answered
"""


def pending_guest_answers(
    conn: sqlite3.Connection, *, limit: int = 500
) -> list[GuestAnswer]:
    """Visitor answers the owner has neither discarded nor answered over."""
    rows = conn.execute(
        f"""SELECT g.guest_answer_id, g.detection_id, g.answer, g.species_key,
            g.visitor, g.created_at, o.image_filename, o.timestamp,
            o.thumbnail_path
        {_PENDING_SQL}
        ORDER BY g.created_at DESC, g.guest_answer_id DESC LIMIT ?""",
        (int(limit),),
    ).fetchall()
    return [GuestAnswer(*row) for row in rows]


def pending_guest_answer_count(conn: sqlite3.Connection) -> int:
    return int(conn.execute(f"SELECT COUNT(*) {_PENDING_SQL}").fetchone()[0])


def discard_guest_answers(
    conn: sqlite3.Connection, guest_answer_ids: list[int] | None = None
) -> int:
    """Mark the given visitor answers discarded, or all pending ones."""
    if guest_answer_ids is not None and not guest_answer_ids:
        return 0
    sql = "SELECT guest_answer_id, detection_id FROM guest_quiz_answers WHERE discarded_at IS NULL"
    params: list[object] = []
    if guest_answer_ids is not None:
        sql += (
            " AND guest_answer_id IN (" + ",".join("?" for _ in guest_answer_ids) + ")"
        )
        params.extend(int(value) for value in guest_answer_ids)
    # Only answers still waiting: an accepted one stays as it was accepted.
    # One indexed lookup per photo; a join over the observation view would
    # scan every detection.
    waiting = [
        guest_answer_id
        for guest_answer_id, detection_id in conn.execute(sql, params).fetchall()
        if photo_is_open(conn, int(detection_id))
    ]
    if not waiting:
        return 0
    return conn.execute(
        "UPDATE guest_quiz_answers SET discarded_at = ? WHERE guest_answer_id IN ("
        + ",".join("?" for _ in waiting)
        + ")",
        [_now(), *waiting],
    ).rowcount


def label_payload(answer: str, species_key: str | None) -> dict[str, str]:
    """The owner answer that accepting a visitor answer writes."""
    if answer == "species" and species_key:
        return {"species_identity": "corrected", "species_key": species_key}
    if answer == "unknown":
        return {"species_identity": "unknown"}
    if answer == "no_bird":
        return {"object_bird_presence": "absent"}
    raise GuestAnswerError("unknown answer")


_ANSWER_KEYS = (
    "species_identity",
    "species_key",
    "object_bird_presence",
    "image_bird_presence",
    "bbox_quality",
    "bbox_correction",
    "detector_miss",
    "retract",
    "retract_bbox_quality",
)


def check_acceptance(
    conn: sqlite3.Connection,
    guest_answer_id: object,
    detection_ids: object,
    request: dict,
) -> int:
    """Check that an owner answer accepts one visitor answer exactly as shown.

    Accepting is one photo at a time and writes exactly the visitor's answer,
    so the owner never confirms anything they did not see. Returns the id.
    """
    if type(guest_answer_id) is not int or guest_answer_id <= 0:
        raise GuestAnswerError("visitor answer is invalid")
    row = conn.execute(
        """SELECT detection_id, answer, species_key, discarded_at
        FROM guest_quiz_answers WHERE guest_answer_id = ?""",
        (guest_answer_id,),
    ).fetchone()
    if row is None or row[3] is not None or not photo_is_open(conn, int(row[0])):
        raise GuestAnswerError("visitor answer is not waiting")
    if request.get("review_only") is not True:
        raise GuestAnswerError("a visitor answer is accepted for an open photo only")
    if detection_ids != [int(row[0])]:
        raise GuestAnswerError("a visitor answer is accepted for its own photo only")
    expected = label_payload(str(row[1]), row[2])
    given = {key: request[key] for key in _ANSWER_KEYS if request.get(key) is not None}
    if given != expected:
        raise GuestAnswerError("accepting writes the visitor answer unchanged")
    return guest_answer_id
