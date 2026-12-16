"""Quiz "No": this photo is not species X, and nothing more.

A "No" to "Is this a X?" (or "Neither" to "X or Y?") is not an answer in
Review: the photo stays open, keeps its proposal and is not "species
unknown". ``human_label_facts`` has no such fact (its ``wrong`` counts as an
answer and cannot say which species), so the quiz keeps these notes in
``quiz_species_rejections``. Only the quiz reads them, to stop asking a visit
about a species already ruled out; no gallery, retention, thinning, deletion,
training or scorer code does.

The owner's notes steer the owner's quiz on every device. A logged-out
visitor's notes are marked ``guest`` with the visitor's random session name;
they steer only that visitor's questions and wait in Visitor answers for the
owner.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

from core.guest_answers_core import photo_is_open
from utils.species_names import canonical_species_key, is_known_species

OWNER = "owner"
GUEST = "guest"
MAX_SPECIES = 2


class RejectionError(ValueError):
    """A quiz "No" that cannot be stored or withdrawn."""


@dataclass(frozen=True)
class GuestRejection:
    rejection_ref: str
    detection_id: int
    species_keys: tuple[str, ...]
    visitor: str
    created_at: str
    image_filename: str
    timestamp: str
    thumbnail_path: str | None


def init_quiz_rejection_schema(conn: sqlite3.Connection) -> None:
    """Install the table for quiz "No" notes.

    One "No" is one ``rejection_ref`` with a row per ruled-out species (two
    for "Neither"). Withdrawing (owner Undo, or discarding a visitor note)
    sets ``withdrawn_at`` and keeps the rows. Removing the detection removes
    its notes, like its labels.
    """
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS quiz_species_rejections (
            rejection_id INTEGER PRIMARY KEY AUTOINCREMENT,
            rejection_ref TEXT NOT NULL CHECK(length(rejection_ref) = 32),
            detection_id INTEGER NOT NULL
                REFERENCES detections(detection_id) ON DELETE CASCADE,
            species_key TEXT NOT NULL CHECK(length(trim(species_key)) > 0),
            answered_by TEXT NOT NULL CHECK(answered_by IN ('owner', 'guest')),
            visitor TEXT,
            created_at TEXT NOT NULL,
            withdrawn_at TEXT,
            accepted_ref TEXT,
            CHECK((answered_by = 'guest') = (visitor IS NOT NULL)),
            CHECK(visitor IS NULL OR length(visitor) BETWEEN 8 AND 64),
            UNIQUE(rejection_ref, species_key)
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_quiz_species_rejections_detection "
        "ON quiz_species_rejections(detection_id) WHERE withdrawn_at IS NULL"
    )


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _species(values: object) -> tuple[str, ...]:
    if not isinstance(values, list) or not 1 <= len(values) <= MAX_SPECIES:
        raise RejectionError("name one or two species")
    keys: list[str] = []
    for value in values:
        key = canonical_species_key(value) if isinstance(value, str) else ""
        if not key or not is_known_species(key) or key in keys:
            raise RejectionError("species is unknown")
        keys.append(key)
    return tuple(keys)


def record_rejection(
    conn: sqlite3.Connection,
    *,
    detection_id: int,
    species_keys: object,
    visitor: str | None = None,
    accepted_ref: str | None = None,
) -> str:
    """Store "this photo is not these species"; returns the note's reference.

    Without ``visitor`` the note is the owner's. The caller commits.
    """
    keys = _species(species_keys)
    if not photo_is_open(conn, detection_id):
        raise RejectionError("photo is no longer open")
    ref = uuid4().hex
    now = _now()
    conn.executemany(
        """INSERT INTO quiz_species_rejections(
            rejection_ref, detection_id, species_key, answered_by, visitor,
            created_at, accepted_ref)
        VALUES (?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                ref,
                int(detection_id),
                key,
                GUEST if visitor else OWNER,
                visitor,
                now,
                accepted_ref,
            )
            for key in keys
        ],
    )
    return ref


def withdraw_rejection(
    conn: sqlite3.Connection, rejection_ref: object, *, answered_by: str
) -> int:
    """Withdraw one note of ``answered_by``; returns the rows changed."""
    if not isinstance(rejection_ref, str) or len(rejection_ref) != 32:
        raise RejectionError("note is unknown")
    changed = conn.execute(
        """UPDATE quiz_species_rejections SET withdrawn_at = ?
        WHERE rejection_ref = ? AND answered_by = ? AND withdrawn_at IS NULL""",
        (_now(), rejection_ref, answered_by),
    ).rowcount
    if not changed:
        raise RejectionError("note is unknown or already withdrawn")
    return changed


def ruled_out(
    conn: sqlite3.Connection,
    detection_ids: Iterable[int],
    *,
    visitor: str | None = None,
) -> dict[int, set[str]]:
    """Species ruled out per photo: the owner's notes, plus this visitor's."""
    ids = sorted({int(value) for value in detection_ids})
    result: dict[int, set[str]] = {}
    for start in range(0, len(ids), 400):
        batch = ids[start : start + 400]
        for detection_id, species_key in conn.execute(
            "SELECT detection_id, species_key FROM quiz_species_rejections "
            "WHERE withdrawn_at IS NULL AND (answered_by = 'owner' OR visitor = ?) "
            "AND detection_id IN (" + ",".join("?" for _ in batch) + ")",
            [visitor, *batch],
        ):
            result.setdefault(int(detection_id), set()).add(str(species_key))
    return result


def pending_guest_rejections(
    conn: sqlite3.Connection, limit: int = 500
) -> list[GuestRejection]:
    """Visitor "No" notes the owner has not ruled on, newest first.

    A note leaves the list once withdrawn, once its photo is answered, or once
    the owner has ruled out the same species for that photo.
    """
    rows = conn.execute(
        """SELECT g.rejection_ref, g.detection_id, g.visitor,
            MIN(g.created_at), GROUP_CONCAT(g.species_key, ' ')
        FROM quiz_species_rejections g
        WHERE g.answered_by = 'guest' AND g.withdrawn_at IS NULL
        GROUP BY g.rejection_ref
        ORDER BY MIN(g.created_at) DESC, g.rejection_ref
        LIMIT ?""",
        (int(limit),),
    ).fetchall()
    result: list[GuestRejection] = []
    for ref, detection_id, visitor, created_at, keys in rows:
        species = tuple(sorted(str(keys).split()))
        if not photo_is_open(conn, int(detection_id)):
            continue
        owner = ruled_out(conn, [int(detection_id)]).get(int(detection_id), set())
        if set(species) <= owner:
            continue
        photo = conn.execute(
            """SELECT d.image_filename, i.timestamp, d.thumbnail_path
            FROM detections d JOIN images i ON i.filename = d.image_filename
            WHERE d.detection_id = ?""",
            (int(detection_id),),
        ).fetchone()
        if photo is None:
            continue
        result.append(
            GuestRejection(
                rejection_ref=str(ref),
                detection_id=int(detection_id),
                species_keys=species,
                visitor=str(visitor),
                created_at=str(created_at),
                image_filename=str(photo[0]),
                timestamp=str(photo[1]),
                thumbnail_path=photo[2],
            )
        )
    return result


def guest_rejection(conn: sqlite3.Connection, rejection_ref: object) -> GuestRejection:
    """One waiting visitor note, for the owner to accept."""
    for note in pending_guest_rejections(conn):
        if note.rejection_ref == rejection_ref:
            return note
    raise RejectionError("visitor note is not waiting")


def discard_guest_rejections(
    conn: sqlite3.Connection, rejection_refs: list[str] | None
) -> int:
    """Discard the given waiting visitor notes, or all of them."""
    waiting = {note.rejection_ref for note in pending_guest_rejections(conn)}
    if rejection_refs is not None:
        waiting &= {str(ref) for ref in rejection_refs}
    count = 0
    for ref in sorted(waiting):
        count += (
            conn.execute(
                """UPDATE quiz_species_rejections SET withdrawn_at = ?
            WHERE rejection_ref = ? AND answered_by = 'guest'
              AND withdrawn_at IS NULL""",
                (_now(), ref),
            ).rowcount
            and 1
        )
    return count
