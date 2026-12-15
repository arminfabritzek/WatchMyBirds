"""Canonical, append-only human label facts.

This core module owns semantic validation and transaction-neutral writes. It
does not commit: callers own the transaction for each explicit human action.
"""

from __future__ import annotations

import math
import sqlite3
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime


class HumanLabelError(ValueError):
    """Raised when a requested human fact would violate label semantics."""


LABEL_SOURCE_KINDS_V1 = frozenset(
    {
        "watchmybirds_ui",
        "watchmybirds_migration",
        "watchmybirds_bulk_moderation",
    }
)


@dataclass(frozen=True)
class BBox:
    """Normalized top-left x/y/width/height geometry."""

    x: float
    y: float
    w: float
    h: float

    def validated(self) -> BBox:
        values = (self.x, self.y, self.w, self.h)
        if not all(math.isfinite(value) for value in values):
            raise HumanLabelError("bbox coordinates must be finite")
        if not (0.0 <= self.x <= 1.0 and 0.0 <= self.y <= 1.0):
            raise HumanLabelError("bbox origin must be within the frame")
        if not (0.0 < self.w <= 1.0 and 0.0 < self.h <= 1.0):
            raise HumanLabelError("bbox size must be positive and normalized")
        if self.x + self.w > 1.0 or self.y + self.h > 1.0:
            raise HumanLabelError("bbox must not extend beyond the frame")
        return self


@dataclass(frozen=True)
class LabelProvenance:
    """Local provenance captured on every human answer."""

    installation_id: str
    app_version: str
    context: str
    source_kind: str
    source_ref: str | None = None
    created_at: str | None = None

    def values(self) -> tuple[str, str, str, str, str | None, str]:
        installation_id = self.installation_id.strip()
        app_version = self.app_version.strip() or "unknown"
        source_kind = self.source_kind.strip()
        if not installation_id:
            raise HumanLabelError("installation_id is required")
        if self.context not in {"normal_correction", "targeted_training"}:
            raise HumanLabelError("invalid label context")
        if source_kind not in LABEL_SOURCE_KINDS_V1:
            raise HumanLabelError("invalid source_kind")
        created_at = self.created_at or datetime.now(UTC).isoformat()
        return (
            installation_id,
            app_version,
            self.context,
            source_kind,
            self.source_ref,
            created_at,
        )


@dataclass(frozen=True)
class HumanAnswer:
    """Independent facts explicitly asserted in one user action."""

    image_filename: str
    detection_id: int | None = None
    image_bird_presence: str | None = None
    object_bird_presence: str | None = None
    bbox_quality: str | None = None
    bbox_correction: BBox | None = None
    species_identity: str | None = None
    species_key: str | None = None
    detector_miss: bool = False
    retract_bbox_quality: bool = False


def object_training_readiness(
    facts: Iterable[Mapping[str, object]],
) -> dict[str, dict[str, object]]:
    """Derive independent OD/CLS readiness from current object facts.

    These reason codes are the shared semantic contract for the optional UI
    details and the canonical bundle builder. Callers must not infer readiness
    from legacy review columns.
    """
    by_type = {
        str(fact.get("fact_type")): fact
        for fact in facts
        if fact.get("scope") == "object"
    }
    bird_fact = by_type.get("bird_presence")
    bird_value = bird_fact.get("answer_value") if bird_fact else None

    od_reasons: list[str] = []
    cls_reasons: list[str] = []
    if bird_value is None:
        od_reasons.append("object_bird_presence_unknown")
        cls_reasons.append("object_bird_presence_unknown")
    elif bird_value != "present":
        od_reasons.append("object_bird_absent")
        cls_reasons.append("object_bird_absent")

    bbox_fact = by_type.get("bbox_quality")
    bbox_value = bbox_fact.get("answer_value") if bbox_fact else None
    if bbox_value is None:
        od_reasons.append("bbox_quality_unknown")
    elif bbox_value != "suitable":
        od_reasons.append("bbox_unsuitable")

    species_fact = by_type.get("species_identity")
    species_value = species_fact.get("answer_value") if species_fact else None
    species_key = species_fact.get("species_key") if species_fact else None
    if species_value is None:
        cls_reasons.append("species_identity_unknown")
    elif species_value == "unknown":
        cls_reasons.append("species_unknown")
    elif species_value == "wrong":
        cls_reasons.append("species_wrong")
    elif species_value not in {"confirmed", "corrected"}:
        cls_reasons.append("species_identity_unsupported")
    elif not str(species_key or "").strip():
        cls_reasons.append("species_key_missing")

    return {
        "od": {"ready": not od_reasons, "reasons": od_reasons},
        "cls": {"ready": not cls_reasons, "reasons": cls_reasons},
    }


def get_or_create_labeling_installation_id(output_dir: str) -> str:
    """Return the stable local labeling ID without touching telemetry state."""
    from utils.settings import load_settings_yaml, save_settings_yaml

    settings = load_settings_yaml(output_dir)
    existing = str(settings.get("labeling_installation_id") or "").strip().lower()
    if len(existing) == 32 and all(char in "0123456789abcdef" for char in existing):
        return existing

    installation_id = uuid.uuid4().hex
    settings["labeling_installation_id"] = installation_id
    save_settings_yaml(settings, output_dir)
    return installation_id


DERIVED_FROM_SPECIES_ANSWER = "derived:species-answer-implies-bird"


def species_review_state(
    answer_value: str,
    species_key: str | None,
    proposal_species_key: str | None,
) -> str:
    """Classify a human species answer against the immutable proposal."""
    if (
        answer_value not in {"confirmed", "corrected"}
        or not species_key
        or not proposal_species_key
    ):
        return answer_value
    return "confirmed" if species_key == proposal_species_key else "corrected"


def _derived_source_ref(source_ref: str | None) -> str:
    base = (source_ref or "").strip()
    return (
        f"{base}|{DERIVED_FROM_SPECIES_ANSWER}" if base else DERIVED_FROM_SPECIES_ANSWER
    )


def record_human_answer(
    conn: sqlite3.Connection,
    answer: HumanAnswer,
    provenance: LabelProvenance,
) -> list[int]:
    """Persist the independent facts from one explicit action.

    The caller owns commit/rollback. Each non-``None`` answer is stored as an
    independent fact; omitted axes stay unknown.
    """
    if not str(provenance.source_ref or "").startswith("answer:"):
        provenance = replace(
            provenance,
            source_ref="answer:"
            + uuid.uuid4().hex
            + "|"
            + (provenance.source_ref or ""),
        )
    filename = answer.image_filename.strip()
    if not filename:
        raise HumanLabelError("image filename is required")

    if answer.retract_bbox_quality and answer.bbox_quality is not None:
        raise HumanLabelError("bbox quality cannot be set and cleared together")

    fact_ids: list[int] = []
    image_subject_id: int | None = None
    object_subject_id: int | None = None
    proposal_species_key: str | None = None

    if answer.image_bird_presence is not None or answer.detector_miss:
        image_subject_id = ensure_image_subject(conn, filename)

    # A wrong species proposal says nothing about whether the object is a bird.
    object_bird_presence = answer.object_bird_presence
    if object_bird_presence is None and answer.species_identity in {
        "confirmed",
        "corrected",
        "unknown",
    }:
        object_bird_presence = "present"

    object_axes_present = any(
        value is not None
        for value in (
            object_bird_presence,
            answer.bbox_quality,
            answer.bbox_correction,
            answer.species_identity,
        )
    )
    if object_axes_present or answer.retract_bbox_quality:
        if answer.detection_id is None:
            raise HumanLabelError("object facts require detection_id")
        object_subject_id = ensure_object_subject(conn, answer.detection_id)
        subject = conn.execute(
            "SELECT image_filename, proposal_species_key FROM label_subjects WHERE subject_id = ?",
            (object_subject_id,),
        ).fetchone()
        if subject[0] != filename:
            raise HumanLabelError("detection does not belong to image")
        proposal_species_key = subject[1]

    if answer.image_bird_presence == "absent":
        require_no_manual_birds(conn, filename)
        for row in conn.execute(
            "SELECT detection_id FROM detections WHERE image_filename=? ORDER BY detection_id",
            (filename,),
        ).fetchall():
            fact_ids.extend(
                record_human_answer(
                    conn,
                    HumanAnswer(
                        filename,
                        detection_id=int(row[0]),
                        object_bird_presence="absent",
                    ),
                    provenance,
                )
            )

    if answer.image_bird_presence is not None:
        fact_ids.append(
            append_fact(
                conn,
                subject_id=_required_subject(image_subject_id),
                fact_type="bird_presence",
                answer_value=answer.image_bird_presence,
                provenance=provenance,
            )
        )

    if answer.detector_miss:
        fact_ids.append(
            append_fact(
                conn,
                subject_id=_required_subject(image_subject_id),
                fact_type="detector_miss",
                answer_value="reported",
                provenance=provenance,
            )
        )

    if object_bird_presence is not None:
        # A derived fact is tagged in source_ref so a later reader can tell it
        # apart from one the person answered directly.
        presence_provenance = (
            provenance
            if answer.object_bird_presence is not None
            else replace(
                provenance,
                source_ref=_derived_source_ref(provenance.source_ref),
            )
        )
        fact_ids.append(
            append_fact(
                conn,
                subject_id=_required_subject(object_subject_id),
                fact_type="bird_presence",
                answer_value=object_bird_presence,
                provenance=presence_provenance,
            )
        )

    if answer.bbox_quality is not None:
        fact_ids.append(
            append_fact(
                conn,
                subject_id=_required_subject(object_subject_id),
                fact_type="bbox_quality",
                answer_value=answer.bbox_quality,
                provenance=provenance,
            )
        )

    if answer.bbox_correction is not None:
        fact_ids.append(
            append_fact(
                conn,
                subject_id=_required_subject(object_subject_id),
                fact_type="bbox_correction",
                answer_value="provided",
                bbox=answer.bbox_correction,
                provenance=provenance,
            )
        )

    if answer.species_identity is not None:
        stored_species_identity = species_review_state(
            answer.species_identity,
            answer.species_key,
            proposal_species_key,
        )
        fact_ids.append(
            append_fact(
                conn,
                subject_id=_required_subject(object_subject_id),
                fact_type="species_identity",
                answer_value=stored_species_identity,
                species_key=answer.species_key,
                provenance=provenance,
            )
        )
    if answer.retract_bbox_quality:
        retracted = retract_bbox_quality(
            conn,
            image_filename=filename,
            detection_id=answer.detection_id,
            provenance=provenance,
        )
        if retracted is not None:
            fact_ids.append(retracted)

    if not fact_ids and not answer.retract_bbox_quality:
        raise HumanLabelError("answer contains no facts")
    return fact_ids


def retract_answer(
    conn: sqlite3.Connection,
    *,
    image_filename: str,
    detection_id: int | None,
    fact_type: str,
    provenance: LabelProvenance,
) -> list[int]:
    if fact_type not in {
        "bird_presence",
        "species_identity",
        "bbox_quality",
        "bbox_correction",
        "detector_miss",
    }:
        raise HumanLabelError("answer type is invalid")
    if (
        detection_id is not None
        and not conn.execute(
            "SELECT 1 FROM detections WHERE detection_id=? AND image_filename=?",
            (detection_id, image_filename),
        ).fetchone()
    ):
        raise HumanLabelError("detection does not belong to image")
    scope = "image" if detection_id is None else "object"
    current = conn.execute(
        """SELECT * FROM current_human_label_facts WHERE image_filename=?
        AND scope=? AND detection_id IS ? AND fact_type=?""",
        (image_filename, scope, detection_id, fact_type),
    ).fetchone()
    if current is None:
        return []
    current = dict(current)
    source_ref = str(current["source_ref"] or "").split("|derived:")[0]
    if source_ref.startswith("answer:"):
        rows = conn.execute(
            "SELECT * FROM current_human_label_facts WHERE source_ref=? OR source_ref=?",
            (source_ref, _derived_source_ref(source_ref)),
        ).fetchall()
    else:
        rows = [current]
        if fact_type == "species_identity" and current["answer_value"] in {
            "confirmed",
            "corrected",
            "unknown",
        }:
            derived = conn.execute(
                """SELECT * FROM current_human_label_facts WHERE subject_id=?
                AND fact_type='bird_presence' AND source_ref=? AND fact_id=(SELECT MAX(fact_id) FROM human_label_facts WHERE subject_id=? AND fact_type='bird_presence' AND fact_id<?)""",
                (
                    current["subject_id"],
                    _derived_source_ref(source_ref),
                    current["subject_id"],
                    current["fact_id"],
                ),
            ).fetchone()
            if derived is not None:
                rows.append(derived)
    if scope == "image" and fact_type == "bird_presence":
        rows = (
            list(rows)
            + conn.execute(
                "SELECT * FROM current_human_label_facts WHERE source_ref=?",
                (f"migration:image-absence:{current['fact_id']}",),
            ).fetchall()
        )
    return [
        append_fact(
            conn,
            subject_id=row["subject_id"],
            fact_type=row["fact_type"],
            answer_value=None,
            assertion_state="retracted",
            provenance=provenance,
        )
        for row in rows
    ]


UNDO_SOURCE_PREFIX = "undo:"


class UndoConflict(HumanLabelError):
    """Raised when an answer can no longer be undone as a whole."""


@dataclass(frozen=True)
class UndoResult:
    fact_ids: list[int]
    detection_ids: list[int]
    image_filenames: list[str]
    box_corrected_detection_ids: list[int]


def _undo_target_order(item: tuple[sqlite3.Row, sqlite3.Row | None]) -> tuple:
    head, restore = item
    # Withdrawals first and image facts before object facts, so a restored
    # bird-presence never collides with a statement that is about to go.
    # A derived bird-presence is restored before its species fact because
    # retract_answer finds it as the latest presence fact before that one.
    return (
        restore is not None,
        head["scope"] != "image",
        head["fact_type"] != "bird_presence",
        head["fact_id"],
    )


def undo_answer(
    conn: sqlite3.Connection,
    answer_ref: str,
    provenance: LabelProvenance,
) -> UndoResult:
    """Undo one recorded answer by restoring what it replaced.

    Every fact the answer wrote, its derived bird-presence included, goes back
    to its predecessor: an asserted predecessor is appended again, otherwise
    the axis is withdrawn. Nothing is deleted. When any of those facts has
    since been replaced by another action, nothing is written. The caller owns
    the transaction.
    """
    ref = (answer_ref or "").strip()
    if not ref.startswith("answer:") or "|derived:" in ref:
        raise HumanLabelError("Undo reference is invalid")
    rows = conn.execute(
        """
        SELECT f.*, s.scope, s.image_filename, s.detection_id,
               (SELECT successor.source_ref FROM human_label_facts successor
                 WHERE successor.supersedes_fact_id = f.fact_id) AS successor_ref
        FROM human_label_facts f
        JOIN label_subjects s ON s.subject_id = f.subject_id
        WHERE f.source_ref IN (?, ?)
        ORDER BY f.fact_id
        """,
        (ref, _derived_source_ref(ref)),
    ).fetchall()
    if not rows:
        raise UndoConflict("Undo found nothing to restore")

    groups: dict[tuple[int, str], list[sqlite3.Row]] = {}
    for row in rows:
        groups.setdefault((int(row["subject_id"]), str(row["fact_type"])), []).append(
            row
        )

    undo_marker = f"|of:{ref}"

    def undone_by_this(successor_ref: str) -> bool:
        base = successor_ref.split("|derived:")[0]
        return base.startswith(UNDO_SOURCE_PREFIX) and base.endswith(undo_marker)

    replaced = [
        group[-1] for group in groups.values() if group[-1]["successor_ref"] is not None
    ]
    if replaced:
        changed = {
            (row["image_filename"], row["detection_id"])
            for row in replaced
            if not undone_by_this(str(row["successor_ref"]))
        }
        if not changed:
            raise UndoConflict("Undo was already applied")
        count = len(changed)
        noun, pronoun = ("object was", "it") if count == 1 else ("objects were", "them")
        raise UndoConflict(
            f"Undo is not possible: {count} {noun} answered again since. "
            f"Correct {pronoun} under Done."
        )

    plan: list[tuple[sqlite3.Row, sqlite3.Row | None]] = []
    for group in groups.values():
        head = group[-1]
        predecessor_id = group[0]["supersedes_fact_id"]
        predecessor = (
            conn.execute(
                "SELECT * FROM human_label_facts WHERE fact_id = ?",
                (int(predecessor_id),),
            ).fetchone()
            if predecessor_id is not None
            else None
        )
        if predecessor is not None and predecessor["assertion_state"] != "asserted":
            predecessor = None
        if predecessor is None and head["assertion_state"] != "asserted":
            continue
        plan.append((head, predecessor))

    undo_ref = f"{UNDO_SOURCE_PREFIX}{uuid.uuid4().hex}{undo_marker}"
    fact_ids: list[int] = []
    for head, restore in sorted(plan, key=_undo_target_order):
        if restore is None:
            fact_ids.append(
                append_fact(
                    conn,
                    subject_id=int(head["subject_id"]),
                    fact_type=str(head["fact_type"]),
                    answer_value=None,
                    assertion_state="retracted",
                    provenance=replace(provenance, source_ref=undo_ref),
                )
            )
            continue
        bbox = (
            BBox(
                float(restore["bbox_x"]),
                float(restore["bbox_y"]),
                float(restore["bbox_w"]),
                float(restore["bbox_h"]),
            )
            if restore["bbox_x"] is not None
            else None
        )
        derived = DERIVED_FROM_SPECIES_ANSWER in str(restore["source_ref"] or "")
        fact_ids.append(
            append_fact(
                conn,
                subject_id=int(head["subject_id"]),
                fact_type=str(head["fact_type"]),
                answer_value=restore["answer_value"],
                species_key=restore["species_key"],
                bbox=bbox,
                provenance=replace(
                    provenance,
                    source_ref=_derived_source_ref(undo_ref) if derived else undo_ref,
                ),
            )
        )

    return UndoResult(
        fact_ids=fact_ids,
        detection_ids=sorted(
            {
                int(row["detection_id"])
                for row in rows
                if row["detection_id"] is not None
            }
        ),
        image_filenames=sorted({str(row["image_filename"]) for row in rows}),
        box_corrected_detection_ids=sorted(
            {
                int(row["detection_id"])
                for row in rows
                if row["detection_id"] is not None
                and row["fact_type"] == "bbox_correction"
            }
        ),
    )


def retract_species_identity(
    conn: sqlite3.Connection,
    *,
    image_filename: str,
    detection_id: int,
    provenance: LabelProvenance,
) -> int | None:
    ids = retract_answer(
        conn,
        image_filename=image_filename,
        detection_id=detection_id,
        fact_type="species_identity",
        provenance=provenance,
    )
    return ids[0] if ids else None


def retract_bbox_quality(
    conn: sqlite3.Connection,
    *,
    image_filename: str,
    detection_id: int,
    provenance: LabelProvenance,
) -> int | None:
    ids = retract_answer(
        conn,
        image_filename=image_filename,
        detection_id=detection_id,
        fact_type="bbox_quality",
        provenance=provenance,
    )
    return ids[0] if ids else None


def require_no_manual_birds(conn: sqlite3.Connection, filename: str) -> None:
    count = conn.execute(
        "SELECT COUNT(*) FROM manual_objects WHERE image_filename=? AND status='active'",
        (filename,),
    ).fetchone()[0]
    if count:
        noun = "bird" if count == 1 else "birds"
        raise HumanLabelError(f"Remove the {count} {noun} you added by hand first")


def require_no_image_absence(conn: sqlite3.Connection, filename: str) -> None:
    if conn.execute(
        """SELECT 1 FROM current_human_label_facts WHERE image_filename=?
        AND scope='image' AND fact_type='bird_presence' AND answer_value='absent'""",
        (filename,),
    ).fetchone():
        raise HumanLabelError("Withdraw No birds in full image before adding a bird")


def _required_subject(subject_id: int | None) -> int:
    if subject_id is None:  # pragma: no cover - guarded by answer routing
        raise HumanLabelError("required label subject is missing")
    return subject_id


def ensure_image_subject(conn: sqlite3.Connection, image_filename: str) -> int:
    """Return the immutable image subject, creating it when first answered."""
    filename = image_filename.strip()
    if not filename:
        raise HumanLabelError("image filename is required")

    image = conn.execute(
        """
        SELECT filename, detector_model_id, classifier_model_id
        FROM images
        WHERE filename = ?
        """,
        (filename,),
    ).fetchone()
    if image is None:
        raise HumanLabelError("image does not exist")

    conn.execute(
        """
        INSERT OR IGNORE INTO label_subjects (
            scope, image_filename, detector_model_version,
            classifier_model_version, created_at
        ) VALUES ('image', ?, ?, ?, ?)
        """,
        (
            filename,
            image[1],
            image[2],
            datetime.now(UTC).isoformat(),
        ),
    )
    row = conn.execute(
        """
        SELECT subject_id
        FROM label_subjects
        WHERE scope = 'image' AND image_filename = ?
        """,
        (filename,),
    ).fetchone()
    if row is None:  # pragma: no cover - guarded by schema constraints
        raise HumanLabelError("could not create image label subject")
    return int(row[0])


def ensure_object_subject(conn: sqlite3.Connection, detection_id: int) -> int:
    """Return a proposal snapshot for an existing detection."""
    detection = conn.execute(
        """
        SELECT
            d.detection_id,
            d.image_filename,
            d.bbox_x,
            d.bbox_y,
            d.bbox_w,
            d.bbox_h,
            COALESCE(
                NULLIF(d.raw_species_name, ''),
                (
                    SELECT NULLIF(c.cls_class_name, '')
                    FROM classifications c
                    WHERE c.detection_id = d.detection_id
                    ORDER BY c.rank, c.classification_id
                    LIMIT 1
                ),
                NULLIF(d.od_class_name, '')
            ) AS proposal_species_key,
            COALESCE(
                NULLIF(d.detector_model_version, ''),
                NULLIF(d.od_model_id, ''),
                NULLIF(i.detector_model_id, '')
            ) AS detector_model_version,
            COALESCE(
                NULLIF(d.classifier_model_version, ''),
                NULLIF(i.classifier_model_id, '')
            ) AS classifier_model_version
        FROM detections d
        JOIN images i ON i.filename = d.image_filename
        WHERE d.detection_id = ?
        """,
        (int(detection_id),),
    ).fetchone()
    if detection is None:
        raise HumanLabelError("detection does not exist")

    bbox_values = detection[2:6]
    if any(value is None for value in bbox_values):
        raise HumanLabelError("object subject requires a proposal bbox")
    bbox = BBox(*(float(value) for value in bbox_values)).validated()

    conn.execute(
        """
        INSERT OR IGNORE INTO label_subjects (
            scope,
            image_filename,
            detection_id,
            proposal_bbox_x,
            proposal_bbox_y,
            proposal_bbox_w,
            proposal_bbox_h,
            proposal_coordinate_space,
            proposal_species_key,
            detector_model_version,
            classifier_model_version,
            created_at
        ) VALUES ('object', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            detection[1],
            detection[0],
            bbox.x,
            bbox.y,
            bbox.w,
            bbox.h,
            "frame_fraction_xywh_v1",
            detection[6],
            detection[7],
            detection[8],
            datetime.now(UTC).isoformat(),
        ),
    )
    row = conn.execute(
        """
        SELECT subject_id
        FROM label_subjects
        WHERE scope = 'object' AND detection_id = ?
        """,
        (int(detection_id),),
    ).fetchone()
    if row is None:  # pragma: no cover - guarded by schema constraints
        raise HumanLabelError("could not create object label subject")
    return int(row[0])


def append_fact(
    conn: sqlite3.Connection,
    *,
    subject_id: int,
    fact_type: str,
    answer_value: str | None,
    provenance: LabelProvenance,
    assertion_state: str = "asserted",
    species_key: str | None = None,
    bbox: BBox | None = None,
) -> int:
    """Append and supersede one fact without committing the transaction."""
    subject = conn.execute(
        """
        SELECT subject_id, scope, image_filename, detection_id
        FROM label_subjects
        WHERE subject_id = ?
        """,
        (int(subject_id),),
    ).fetchone()
    if subject is None:
        raise HumanLabelError("label subject does not exist")

    if assertion_state not in {"asserted", "retracted"}:
        raise HumanLabelError("invalid assertion state")
    if assertion_state == "retracted":
        if answer_value is not None or species_key is not None or bbox is not None:
            raise HumanLabelError("retraction must not carry an answer payload")
    elif answer_value is None:
        raise HumanLabelError("asserted fact requires an answer")

    if bbox is not None:
        bbox = bbox.validated()
    _reject_presence_conflict(
        conn,
        scope=str(subject[1]),
        image_filename=str(subject[2]),
        fact_type=fact_type,
        answer_value=answer_value,
        assertion_state=assertion_state,
    )

    head = conn.execute(
        """
        SELECT current.fact_id
        FROM human_label_facts current
        WHERE current.subject_id = ?
          AND current.fact_type = ?
          AND NOT EXISTS (
              SELECT 1
              FROM human_label_facts successor
              WHERE successor.supersedes_fact_id = current.fact_id
          )
        """,
        (int(subject_id), fact_type),
    ).fetchone()
    supersedes_fact_id = int(head[0]) if head is not None else None
    (
        installation_id,
        app_version,
        context,
        source_kind,
        source_ref,
        created_at,
    ) = provenance.values()

    cursor = conn.execute(
        """
        INSERT INTO human_label_facts (
            subject_id,
            fact_type,
            assertion_state,
            answer_value,
            species_key,
            bbox_x,
            bbox_y,
            bbox_w,
            bbox_h,
            coordinate_space,
            context,
            source_kind,
            source_ref,
            installation_id,
            app_version,
            created_at,
            supersedes_fact_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            int(subject_id),
            fact_type,
            assertion_state,
            answer_value,
            species_key.strip() if species_key is not None else None,
            bbox.x if bbox is not None else None,
            bbox.y if bbox is not None else None,
            bbox.w if bbox is not None else None,
            bbox.h if bbox is not None else None,
            "frame_fraction_xywh_v1" if bbox is not None else None,
            context,
            source_kind,
            source_ref,
            installation_id,
            app_version,
            created_at,
            supersedes_fact_id,
        ),
    )
    return int(cursor.lastrowid)


def _reject_presence_conflict(
    conn: sqlite3.Connection,
    *,
    scope: str,
    image_filename: str,
    fact_type: str,
    answer_value: str | None,
    assertion_state: str,
) -> None:
    if (
        fact_type != "bird_presence"
        or assertion_state != "asserted"
        or answer_value not in {"present", "absent"}
    ):
        return

    if scope == "image" and answer_value == "absent":
        require_no_manual_birds(conn, image_filename)
        conflict = conn.execute(
            """
            SELECT 1
            FROM current_human_label_facts
            WHERE image_filename = ?
              AND scope = 'object'
              AND fact_type = 'bird_presence'
              AND answer_value = 'present'
            LIMIT 1
            """,
            (image_filename,),
        ).fetchone()
    elif scope == "object" and answer_value == "present":
        conflict = conn.execute(
            """
            SELECT 1
            FROM current_human_label_facts
            WHERE image_filename = ?
              AND scope = 'image'
              AND fact_type = 'bird_presence'
              AND answer_value = 'absent'
            LIMIT 1
            """,
            (image_filename,),
        ).fetchone()
    else:
        conflict = None

    if conflict is not None:
        raise HumanLabelError("bird-presence conflict requires explicit resolution")


def original_model_proposal(
    conn: sqlite3.Connection, *, image_filename: str, detection_id: int | None
) -> dict[str, str | None] | None:
    if detection_id is None:
        return None
    row = conn.execute(
        """SELECT d.raw_species_name, c.cls_class_name
           FROM detections d LEFT JOIN classifications c
             ON c.detection_id = d.detection_id AND c.rank = 1
           WHERE d.detection_id = ? AND d.image_filename = ? LIMIT 1""",
        (detection_id, image_filename),
    ).fetchone()
    if row is None:
        return None
    return {"raw_species_key": row[0], "classifier_species_key": row[1]}
