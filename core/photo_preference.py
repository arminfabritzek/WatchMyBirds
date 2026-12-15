"""Personal photo scorer: learn this station's favorites from OpenCLIP features.

The nightly aesthetic tagger (``scripts/aesthetic_tag_nightly.py``) owns the
OpenCLIP model. It stores one image embedding per scored crop in
``photo_embeddings`` and calls this module, which needs only numpy:

- ``fit`` learns one direction in feature space from favorites
  (``detections.is_favorite``) against other photos of the same species and
  capture day, blended with today's prompt-pair direction.
- ``cross_validate`` compares that scorer with the prompt pair on held-out
  capture days. ``decide`` turns the comparison into an on/off decision.
- ``apply_scorer`` writes the active scorer's values into
  ``detections.aesthetic_score``, the column every cover, thinning and AI-pick
  ranking already reads. The prompt-pair value stays in
  ``detections.clip_prompt_score``; ``detections.aesthetic_scorer`` names the
  scorer that produced ``aesthetic_score``, so one ranking never compares the
  two scales.

Nothing here leaves the station, and no model ships with the application.
docs/COVER_SELECTION.md describes the method, the threshold and its evidence.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

EMBEDDING_DIM = 512
PROMPT_SCORER = "prompt"
# Rows that lost a personal score because their features were missing. The
# backfill embeds them first; the prompt scorer restores their prompt value.
PENDING_SCORER = "pending"
_IS_PROMPT_SQL = "COALESCE(aesthetic_scorer, 'prompt') = 'prompt'"
PERSONAL_PREFIX = "personal:"

# Evidence for these numbers (162 favorites, 109 species-days, see
# docs/COVER_SELECTION.md): with 20 favorites the learned direction was worse
# than the prompt pair, about 40 broke even, 80 and more gained reliably.
MIN_FAVORITES = 40
# Below about 30 held-out groups the standard error of the paired difference
# is itself too unstable to test against.
MIN_GROUPS = 30
# Five day-wise folds with at least two capture days each.
MIN_DAYS = 10
FOLDS = 5
# Comparison photos per favorite species-day; bounds feature backfill and
# keeps one busy day from outweighing many quiet ones.
COMPARISONS_PER_GROUP = 20
# Weight of the prompt-pair direction against the learned direction, both
# scaled to unit spread within a species-day.
PROMPT_WEIGHT = 0.5
# One-sided 95 % lower bound of the mean per-group improvement must exceed 0
# before the personal scorer takes over. Once active it stays while the
# improvement estimate remains positive, so it does not flip every night.
ACTIVATION_Z = 1.645
# Each switch or retraining rewrites every scored photo, which also refreshes
# the browse index. An active scorer is therefore retrained at most weekly.
RETRAIN_INTERVAL = timedelta(days=7)
# How long the homepage and Favorites page announce a switch, and how many
# before/after species examples the announcement shows.
DELETION_DELAY = timedelta(hours=12)
NOTICE_DAYS = 7
NOTICE_EXAMPLES = 3
# The owner's choice: "auto" lets a passing scorer take over; "standard"
# keeps the prompt pair until the owner turns their taste back on.
CHOICE_AUTO = "auto"
CHOICE_STANDARD = "standard"

_GROUP_DAY = "substr(replace(o.timestamp, '-', ''), 1, 8)"


def init_photo_preference_schema(conn: sqlite3.Connection) -> None:
    """Create the feature and scorer tables and the score-provenance columns."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS photo_embeddings (
            detection_id INTEGER PRIMARY KEY
                REFERENCES detections(detection_id) ON DELETE CASCADE,
            model TEXT NOT NULL,
            vector BLOB NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS photo_scorer_models (
            model_id INTEGER PRIMARY KEY AUTOINCREMENT,
            trained_at TEXT NOT NULL,
            embedding_model TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            favorites INTEGER NOT NULL,
            groups INTEGER NOT NULL,
            days INTEGER NOT NULL,
            metrics_json TEXT NOT NULL,
            weights BLOB,
            center REAL,
            passed INTEGER NOT NULL DEFAULT 0,
            active INTEGER NOT NULL DEFAULT 0,
            reason TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS photo_preference_state (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    columns = {row[1] for row in conn.execute("PRAGMA table_info(detections)")}
    for name, kind in (("clip_prompt_score", "REAL"), ("aesthetic_scorer", "TEXT")):
        if name not in columns:
            conn.execute(f"ALTER TABLE detections ADD COLUMN {name} {kind}")


# --- Features ------------------------------------------------------------------


def encode_vector(vector: np.ndarray) -> bytes:
    """Store a unit-length embedding compactly (float16, 1 KiB)."""
    flat = np.asarray(vector, dtype=np.float64).reshape(-1)
    if flat.shape[0] != EMBEDDING_DIM:
        raise ValueError(f"expected {EMBEDDING_DIM} values, got {flat.shape[0]}")
    return flat.astype("<f2").tobytes()


def decode_vectors(blobs: Sequence[bytes]) -> np.ndarray:
    if not blobs:
        return np.zeros((0, EMBEDDING_DIM))
    joined = np.frombuffer(b"".join(blobs), dtype="<f2")
    return joined.reshape(len(blobs), EMBEDDING_DIM).astype(np.float64)


def store_embedding(
    conn: sqlite3.Connection,
    detection_id: int,
    model: str,
    vector: np.ndarray,
    prompt_score: float,
    *,
    now: str | None = None,
    keep_prompt_score: bool = False,
) -> None:
    """Keep one crop's features and its prompt-pair value.

    ``keep_prompt_score`` is for photos scored earlier: their prompt-pair value
    stays as it was and the fresh one only fills a gap. Older crops were often
    scored from another crop or tagger version, and the standard choice must
    not change because features were added.
    """
    conn.execute(
        "INSERT OR REPLACE INTO photo_embeddings VALUES (?, ?, ?, ?)",
        (
            int(detection_id),
            model,
            encode_vector(vector),
            now or datetime.now(UTC).isoformat(),
        ),
    )
    if keep_prompt_score:
        conn.execute(
            f"""UPDATE detections
                   SET clip_prompt_score = COALESCE(
                       clip_prompt_score,
                       CASE WHEN {_IS_PROMPT_SQL} THEN aesthetic_score END,
                       ?)
                 WHERE detection_id = ?""",
            (float(prompt_score), int(detection_id)),
        )
        return
    conn.execute(
        "UPDATE detections SET clip_prompt_score = ? WHERE detection_id = ?",
        (float(prompt_score), int(detection_id)),
    )


def store_missing(conn: sqlite3.Connection, detection_id: int, model: str) -> None:
    """Remember that a crop could not be read, so the backlog moves on.

    An empty vector marks the attempt; such a photo cannot hold a personal
    score. Re-scoring the detection later replaces the marker.
    """
    conn.execute(
        "INSERT OR REPLACE INTO photo_embeddings VALUES (?, ?, ?, ?)",
        (int(detection_id), model, b"", datetime.now(UTC).isoformat()),
    )


def prune_orphan_embeddings(conn: sqlite3.Connection) -> int:
    """Remove features of deleted detections (connections without FK cascade)."""
    return conn.execute(
        """DELETE FROM photo_embeddings WHERE NOT EXISTS (
            SELECT 1 FROM detections d WHERE d.detection_id = photo_embeddings.detection_id)"""
    ).rowcount


@dataclass(frozen=True)
class _Member:
    detection_id: int
    image_filename: str
    thumbnail_path: str
    species_key: str
    day: str
    favorite: bool
    vector: bytes | None  # None: never embedded; b"": crop unreadable


def _sample_order(detection_id: int) -> tuple[int, int]:
    # A fixed pseudo-random order, so every night draws the same comparisons.
    return ((detection_id * 2654435761) % 4294967296, detection_id)


def _day_bounds(day: str) -> list[tuple[str, str]]:
    following = (datetime.strptime(day, "%Y%m%d") + timedelta(days=1)).strftime(
        "%Y%m%d"
    )
    dashed = f"{day[:4]}-{day[4:6]}-{day[6:]}"
    following_dashed = f"{following[:4]}-{following[4:6]}-{following[6:]}"
    return [(day, following), (dashed, following_dashed)]


def _training_members(conn: sqlite3.Connection, model: str) -> list[_Member]:
    """Favorites plus up to ``COMPARISONS_PER_GROUP`` other admitted photos of
    each favorite's species and capture day, with whatever features exist.

    Reads ``current_observations`` one favorite day at a time so the view's
    timestamp filter keeps the query cheap on a large archive.
    """
    known = """o.detection_id IS NOT NULL AND o.active
        AND o.species_key IS NOT NULL AND o.species_key != 'Unknown_species'
        AND o.thumbnail_path IS NOT NULL"""
    favorite_groups: dict[str, set[str]] = {}
    for species, day in conn.execute(
        f"""SELECT DISTINCT o.species_key, {_GROUP_DAY} FROM current_observations o
        WHERE COALESCE(o.is_favorite, 0) != 0 AND {known}"""
    ):
        if day and len(day) == 8 and day.isdigit():
            favorite_groups.setdefault(day, set()).add(species)
    members: list[_Member] = []
    for day in sorted(favorite_groups):
        (start, end), (dashed_start, dashed_end) = _day_bounds(day)
        rows = conn.execute(
            f"""SELECT o.detection_id, o.image_filename, o.thumbnail_path,
                   o.species_key, (COALESCE(o.is_favorite, 0) != 0), o.admitted,
                   e.vector
            FROM current_observations o
            LEFT JOIN photo_embeddings e
              ON e.detection_id = o.detection_id AND e.model = ?
            WHERE ((o.timestamp >= ? AND o.timestamp < ?)
                   OR (o.timestamp >= ? AND o.timestamp < ?))
              AND {known}""",
            (model, start, end, dashed_start, dashed_end),
        ).fetchall()
        by_species: dict[str, list[tuple]] = {}
        for row in rows:
            if row[3] in favorite_groups[day] and (row[4] or row[5]):
                by_species.setdefault(row[3], []).append(row)
        for species in sorted(by_species):
            group = by_species[species]
            others = sorted(
                (row for row in group if not row[4]),
                key=lambda row: _sample_order(int(row[0])),
            )[:COMPARISONS_PER_GROUP]
            chosen = [row for row in group if row[4]] + others
            for row in sorted(chosen, key=lambda row: int(row[0])):
                members.append(
                    _Member(
                        detection_id=int(row[0]),
                        image_filename=str(row[1]),
                        thumbnail_path=str(row[2]),
                        species_key=str(species),
                        day=day,
                        favorite=bool(row[4]),
                        vector=None if row[6] is None else bytes(row[6]),
                    )
                )
    return members


_SCORED_BACKLOG = """FROM detections d
    LEFT JOIN photo_embeddings e ON e.detection_id = d.detection_id AND e.model = ?
    WHERE e.detection_id IS NULL AND d.thumbnail_path IS NOT NULL
      AND (d.aesthetic_score IS NOT NULL OR d.aesthetic_scorer = ?)"""


def embedding_backlog(
    conn: sqlite3.Connection, model: str, limit: int
) -> list[dict[str, Any]]:
    """Detections that still need features, most useful first.

    First favorites and their comparison photos, which the scorer trains on;
    then photos that already carry a score, newest first, so a scorer switch
    can rescore all of them on one scale.
    """
    if limit <= 0:
        return []
    rows = [
        {
            "detection_id": member.detection_id,
            "image_filename": member.image_filename,
            "thumbnail_path": member.thumbnail_path,
        }
        for member in _training_members(conn, model)
        if member.vector is None
    ][:limit]
    seen = {row["detection_id"] for row in rows}
    if len(rows) < limit:
        for detection_id, image_filename, thumbnail_path in conn.execute(
            f"""SELECT d.detection_id, d.image_filename, d.thumbnail_path
            {_SCORED_BACKLOG} ORDER BY d.detection_id DESC LIMIT ?""",
            (model, PENDING_SCORER, limit + len(seen)),
        ):
            if detection_id in seen:
                continue
            rows.append(
                {
                    "detection_id": detection_id,
                    "image_filename": image_filename,
                    "thumbnail_path": thumbnail_path,
                }
            )
            if len(rows) >= limit:
                break
    return rows


def backlog_counts(conn: sqlite3.Connection, model: str) -> dict[str, int]:
    training = sum(member.vector is None for member in _training_members(conn, model))
    scored = conn.execute(
        f"SELECT COUNT(*) {_SCORED_BACKLOG}", (model, PENDING_SCORER)
    ).fetchone()[0]
    return {"training": int(training), "scored": int(scored)}


# --- Training data ---------------------------------------------------------------


@dataclass(frozen=True)
class TrainingSet:
    detection_ids: np.ndarray
    vectors: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    days: np.ndarray

    @property
    def favorites(self) -> int:
        return int(self.labels.sum())

    def fingerprint(self) -> str:
        favorites = self.detection_ids[self.labels == 1]
        text = ",".join(str(int(v)) for v in sorted(favorites))
        text += f"|{len(self.detection_ids)}"
        return hashlib.sha256(text.encode()).hexdigest()[:16]


def load_training_set(conn: sqlite3.Connection, model: str) -> TrainingSet:
    """Favorites and comparison photos of their species-days that have features.

    Only species-days with at least one favorite and one comparison count.
    """
    members = [m for m in _training_members(conn, model) if m.vector]
    keys: dict[tuple[str, str], list[_Member]] = {}
    for member in members:
        keys.setdefault((member.species_key, member.day), []).append(member)
    kept = [
        member
        for group in keys.values()
        if 0 < sum(m.favorite for m in group) < len(group)
        for member in group
    ]
    group_ids: dict[tuple[str, str], int] = {}
    groups = [
        group_ids.setdefault((m.species_key, m.day), len(group_ids)) for m in kept
    ]
    return TrainingSet(
        detection_ids=np.array([m.detection_id for m in kept], dtype=np.int64),
        vectors=decode_vectors([m.vector for m in kept if m.vector]),
        labels=np.array([int(m.favorite) for m in kept], dtype=np.int64),
        groups=np.array(groups, dtype=np.int64),
        days=np.array([m.day for m in kept]),
    )


# --- Method ----------------------------------------------------------------------


@dataclass(frozen=True)
class Scorer:
    """``sigmoid(vector @ weights - center)``; higher means more like a favorite."""

    weights: np.ndarray
    center: float
    label: str = ""

    def score(self, vectors: np.ndarray) -> np.ndarray:
        raw = np.atleast_2d(vectors) @ self.weights - self.center
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -60.0, 60.0)))


def _within_group_centered(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = np.array(values, dtype=np.float64, copy=True)
    for group in np.unique(groups):
        members = groups == group
        out[members] -= out[members].mean(axis=0)
    return out


def _pooled_spread(values: np.ndarray, groups: np.ndarray) -> float:
    spread = float(_within_group_centered(values, groups).std())
    return spread if spread > 1e-12 else 1.0


def fit(
    vectors: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    prompt_direction: np.ndarray,
    *,
    prompt_weight: float = PROMPT_WEIGHT,
) -> Scorer:
    """Learn which way favorites differ from same-species, same-day photos.

    Subtracting each species-day's mean removes species, light and camera
    position, leaving what made a photo the chosen one that day. The mean
    favorite-minus-other difference, divided by each feature's variance, is a
    closed-form linear discriminant: no optimiser, no tuning, cheap on a Pi.
    It is then blended with the prompt-pair direction, which keeps the scorer
    close to today's behaviour while favorites are few.
    """
    positive = labels == 1
    if not positive.any() or positive.all():
        raise ValueError("training needs favorites and comparison photos")
    centered = _within_group_centered(vectors, groups)
    variance = vectors.std(axis=0) ** 2 + 1e-6
    direction = (centered[positive].mean(0) - centered[~positive].mean(0)) / variance
    learned = direction / _pooled_spread(vectors @ direction, groups)
    prompt = prompt_direction / _pooled_spread(vectors @ prompt_direction, groups)
    weights = learned + prompt_weight * prompt
    return Scorer(weights=weights, center=float(np.mean(vectors @ weights)))


def _group_metrics(
    scores: np.ndarray, labels: np.ndarray, groups: np.ndarray
) -> dict[int, tuple[float, float, float]]:
    """Per group: share of favorite/other pairs ranked right, top-1 and top-3 hit."""
    out: dict[int, tuple[float, float, float]] = {}
    for group in np.unique(groups):
        members = np.where(groups == group)[0]
        good = scores[members[labels[members] == 1]]
        other = scores[members[labels[members] == 0]]
        if not len(good) or not len(other):
            continue
        wins = (good[:, None] > other[None, :]).sum()
        ties = (good[:, None] == other[None, :]).sum()
        pair = float((wins + 0.5 * ties) / (len(good) * len(other)))
        ranked = members[np.argsort(-scores[members], kind="stable")]
        out[int(group)] = (
            pair,
            float(labels[ranked[0]] == 1),
            float(labels[ranked[:3]].max() == 1),
        )
    return out


@dataclass(frozen=True)
class Evaluation:
    favorites: int
    groups: int
    days: int
    prompt: dict[str, float]
    personal: dict[str, float]
    mean_gain: float
    gain_se: float

    @property
    def lower_bound(self) -> float:
        return self.mean_gain - ACTIVATION_Z * self.gain_se

    def as_dict(self) -> dict[str, Any]:
        return {
            "favorites": self.favorites,
            "groups": self.groups,
            "days": self.days,
            "prompt": self.prompt,
            "personal": self.personal,
            "mean_gain": self.mean_gain,
            "gain_se": self.gain_se,
            "lower_bound": self.lower_bound,
        }


def cross_validate(
    data: TrainingSet,
    prompt_direction: np.ndarray,
    *,
    folds: int = FOLDS,
    prompt_weight: float = PROMPT_WEIGHT,
) -> Evaluation:
    """Score every capture day with a scorer trained on the other days only.

    Days are assigned to folds in date order, round robin. The comparison is
    paired: both scorers rank the same held-out species-day groups.
    """
    distinct = sorted(set(data.days.tolist()))
    fold_of_day = {day: index % folds for index, day in enumerate(distinct)}
    fold = np.array([fold_of_day[day] for day in data.days.tolist()])
    personal = np.zeros(len(data.labels))
    for k in range(folds):
        train, test = fold != k, fold == k
        if not test.any():
            continue
        train_labels = data.labels[train]
        if not train_labels.any() or train_labels.all():
            personal[test] = data.vectors[test] @ prompt_direction
            continue
        scorer = fit(
            data.vectors[train],
            train_labels,
            data.groups[train],
            prompt_direction,
            prompt_weight=prompt_weight,
        )
        personal[test] = data.vectors[test] @ scorer.weights
    prompt = data.vectors @ prompt_direction
    by_prompt = _group_metrics(prompt, data.labels, data.groups)
    by_personal = _group_metrics(personal, data.labels, data.groups)
    common = sorted(set(by_prompt) & set(by_personal))
    gains = np.array([by_personal[g][0] - by_prompt[g][0] for g in common])

    def summary(table: dict[int, tuple[float, float, float]]) -> dict[str, float]:
        if not common:
            return {"pair_auc": 0.0, "top1": 0.0, "top3": 0.0}
        values = np.array([table[g] for g in common])
        return {
            "pair_auc": float(values[:, 0].mean()),
            "top1": float(values[:, 1].mean()),
            "top3": float(values[:, 2].mean()),
        }

    se = float(gains.std(ddof=1) / math.sqrt(len(gains))) if len(gains) > 1 else 0.0
    return Evaluation(
        favorites=data.favorites,
        groups=len(common),
        days=len(distinct),
        prompt=summary(by_prompt),
        personal=summary(by_personal),
        mean_gain=float(gains.mean()) if len(gains) else 0.0,
        gain_se=se,
    )


def decide(
    favorites: int,
    groups: int,
    days: int,
    evaluation: Evaluation | None,
    *,
    currently_active: bool,
) -> tuple[bool, str]:
    """Return whether the personal scorer passes, with a reason for the log."""
    if favorites < MIN_FAVORITES:
        return False, f"{favorites} of {MIN_FAVORITES} favorites with comparison photos"
    if groups < MIN_GROUPS:
        return False, f"{groups} of {MIN_GROUPS} species-days with a favorite"
    if days < MIN_DAYS:
        return False, f"{days} of {MIN_DAYS} capture days with a favorite"
    if evaluation is None:
        return False, "not evaluated"
    gain = f"gain {evaluation.mean_gain:+.3f} ± {evaluation.gain_se:.3f}"
    if currently_active and evaluation.mean_gain > 0:
        return True, f"still better than the prompt pair ({gain})"
    if evaluation.lower_bound > 0:
        return True, f"better than the prompt pair ({gain})"
    return False, f"not reliably better than the prompt pair ({gain})"


# --- State -----------------------------------------------------------------------


@dataclass(frozen=True)
class ScorerState:
    model_id: int
    trained_at: datetime
    fingerprint: str
    passed: bool
    active: bool
    reason: str
    favorites: int
    metrics: dict[str, Any]
    scorer: Scorer | None


def latest_state(conn: sqlite3.Connection) -> ScorerState | None:
    row = conn.execute(
        """SELECT model_id, trained_at, fingerprint, passed, active, reason,
                  favorites, metrics_json, weights, center
           FROM photo_scorer_models ORDER BY model_id DESC LIMIT 1"""
    ).fetchone()
    if row is None:
        return None
    model_id, trained_at, fingerprint, passed, active, reason = row[:6]
    scorer = None
    if row[8] is not None:
        scorer = Scorer(
            weights=np.frombuffer(row[8], dtype="<f4").astype(np.float64),
            center=float(row[9] or 0.0),
            # Hash, not the row id: a row merged from another station's backup
            # must never look as if this station's scorer had produced it.
            label=f"{PERSONAL_PREFIX}{hashlib.sha256(row[8]).hexdigest()[:12]}",
        )
    return ScorerState(
        model_id=int(model_id),
        trained_at=datetime.fromisoformat(trained_at),
        fingerprint=str(fingerprint),
        passed=bool(passed),
        active=bool(active),
        reason=str(reason),
        favorites=int(row[6]),
        metrics=json.loads(row[7] or "{}"),
        scorer=scorer,
    )


def read_state(conn: sqlite3.Connection) -> dict[str, str]:
    """Owner choice and switch bookkeeping; empty on a database without it.

    Keys: ``choice`` (``auto``/``standard``), ``applied`` (scorer label the
    stored scores use), ``switched_at`` (UTC time the personal scorer took
    over), ``picks_scorer`` (label the AI picks were chosen with),
    ``notice_dismissed_at`` and ``examples`` (JSON).
    """
    try:
        return dict(conn.execute("SELECT key, value FROM photo_preference_state"))
    except sqlite3.OperationalError:
        return {}


def write_state(
    conn: sqlite3.Connection, now: datetime | None = None, **values: str
) -> None:
    stamp = (now or datetime.now(UTC)).isoformat()
    conn.executemany(
        "INSERT OR REPLACE INTO photo_preference_state VALUES (?, ?, ?)",
        [(key, str(value), stamp) for key, value in values.items()],
    )


def _scorer_by_label(conn: sqlite3.Connection, label: str) -> Scorer | None:
    for weights, center in conn.execute(
        "SELECT weights, center FROM photo_scorer_models "
        "WHERE weights IS NOT NULL ORDER BY model_id DESC"
    ):
        if f"{PERSONAL_PREFIX}{hashlib.sha256(weights).hexdigest()[:12]}" == label:
            return Scorer(
                weights=np.frombuffer(weights, dtype="<f4").astype(np.float64),
                center=float(center or 0.0),
                label=label,
            )
    return None


def applied_scorer(conn: sqlite3.Connection) -> Scorer | None:
    """The scorer whose scale the stored ``aesthetic_score`` values use now.

    New photos are scored with it, so a switch decided later in the night, by
    the owner or by a retraining, never leaves photos on two scales.
    """
    label = read_state(conn).get("applied", PROMPT_SCORER)
    if not label.startswith(PERSONAL_PREFIX):
        return None
    return _scorer_by_label(conn, label)


def active_scorer(conn: sqlite3.Connection) -> Scorer | None:
    """The personal scorer to use tonight, or ``None`` for the prompt pair.

    ``None`` as well while the owner chose the standard choice.
    """
    if read_state(conn).get("choice") == CHOICE_STANDARD:
        return None
    state = latest_state(conn)
    if state is None or not state.active:
        return None
    return state.scorer


def _record(
    conn: sqlite3.Connection,
    *,
    now: datetime,
    model: str,
    data: TrainingSet,
    evaluation: Evaluation | None,
    scorer: Scorer | None,
    passed: bool,
    active: bool,
    reason: str,
    backlog: dict[str, int],
) -> int:
    metrics = evaluation.as_dict() if evaluation is not None else {}
    metrics["backlog"] = backlog
    cursor = conn.execute(
        """INSERT INTO photo_scorer_models (trained_at, embedding_model, fingerprint,
            favorites, groups, days, metrics_json, weights, center, passed, active, reason)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            now.isoformat(),
            model,
            data.fingerprint(),
            data.favorites,
            len(set(data.groups.tolist())),
            len(set(data.days.tolist())),
            json.dumps(metrics, sort_keys=True),
            None if scorer is None else scorer.weights.astype("<f4").tobytes(),
            None if scorer is None else scorer.center,
            int(passed),
            int(active),
            reason,
        ),
    )
    return int(cursor.lastrowid)


def update_scorer(
    conn: sqlite3.Connection,
    model: str,
    prompt_direction: np.ndarray | Callable[[], np.ndarray],
    *,
    now: datetime | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Retrain and re-evaluate when due; record the decision. Caller commits.

    ``prompt_direction`` may be a callable, so the caller loads CLIP only when
    training is actually due.
    """
    now = now or datetime.now(UTC)
    previous = latest_state(conn)
    backlog = backlog_counts(conn, model)
    if backlog["training"]:
        return {
            "trained": False,
            "reason": f"waiting for features of {backlog['training']} training photos",
        }
    data = load_training_set(conn, model)
    if not force and previous is not None:
        unchanged = data.fingerprint() == previous.fingerprint
        waiting = previous.passed and not previous.active
        recent = now - previous.trained_at < RETRAIN_INTERVAL
        if (unchanged and not waiting) or (previous.active and recent):
            return {"trained": False, "reason": "no retraining due"}

    if callable(prompt_direction):
        prompt_direction = prompt_direction()
    groups = len(set(data.groups.tolist()))
    days = len(set(data.days.tolist()))
    currently_active = previous is not None and previous.active
    evaluation = None
    if data.favorites >= MIN_FAVORITES and groups >= MIN_GROUPS and days >= MIN_DAYS:
        evaluation = cross_validate(data, prompt_direction)
    passed, reason = decide(
        data.favorites,
        evaluation.groups if evaluation else groups,
        days,
        evaluation,
        currently_active=currently_active,
    )
    scorer = None
    if data.favorites and data.favorites < len(data.labels):
        scorer = fit(data.vectors, data.labels, data.groups, prompt_direction)
    active = passed and scorer is not None
    if active and backlog["scored"]:
        # Switching now would rank part of the archive on each scale.
        active = False
        reason += f"; waiting for features of {backlog['scored']} scored photos"
    model_id = _record(
        conn,
        now=now,
        model=model,
        data=data,
        evaluation=evaluation,
        scorer=scorer,
        passed=passed,
        active=active,
        reason=reason,
        backlog=backlog,
    )
    return {
        "trained": True,
        "model_id": model_id,
        "passed": passed,
        "active": active,
        "reason": reason,
        "evaluation": evaluation.as_dict() if evaluation else None,
    }


# --- Applying a scorer ---------------------------------------------------------------


def scorer_label(scorer: Scorer | None) -> str:
    return scorer.label if scorer is not None else PROMPT_SCORER


def score_values(
    scorer: Scorer | None, vector: np.ndarray, prompt_score: float
) -> tuple[float, str]:
    """Ranking value and its scorer label for one freshly embedded crop."""
    if scorer is None:
        return float(prompt_score), PROMPT_SCORER
    return float(scorer.score(vector)[0]), scorer.label


def apply_scorer(
    conn: sqlite3.Connection,
    scorer: Scorer | None,
    model: str,
    *,
    batch_size: int = 500,
) -> dict[str, int]:
    """Bring every scored photo onto the given scorer's scale.

    Commits per batch to keep write locks short. Returns how many rows were
    rescored and how many lost their score until their features exist.
    """
    target = scorer_label(scorer)
    if scorer is None:
        restored = conn.execute(
            """UPDATE detections SET aesthetic_score = clip_prompt_score,
                   aesthetic_scorer = ?
               WHERE aesthetic_scorer IS NOT NULL AND aesthetic_scorer != ?
                 AND clip_prompt_score IS NOT NULL""",
            (PROMPT_SCORER, PROMPT_SCORER),
        ).rowcount
        conn.commit()
        return {"rescored": int(restored), "pending": 0}

    rescored = pending = 0
    last_id = -1
    while True:
        rows = conn.execute(
            """SELECT d.detection_id, e.vector
               FROM detections d
               LEFT JOIN photo_embeddings e
                 ON e.detection_id = d.detection_id AND e.model = ?
               WHERE d.detection_id > ?
                 AND (d.aesthetic_score IS NOT NULL OR d.aesthetic_scorer = ?)
                 AND COALESCE(d.aesthetic_scorer, ?) != ?
               ORDER BY d.detection_id LIMIT ?""",
            (model, last_id, PENDING_SCORER, PROMPT_SCORER, target, batch_size),
        ).fetchall()
        if not rows:
            break
        last_id = int(rows[-1][0])
        with_features = [row for row in rows if row[1]]
        missing = [int(row[0]) for row in rows if not row[1]]
        if with_features:
            values = scorer.score(decode_vectors([row[1] for row in with_features]))
            # Rows scored before this column existed hold their prompt value
            # only in aesthetic_score; keep it before overwriting.
            conn.executemany(
                """UPDATE detections SET
                       clip_prompt_score = COALESCE(clip_prompt_score,
                           CASE WHEN COALESCE(aesthetic_scorer, ?) = ?
                                THEN aesthetic_score END),
                       aesthetic_score = ?, aesthetic_scorer = ?
                   WHERE detection_id = ?""",
                [
                    (PROMPT_SCORER, PROMPT_SCORER, float(value), target, int(row[0]))
                    for value, row in zip(values, with_features, strict=True)
                ],
            )
            rescored += len(with_features)
        if missing:
            conn.executemany(
                """UPDATE detections SET
                       clip_prompt_score = COALESCE(clip_prompt_score,
                           CASE WHEN COALESCE(aesthetic_scorer, ?) = ?
                                THEN aesthetic_score END),
                       aesthetic_score = NULL, aesthetic_scorer = ?
                   WHERE detection_id = ?""",
                [
                    (PROMPT_SCORER, PROMPT_SCORER, PENDING_SCORER, detection_id)
                    for detection_id in missing
                ],
            )
            pending += len(missing)
        conn.commit()
    return {"rescored": rescored, "pending": pending}


def _switch_examples(
    conn: sqlite3.Connection, label: str, limit: int = NOTICE_EXAMPLES
) -> list[dict[str, Any]]:
    """Species whose best unstarred photo differs between the two scorers.

    Busiest species first; each entry holds the detection the prompt pair
    preferred (``before``) and the one the personal scorer prefers (``after``).
    """
    rows = conn.execute(
        """SELECT c.cls_class_name, d.detection_id, d.clip_prompt_score, d.aesthetic_score
           FROM detections d
           JOIN classifications c ON c.detection_id = d.detection_id
                AND c.rank = 1 AND c.status = 'active'
           WHERE d.status = 'active' AND d.decision_state = 'confirmed'
             AND COALESCE(d.is_favorite, 0) = 0 AND d.thumbnail_path IS NOT NULL
             AND d.aesthetic_scorer = ? AND d.clip_prompt_score IS NOT NULL""",
        (label,),
    ).fetchall()
    best: dict[str, dict[str, Any]] = {}
    for species, detection_id, prompt, personal in rows:
        entry = best.setdefault(
            species, {"count": 0, "before": (-1.0, 0), "after": (-1.0, 0)}
        )
        entry["count"] += 1
        entry["before"] = max(entry["before"], (float(prompt), int(detection_id)))
        entry["after"] = max(entry["after"], (float(personal), int(detection_id)))
    examples = [
        {"species": species, "before": e["before"][1], "after": e["after"][1]}
        for species, e in sorted(best.items(), key=lambda item: -item[1]["count"])
        if e["before"][1] != e["after"][1]
    ]
    return examples[:limit]


def apply_current_scorer(
    conn: sqlite3.Connection, model: str, *, now: datetime | None = None
) -> dict[str, Any]:
    """Apply tonight's scorer and record a switch. Commits.

    A switch from the prompt pair to a personal scorer stamps
    ``switched_at``, re-opens the announcement and stores its examples.
    """
    now = now or datetime.now(UTC)
    scorer = active_scorer(conn)
    stats = apply_scorer(conn, scorer, model)
    label = scorer_label(scorer)
    previous = read_state(conn).get("applied", PROMPT_SCORER)
    switched = label.startswith(PERSONAL_PREFIX) and not previous.startswith(
        PERSONAL_PREFIX
    )
    if switched:
        write_state(
            conn,
            now,
            applied=label,
            switched_at=now.isoformat(),
            notice_dismissed_at="",
            examples=json.dumps(_switch_examples(conn, label)),
        )
    elif label != previous:
        write_state(conn, now, applied=label, **({} if scorer else {"switched_at": ""}))
    conn.commit()
    return {"label": label, "switched": switched, **stats}


PROMPT_SCALE_SQL = (
    "(CASE WHEN COALESCE({t}.aesthetic_scorer, 'prompt') = 'prompt' "
    "THEN {t}.aesthetic_score ELSE {t}.clip_prompt_score END)"
)


def deletion_uses_stored_scores(
    conn: sqlite3.Connection, now: datetime | None = None
) -> bool:
    """Whether thinning and protected best originals may rank by ``aesthetic_score``.

    Not on the local day the personal scorer took over: covers and AI picks
    follow at once, but photos are only removed on its ranking from the next
    night on, which leaves a day to switch back. Otherwise rank by the
    prompt-pair value (``PROMPT_SCALE_SQL``).
    """
    state = read_state(conn)
    if not state.get("applied", "").startswith(PERSONAL_PREFIX):
        return True
    switched_at = state.get("switched_at")
    if not switched_at:
        return True
    now = now or datetime.now(UTC)
    switched = datetime.fromisoformat(switched_at)
    # A later local day alone is not enough: a tagger run shortly before
    # midnight would let thinning use the new ranking minutes later.
    return (
        now.astimezone().date() > switched.astimezone().date()
        and now - switched >= DELETION_DELAY
    )


def choose_standard(conn: sqlite3.Connection, now: datetime | None = None) -> int:
    """Switch back to the prompt pair now and keep it until the owner turns
    their taste back on. Returns the number of photos rescored.

    AI picks were chosen on the personal scale; they are cleared and chosen
    again by the next nightly run.
    """
    now = now or datetime.now(UTC)
    conn.execute("BEGIN IMMEDIATE")
    try:
        restored = conn.execute(
            """UPDATE detections SET aesthetic_score = clip_prompt_score,
                   aesthetic_scorer = ?
               WHERE aesthetic_scorer IS NOT NULL AND aesthetic_scorer != ?
                 AND clip_prompt_score IS NOT NULL""",
            (PROMPT_SCORER, PROMPT_SCORER),
        ).rowcount
        if read_state(conn).get("applied", "").startswith(PERSONAL_PREFIX):
            conn.execute(
                "UPDATE detections SET is_gallery_eligible = 0 WHERE is_gallery_eligible != 0"
            )
            write_state(conn, now, picks_scorer="")
        write_state(
            conn, now, choice=CHOICE_STANDARD, applied=PROMPT_SCORER, switched_at=""
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return int(restored)


def choose_personal(conn: sqlite3.Connection, now: datetime | None = None) -> None:
    """Let a scorer that passes its test take over again from the next night."""
    write_state(conn, now, choice=CHOICE_AUTO)
    conn.commit()


def dismiss_notice(conn: sqlite3.Connection, now: datetime | None = None) -> None:
    now = now or datetime.now(UTC)
    write_state(conn, now, notice_dismissed_at=now.isoformat())
    conn.commit()


def switch_notice(
    conn: sqlite3.Connection, now: datetime | None = None
) -> dict[str, Any] | None:
    """The announcement after a switch, or ``None`` when there is none to show.

    Examples resolve to thumbnail URLs; photos removed since are skipped.
    """
    state = read_state(conn)
    if state.get("choice") == CHOICE_STANDARD or not state.get(
        "applied", ""
    ).startswith(PERSONAL_PREFIX):
        return None
    switched_at = state.get("switched_at")
    if not switched_at or state.get("notice_dismissed_at"):
        return None
    switched = datetime.fromisoformat(switched_at)
    if (now or datetime.now(UTC)) - switched > timedelta(days=NOTICE_DAYS):
        return None
    examples = []
    for example in json.loads(state.get("examples") or "[]"):
        urls = {}
        for side in ("before", "after"):
            row = conn.execute(
                "SELECT image_filename, thumbnail_path FROM detections "
                "WHERE detection_id = ? AND status = 'active'",
                (int(example[side]),),
            ).fetchone()
            if row is None or not row[1] or len(str(row[0])) < 8:
                break
            day = str(row[0])[:8]
            urls[side] = (
                f"/uploads/derivatives/thumbs/{day[:4]}-{day[4:6]}-{day[6:]}/{row[1]}"
            )
        if len(urls) == 2:
            examples.append({"species": example["species"], **urls})
    return {"since": switched.astimezone().date().isoformat(), "examples": examples}


# --- Status for the app ----------------------------------------------------------------


def eligible_favorite_count(conn: sqlite3.Connection) -> int:
    """Favorites that can teach the scorer: detected birds of a known species."""
    return int(
        conn.execute(
            """SELECT COUNT(*) FROM current_observations o
            WHERE o.detection_id IS NOT NULL AND o.active
              AND COALESCE(o.is_favorite, 0) != 0
              AND o.species_key IS NOT NULL AND o.species_key != 'Unknown_species'"""
        ).fetchone()[0]
    )


def preference_status(conn: sqlite3.Connection) -> dict[str, Any]:
    """What the Favorites page says about learning from favorites."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name = 'photo_scorer_models'"
    ).fetchone()
    state = latest_state(conn) if exists else None
    choice = read_state(conn)
    favorites = eligible_favorite_count(conn)
    if choice.get("choice") == CHOICE_STANDARD:
        phase = "standard"
    elif choice.get("applied", "").startswith(PERSONAL_PREFIX):
        phase = "active"
    elif favorites < MIN_FAVORITES:
        phase = "collecting"
    else:
        phase = "testing"
    personal = (state.metrics.get("personal") or {}) if state else {}
    prompt = (state.metrics.get("prompt") or {}) if state else {}
    return {
        "phase": phase,
        "favorites": favorites,
        "needed": MIN_FAVORITES,
        "since": datetime.fromisoformat(choice["switched_at"])
        .astimezone()
        .date()
        .isoformat()
        if phase == "active" and choice.get("switched_at")
        else None,
        "passed": bool(state and state.passed),
        "top1_personal": personal.get("top1"),
        "top1_prompt": prompt.get("top1"),
    }


# --- Station use cases (own connection) ------------------------------------------------


def station_status() -> dict[str, Any]:
    """Learning status and, after a switch, the announcement to show."""
    from utils.db import closing_connection

    with closing_connection() as conn:
        status = preference_status(conn)
        status["notice"] = switch_notice(conn)
        return status


def station_notice() -> dict[str, Any] | None:
    """Only the announcement: cheap enough for every homepage load."""
    from utils.db import closing_connection

    with closing_connection() as conn:
        return switch_notice(conn)


def station_choose_standard() -> int:
    from utils.db import closing_connection

    with closing_connection() as conn:
        return choose_standard(conn)


def station_choose_personal() -> None:
    from utils.db import closing_connection

    with closing_connection() as conn:
        choose_personal(conn)


def station_dismiss_notice() -> None:
    from utils.db import closing_connection

    with closing_connection() as conn:
        dismiss_notice(conn)
