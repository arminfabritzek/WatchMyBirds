#!/usr/bin/env python3
"""
Nightly aesthetic auto-tagger for WatchMyBirds.

Computes a CLIP facing-camera score and selects automatic gallery candidates.
Object bird-absence answers exclude the object from both steps.
The score measures composition, not bird presence or species correctness.

In production this runs in-process via the app's daemon-thread scheduler
(web/services/aesthetic_tag_scheduler.py), so the CLI below is for manual
runs / backfills against the app's own venv:
    /opt/app/.venv/bin/python /opt/app/scripts/aesthetic_tag_nightly.py
    /opt/app/.venv/bin/python /opt/app/scripts/aesthetic_tag_nightly.py --since 2026-04-29
    /opt/app/.venv/bin/python /opt/app/scripts/aesthetic_tag_nightly.py --dry-run

Design notes:
- Runs offline / non-realtime, so latency doesn't matter; the heavy
  torch+open_clip stack lives in the app venv but is only imported when
  the scheduler actually fires.
- Skips detections that already have aesthetic_score populated. Idempotent:
  re-runs are no-ops if all data is fresh.
- Writes is_gallery_eligible for selected candidates; human favorites and
  rating_source are preserved.
- Keeps each crop's OpenCLIP image features in photo_embeddings. The nightly
  run (not the pre-Telegram bridge) also embeds older favorites and scored
  photos, retrains the station's personal scorer (core/photo_preference.py)
  and, while that scorer beats the prompt pair, writes its values into
  aesthetic_score. The prompt-pair value always stays in clip_prompt_score.
"""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from core import photo_preference
from core.technical_storage import LOG_BACKUPS, LOG_FILE_BYTES

# Redirect HF cache to a writable location BEFORE huggingface_hub gets
# imported transitively via open_clip. huggingface_hub.constants reads
# HF_HOME / XDG_CACHE_HOME at module-import time and freezes the resolved
# cache path into module globals — setting HF_HOME after the first import
# has no effect. Must run before any `import open_clip`, hence module-top.
# Container deploys set XDG_CACHE_HOME=/tmp/fontconfig (fontconfig workaround)
# which the runtime user can't write to. Root the cache inside OUTPUT_DIR
# so it sits on the mounted volume and survives container rebuilds.
if not os.environ.get("HF_HOME"):
    _hf_output_dir = os.environ.get("OUTPUT_DIR", "/opt/app/data/output")
    os.environ["HF_HOME"] = os.path.join(_hf_output_dir, "huggingface")

# --- Configuration ---------------------------------------------------------

# Species filter. Only these CLS labels can become auto-favorites
# (i.e. get is_gallery_eligible=1 for the top-N per day). All species
# still get an aesthetic_score written for analytics — this set only
# gates the gallery-pick decision.
#
# Currently empty: temporarily allowing every CLS-labelled species
# through so per-species pick quality can be evaluated across the
# full classifier output, not just the validated three. Revert to a
# conservative subset (e.g. {Parus_major, Cyanistes_caeruleus,
# Columba_palumbus}) if the rare-species CLS hallucination problem
# returns — Phoenicurus, Phylloscopus, Sylvia, Aegithalos, Poecile,
# Passer, Turdus_sp. were mostly mis-classifications in the original
# review.
#
# Add a species back to a non-empty set only after enough validation
# labels prove the CLS classification is reliable for it.
TAGGABLE_SPECIES: set[str] = set()
# Conservative reference for restore:
# TAGGABLE_SPECIES: set[str] = {
#     "Parus_major",          # Kohlmeise (great tit)
#     "Cyanistes_caeruleus",  # Blaumeise (blue tit)
#     "Columba_palumbus",     # Ringeltaube (pigeon)
# }

# Don't tag CLS-rejected detections: 'unknown' often means the classifier
# bailed because the crop was bad. Tagging the "best of the unknowns" leads
# to back-of-bird and partial-bird picks. Re-enable only with evidence.
#
# This stays False even with TAGGABLE_SPECIES empty: "all CLS-labelled
# species" still excludes unknown. The combination (empty TAGGABLE +
# False UNKNOWN) maps to the SQL clause `AND c.cls_class_name IS NOT
# NULL` — every species the classifier could put a confident name on,
# but nothing it punted to 'unknown'.
TAG_UNKNOWN_SPECIES = False

# Minimum aesthetic_score required for auto-tagging. Detections below this
# threshold get a score (for analytics) but no is_gallery_eligible flag,
# even if they're top-3 in their bucket. Set to 0.0 to disable the threshold.
#
# Calibration history (no dates — see git log for those):
# - 0.15 was tuned against an older "facing camera" prompt pair where
#   genuine picks routinely scored 0.5–0.7. It caught only obvious junk.
# - 0.30 was attempted once the prompts began combining pose AND
#   sharpness; the sharper prompts compress the distribution downward
#   so even the best pick of the day topped out around 0.28, producing
#   zero auto-tags on otherwise good days.
# - 0.20 was calibrated against an earlier prompt pair that included
#   "in profile" in the negative — that pair produced a wider score
#   spread because rear-vs-front separation was looser.
# - An earlier 0.03 threshold was tuned on a smaller lab pool with a
#   narrower score distribution; on the wider live distribution it
#   let too many candidates through and the floor wasn't doing useful
#   work. The per-species top-3 logic downstream still filtered, but
#   the floor was no longer load-bearing.
# - 0.10 is calibrated against the current live CLIP-rescore
#   distribution: every manual-favorited pick scores at or above it,
#   so the floor doesn't lose preferred picks while still cutting the
#   candidate pool roughly in half.
MIN_SCORE_FOR_TAG = 0.10

# Detections must have passed all upstream Pipeline-Stages before the
# aesthetic tagger considers them. The Pi runs:
#   1. detector  (od_class_name='bird', status='active')
#   2. classifier (cls_class_name + cls_confidence)
#   3. decision policy (decision_state in 'confirmed' | 'uncertain' | ...)
# We only tag confirmed detections so that the CLS species name is trusted.
# Set to None to allow all decision states (not recommended in production).
REQUIRED_DECISION_STATE: str | None = "confirmed"

# How many detections per (species, day) to mark as is_favorite_auto.
TOP_N_PER_SPECIES_PER_DAY = 3

# CLIP model + prompt pair. Tuned for "cute/funny bird portrait" picks:
# the discriminating signal is whether the bird's EYE is visible and the
# head is turned toward the camera. Strict side-profile shots with the
# eye toward the lens are acceptable; only fully-rear / head-turned-away
# poses should be penalised. The word "profile" is deliberately avoided
# in both prompts — it conflates two cases the operator wants to treat
# differently (eye-visible side view = good, eye-hidden rear view = bad).
# Both prompts retain a sharpness term so a sharp 3/4 view ranks above
# a blurry frontal one. Existing per-species AUCs from earlier validation
# runs are no longer directly applicable; expect MIN_SCORE_FOR_TAG to need
# re-calibration once a few days of fresh picks are in.
CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"
CLIP_PROMPT_POSITIVE = "a sharp, well-focused close-up portrait of a bird with its eye visible and its head turned toward the camera"
CLIP_PROMPT_NEGATIVE = "a blurry or back-facing photo of a bird showing its back, tail, or the back of its head, with the eye hidden and the face turned away from the camera"
# Stored with every embedding; features of another model are never mixed in.
EMBEDDING_MODEL = f"{CLIP_MODEL_NAME}/{CLIP_PRETRAINED}"
# Older crops embedded in the regular nightly run (favorites and their
# comparison photos first, then already scored photos). Keeps that run short,
# because photo thinning waits for it. Stations whose camera sleeps at night
# embed the rest in the night continuation (``run_feature_continuation``),
# which uses the remaining night pause however long it lasts.
PREFERENCE_BACKFILL_LIMIT = 2000
# Older crops fetched per round of the night continuation.
CONTINUATION_CHUNK = 100

# Default paths. Precedence per knob: explicit WMB_* env var → derived
# from the app's canonical OUTPUT_DIR (works on Pi systemd, NAS Docker
# `/output`, and local `./data/output` alike) → legacy `/opt/app/data`
# fallback for old systemd units that pre-date OUTPUT_DIR awareness.
# Logs live inside OUTPUT_DIR (not as a sibling) so the container deploy
# only has to mount one volume.
_OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/opt/app/data/output"))
DB_PATH = Path(os.environ.get("WMB_DB_PATH", str(_OUTPUT_DIR / "images.db")))
CROPS_ROOT = Path(
    os.environ.get("WMB_CROPS_ROOT", str(_OUTPUT_DIR / "derivatives" / "thumbs"))
)
LOG_PATH = Path(
    os.environ.get("WMB_AESTHETIC_LOG", str(_OUTPUT_DIR / "logs" / "aesthetic_tag.log"))
)


def setup_logging(verbose: bool) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            RotatingFileHandler(
                LOG_PATH, maxBytes=LOG_FILE_BYTES, backupCount=LOG_BACKUPS
            ),
            logging.StreamHandler(sys.stdout),
        ],
    )


# --- DB helpers ------------------------------------------------------------


_NO_HUMAN_BIRD_ABSENCE = """
AND NOT EXISTS (
    SELECT 1 FROM current_human_label_facts human
    WHERE human.fact_type = 'bird_presence' AND human.answer_value = 'absent'
      AND human.scope = 'object' AND human.detection_id = d.detection_id
)
"""


def fetch_unscored_detections(
    conn: sqlite3.Connection,
    since: str,
    limit: int | None = None,
    *,
    rescore: bool = False,
    species_filter: str | None = None,
    per_species_cap: int | None = None,
) -> list[dict]:
    """Detections that need scoring: created since `since`, never scored, and
    (if REQUIRED_DECISION_STATE is set) confirmed by the upstream pipeline.

    With ``rescore=True``, the ``aesthetic_score IS NULL`` filter is dropped
    so already-scored detections are re-evaluated. Used when prompts or
    the threshold change and we want the existing data brought up to date.

    With ``species_filter`` set to a CLS class name (e.g. ``"Parus_major"``),
    only that species is considered. Useful for targeted re-scoring.

    With ``per_species_cap`` set, returns at most N detections per CLS
    species, ranked within each species by ``score DESC, bbox_quality
    DESC, created_at DESC`` — i.e. the detector's own best guesses first.
    Used by the pre-Telegram bridge to keep the run bounded; pairs with
    ``rescore=False`` so the bridge only fills gaps the nightly missed.
    Unknown (CLS-null) detections are excluded from this path because
    ``apply_auto_favorites`` would discard their scores under the default
    ``TAG_UNKNOWN_SPECIES=False`` policy. Mutually exclusive with
    ``limit`` (global LIMIT would defeat the per-species fairness).
    """
    if per_species_cap is not None and limit is not None:
        raise ValueError("pass per_species_cap or limit, not both")

    where_clauses: list[str] = []
    params: list = [since]
    if REQUIRED_DECISION_STATE is not None:
        where_clauses.append("AND d.decision_state = ?")
        params.append(REQUIRED_DECISION_STATE)
    if species_filter is not None:
        where_clauses.append("AND COALESCE(c.cls_class_name, 'unknown') = ?")
        params.append(species_filter)

    score_filter = (
        ""
        if rescore
        else "AND (d.aesthetic_score IS NULL OR d.aesthetic_score_at IS NULL)"
    )

    if per_species_cap is not None:
        # Bridge-only path: rank detections per CLS species and keep top N.
        # Exclude unknown (CLS-null) because their scores are unusable
        # downstream under TAG_UNKNOWN_SPECIES=False.
        sql = f"""
        WITH eligible AS (
          SELECT d.detection_id, d.image_filename, d.thumbnail_path, d.created_at,
                 c.cls_class_name AS species,
                 d.is_favorite, d.rating_source, d.aesthetic_score, d.aesthetic_score_at,
                 d.decision_state,
                 ROW_NUMBER() OVER (
                   PARTITION BY c.cls_class_name
                   ORDER BY COALESCE(d.score, 0) DESC,
                            COALESCE(d.bbox_quality, 0) DESC,
                            d.created_at DESC
                 ) AS rn
          FROM detections d
          LEFT JOIN classifications c ON c.detection_id = d.detection_id
              AND c.rank = 1 AND c.status = 'active'
          WHERE d.status = 'active'
            AND d.od_class_name = 'bird'
            AND d.created_at >= ?
            {score_filter}
            AND d.thumbnail_path IS NOT NULL
            AND (d.decision_level IS NULL OR lower(d.decision_level) NOT IN ('reject', 'species_review'))
            {_NO_HUMAN_BIRD_ABSENCE}
            AND c.cls_class_name IS NOT NULL
            {" ".join(where_clauses)}
        )
        SELECT detection_id, image_filename, thumbnail_path, created_at,
               species, is_favorite, rating_source, aesthetic_score,
               aesthetic_score_at, decision_state
        FROM eligible
        WHERE rn <= ?
        """
        params.append(int(per_species_cap))
    else:
        sql = f"""
        SELECT d.detection_id, d.image_filename, d.thumbnail_path, d.created_at,
               COALESCE(c.cls_class_name, 'unknown') AS species,
               d.is_favorite, d.rating_source, d.aesthetic_score, d.aesthetic_score_at,
               d.decision_state
        FROM detections d
        LEFT JOIN classifications c ON c.detection_id = d.detection_id
            AND c.rank = 1 AND c.status = 'active'
        WHERE d.status = 'active'
          AND d.od_class_name = 'bird'
          AND d.created_at >= ?
          {score_filter}
          AND d.thumbnail_path IS NOT NULL
          AND (d.decision_level IS NULL OR lower(d.decision_level) NOT IN ('reject', 'species_review'))
          {_NO_HUMAN_BIRD_ABSENCE}
          {" ".join(where_clauses)}
        ORDER BY d.created_at DESC
        """
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
    cur = conn.execute(sql, params)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row, strict=False)) for row in cur.fetchall()]


def write_score(conn: sqlite3.Connection, det_id: int, score: float, ts: str) -> None:
    conn.execute(
        "UPDATE detections SET aesthetic_score = ?, aesthetic_score_at = ? "
        "WHERE detection_id = ?",
        (float(score), ts, int(det_id)),
    )


def write_scored(
    conn: sqlite3.Connection,
    det_id: int,
    prompt_score: float,
    vector,
    scorer: photo_preference.Scorer | None,
    ts: str,
) -> None:
    """Store a crop's features, its prompt value and its ranking value."""
    photo_preference.store_embedding(
        conn, det_id, EMBEDDING_MODEL, vector, prompt_score, now=ts
    )
    value, label = photo_preference.score_values(scorer, vector, prompt_score)
    conn.execute(
        "UPDATE detections SET aesthetic_score = ?, aesthetic_scorer = ?, "
        "aesthetic_score_at = ? WHERE detection_id = ?",
        (value, label, ts, int(det_id)),
    )


def apply_auto_favorites(conn: sqlite3.Connection, since: str, dry_run: bool) -> dict:
    """
    For each (species, day) bucket: pick the top N detections by aesthetic_score
    and set is_gallery_eligible=1. By default, ALL species are eligible
    (TAGGABLE_SPECIES is empty); set the constant to a non-empty set to restrict.

    is_favorite (manual gold label) is NEVER touched by this job. The two
    columns are deliberately decoupled:
      - is_favorite      = manual clicked the heart, used as training label
      - is_gallery_eligible = model-decided gallery candidate, badged in UI

    Re-tagging is idempotent: rows already at is_gallery_eligible=1 simply
    stay at 1. We do not unset stale eligibles in this pass — that policy
    (decay / re-evaluation) is a follow-up question.

    Detections whose aesthetic_score is below MIN_SCORE_FOR_TAG are excluded
    even if they win their bucket -- this prevents "best-of-a-bad-day" tags
    on species the model couldn't make sense of.
    """
    # Build optional species filter clause.
    if TAGGABLE_SPECIES:
        species_filter = list(TAGGABLE_SPECIES)
        if TAG_UNKNOWN_SPECIES:
            species_filter.append("unknown")
        placeholders = ",".join("?" * len(species_filter))
        species_clause = (
            f"AND COALESCE(c.cls_class_name, 'unknown') IN ({placeholders})"
        )
        species_params: tuple = tuple(species_filter)
    elif not TAG_UNKNOWN_SPECIES:
        species_clause = "AND c.cls_class_name IS NOT NULL"
        species_params = ()
    else:
        species_clause = ""
        species_params = ()

    # Optional decision-state gate: only confirmed detections.
    decision_clause = ""
    decision_params: tuple = ()
    if REQUIRED_DECISION_STATE is not None:
        decision_clause = "AND d.decision_state = ?"
        decision_params = (REQUIRED_DECISION_STATE,)

    sql = f"""
    WITH ranked AS (
      SELECT d.detection_id,
             COALESCE(c.cls_class_name, 'unknown') AS species,
             substr(d.created_at, 1, 10) AS day,
             d.aesthetic_score,
             d.is_gallery_eligible,
             ROW_NUMBER() OVER (
               PARTITION BY COALESCE(c.cls_class_name, 'unknown'),
                            substr(d.created_at, 1, 10)
               ORDER BY d.aesthetic_score DESC
             ) AS rn
      FROM detections d
      LEFT JOIN classifications c ON c.detection_id = d.detection_id
          AND c.rank = 1 AND c.status = 'active'
      WHERE d.status = 'active'
        AND d.od_class_name = 'bird'
        AND d.created_at >= ?
        AND d.aesthetic_score IS NOT NULL
        -- The floor is calibrated on the prompt pair. It stays on that scale
        -- when a personal scorer ranks the bucket.
        AND COALESCE(d.clip_prompt_score,
                     CASE WHEN COALESCE(d.aesthetic_scorer, 'prompt') = 'prompt'
                          THEN d.aesthetic_score END) >= ?
        AND (d.decision_level IS NULL OR lower(d.decision_level) NOT IN ('reject', 'species_review'))
        {_NO_HUMAN_BIRD_ABSENCE}
        {species_clause}
        {decision_clause}
    )
    SELECT detection_id, species, day, aesthetic_score, is_gallery_eligible
    FROM ranked WHERE rn <= ?
    """
    cur = conn.execute(
        sql,
        (
            since,
            MIN_SCORE_FOR_TAG,
            *species_params,
            *decision_params,
            TOP_N_PER_SPECIES_PER_DAY,
        ),
    )
    rows = cur.fetchall()

    by_species: dict[str, int] = {}
    already_eligible = 0
    newly_tagged: list[int] = []

    for det_id, species, _day, _score, was_eligible in rows:
        # Already model-picked → no UPDATE needed, but still count in by_species
        # for an honest "what would this run pick?" report.
        if was_eligible:
            already_eligible += 1
        else:
            newly_tagged.append(det_id)
        by_species[species] = by_species.get(species, 0) + 1

    if not dry_run and newly_tagged:
        conn.executemany(
            "UPDATE detections SET is_gallery_eligible = 1 WHERE detection_id = ?",
            [(d,) for d in newly_tagged],
        )

    return {
        "total_tagged": len(newly_tagged),
        "already_eligible": already_eligible,
        "by_species": by_species,
    }


# --- CLIP scoring ----------------------------------------------------------


def load_clip_model(device: str):
    """Lazy import + load. Returns (model, preprocess, text_features).

    Note: HF cache redirection happens at module-top, not here — it must
    occur before huggingface_hub's transitive import freezes the cache
    path into its constants module.
    """
    import open_clip
    import torch

    log = logging.getLogger(__name__)
    log.info(f"Loading CLIP {CLIP_MODEL_NAME} ({CLIP_PRETRAINED}) on {device}...")
    log.debug(f"HF_HOME={os.environ.get('HF_HOME')}")
    t0 = time.time()
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED, device=device
    )
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)
    model.eval()

    # Pre-compute text features once (they're constant).
    with torch.no_grad():
        tokens = tokenizer([CLIP_PROMPT_POSITIVE, CLIP_PROMPT_NEGATIVE]).to(device)
        text_features = model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    log.info(f"CLIP ready in {time.time() - t0:.1f}s")
    return model, preprocess, text_features


def embed_image(model, preprocess, text_features, image_path: Path, device: str):
    """One forward pass: (prompt probability 0..1, unit image embedding)."""
    import torch
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    image_tensor = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        img_feat = model.encode_image(image_tensor)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        # 100 * cos-sim is standard CLIP scale; softmax over the two prompts.
        logits = (100.0 * img_feat @ text_features.T).softmax(dim=-1)
    return float(logits[0, 0].item()), img_feat[0].float().cpu().numpy()


def score_image(
    model, preprocess, text_features, image_path: Path, device: str
) -> float:
    """Returns probability that the image matches the positive prompt (0..1)."""
    return embed_image(model, preprocess, text_features, image_path, device)[0]


def prompt_direction(text_features):
    """The prompt pair as one direction: its logit is ``embedding @ direction``.

    A softmax over two prompts equals the sigmoid of their logit difference.
    """
    features = text_features.float().cpu().numpy()
    return 100.0 * (features[0] - features[1])


def resolve_crop_path(thumbnail_path: str, image_filename: str) -> Path | None:
    """Crops live in <CROPS_ROOT>/<YYYY-MM-DD>/<thumbnail_filename>.
    The DB stores only the thumbnail filename, so we derive the date from
    image_filename which starts with YYYYMMDD."""
    if not thumbnail_path or not image_filename:
        return None
    if len(image_filename) < 8:
        return None
    yyyymmdd = image_filename[:8]
    day_dir = f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:8]}"
    p = CROPS_ROOT / day_dir / thumbnail_path
    return p if p.exists() else None


# --- Personal scorer ---------------------------------------------------------


def _backfill_limit(cli_value: int | None) -> int:
    if cli_value is not None:
        return max(0, int(cli_value))
    try:
        return max(
            0,
            int(
                os.environ.get(
                    "WMB_PREFERENCE_BACKFILL_LIMIT", str(PREFERENCE_BACKFILL_LIMIT)
                )
            ),
        )
    except ValueError:
        return PREFERENCE_BACKFILL_LIMIT


def _embed_older(
    conn: sqlite3.Connection,
    get_clip: Callable[[], tuple],
    backlog: list[dict[str, Any]],
    *,
    throttle_sec: float = 0.0,
    keep_going: Callable[[], bool] | None = None,
) -> tuple[int, int, bool]:
    """Embed older crops. Returns embedded, missing and whether it stopped early.

    ``keep_going`` is asked before each crop; a crop without a readable file
    is marked, so it leaves the backlog.
    """
    log = logging.getLogger(__name__)
    embedded = missing = 0
    for index, det in enumerate(backlog, 1):
        if keep_going is not None and not keep_going():
            return embedded, missing, True
        crop_path = resolve_crop_path(det["thumbnail_path"], det["image_filename"])
        vector = None
        if crop_path is not None:
            model, preprocess, text_features, device = get_clip()
            try:
                prompt_score, vector = embed_image(
                    model, preprocess, text_features, crop_path, device
                )
            except Exception as exc:
                log.warning(f"embedding failed for det {det['detection_id']}: {exc!r}")
        if vector is None:
            photo_preference.store_missing(conn, det["detection_id"], EMBEDDING_MODEL)
            missing += 1
        else:
            photo_preference.store_embedding(
                conn,
                det["detection_id"],
                EMBEDDING_MODEL,
                vector,
                prompt_score,
                keep_prompt_score=True,
            )
            embedded += 1
        # Release the write lock before the next inference (see the
        # scoring loop): batching here blocked other writers for ~40 s.
        conn.commit()
        if index % 50 == 0:
            log.info(f"  features [{index}/{len(backlog)}] missing={missing}")
        if throttle_sec > 0 and vector is not None:
            time.sleep(throttle_sec)
    conn.commit()
    return embedded, missing, False


def run_feature_continuation(
    keep_going: Callable[[], bool],
    *,
    progress: Callable[[dict[str, Any]], None] | None = None,
    get_clip: Callable[[], tuple] | None = None,
    db_path: Path | None = None,
    chunk: int = CONTINUATION_CHUNK,
) -> dict[str, Any]:
    """Embed the remaining older crops for as long as ``keep_going()`` allows.

    The night continuation of ``run_personal_step``: no scoring, retraining
    or switching, only features, so the next regular run can retrain and
    switch. Training photos come first. Returns ``embedded``, ``missing``,
    ``left`` (the backlog when it ended) and ``exhausted`` (nothing left).
    """
    log = logging.getLogger(__name__)
    if get_clip is None:
        clip: dict[str, tuple] = {}

        def get_clip() -> tuple:
            if "loaded" not in clip:
                device = pick_device()
                clip["loaded"] = (*load_clip_model(device), device)
            return clip["loaded"]

    conn = sqlite3.connect(str(db_path or DB_PATH))
    conn.execute("PRAGMA busy_timeout = 30000")
    embedded = missing = 0
    exhausted = False
    t_start = time.time()
    try:
        photo_preference.init_photo_preference_schema(conn)
        conn.commit()
        while True:
            backlog = photo_preference.embedding_backlog(conn, EMBEDDING_MODEL, chunk)
            if not backlog:
                exhausted = True
                break
            done, lost, stopped = _embed_older(
                conn, get_clip, backlog, keep_going=keep_going
            )
            embedded += done
            missing += lost
            if progress is not None:
                progress({"embedded": embedded, "missing": missing})
            if stopped:
                break
        left = photo_preference.backlog_counts(conn, EMBEDDING_MODEL)
    finally:
        conn.close()
    log.info(
        f"Personal scorer night continuation: embedded {embedded} older crops, "
        f"{missing} without a readable crop, in {time.time() - t_start:.1f}s; "
        f"{left['training']} training and {left['scored']} scored photos left"
    )
    return {
        "embedded": embedded,
        "missing": missing,
        "left": left["training"] + left["scored"],
        "exhausted": exhausted,
    }


def run_personal_step(
    conn: sqlite3.Connection,
    get_clip,
    *,
    backfill_limit: int,
    throttle_sec: float = 0.0,
) -> str:
    """Embed older crops, retrain when due and rescore. Returns the scorer label.

    ``get_clip`` returns ``(model, preprocess, text_features, device)`` and is
    called only when an image must be embedded or the scorer retrained.
    """
    log = logging.getLogger(__name__)
    pruned = photo_preference.prune_orphan_embeddings(conn)
    conn.commit()
    backlog = photo_preference.embedding_backlog(conn, EMBEDDING_MODEL, backfill_limit)
    t_start = time.time()
    embedded, missing, _ = _embed_older(
        conn, get_clip, backlog, throttle_sec=throttle_sec
    )
    log.info(
        f"Personal scorer: embedded {embedded} older crops, {missing} without a "
        f"readable crop, removed {pruned} orphaned features "
        f"in {time.time() - t_start:.1f}s"
    )

    result = photo_preference.update_scorer(
        conn,
        EMBEDDING_MODEL,
        lambda: prompt_direction(get_clip()[2]),
    )
    conn.commit()
    if result["trained"]:
        log.info(
            f"Personal scorer model {result['model_id']}: "
            f"{'ACTIVE' if result['active'] else 'inactive'} - {result['reason']}"
        )
        if result["evaluation"]:
            evaluation = result["evaluation"]
            personal, prompt = evaluation["personal"], evaluation["prompt"]
            log.info(
                f"  held-out days: top-1 {personal['top1']:.0%} "
                f"(prompt {prompt['top1']:.0%}), top-3 {personal['top3']:.0%} "
                f"(prompt {prompt['top3']:.0%}), pair AUC "
                f"{personal['pair_auc']:.3f} (prompt {prompt['pair_auc']:.3f}), "
                f"{evaluation['groups']} species-days"
            )
    else:
        log.info(f"Personal scorer not retrained: {result['reason']}")

    applied = photo_preference.apply_current_scorer(conn, EMBEDDING_MODEL)
    label = applied["label"]
    log.info(
        f"Ranking scorer {label}: rescored {applied['rescored']} photos, "
        f"{applied['pending']} wait for features"
        + ("; switched from the prompt pair tonight" if applied["switched"] else "")
    )
    return label


# --- Main ------------------------------------------------------------------


def pick_device() -> str:
    """Pi 5 is CPU-only. Detect MPS / CUDA for dev hosts."""
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        # Leave missing-dependency reporting to the worker's startup check.
        pass
    return "cpu"


def main_with_args(argv: list[str] | None = None) -> int:
    """Entry point usable from tests (pass argv list) or CLI (None = sys.argv)."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--since",
        default=None,
        help="Earliest created_at (ISO date). Defaults to yesterday 00:00 UTC.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap detections processed per run (smoke testing). Mutually "
        "exclusive with --per-species-cap.",
    )
    p.add_argument(
        "--per-species-cap",
        type=int,
        default=None,
        help="Score at most N detections per CLS species, ranked within "
        "each species by detector score / bbox quality / created_at. "
        "Used by the pre-Telegram bridge to bound the run while "
        "keeping a fair sample across species. Mutually exclusive "
        "with --limit. Excludes CLS-null (unknown) detections.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute scores but do NOT write to DB.",
    )
    p.add_argument(
        "--skip-tagging",
        action="store_true",
        help="Score only; do NOT update is_favorite. Use to backfill aesthetic_score.",
    )
    p.add_argument(
        "--rescore",
        action="store_true",
        help="Re-score detections that already have a score. Use after prompt or "
        "threshold changes — the regular run skips already-scored detections "
        "for idempotency. Combine with --since to limit scope (e.g. only "
        "today). Resets is_gallery_eligible for the affected detections "
        "before re-scoring so the top-N pick is recomputed cleanly.",
    )
    p.add_argument(
        "--species",
        default=None,
        help="Restrict to a single CLS class (e.g. Parus_major). Useful with "
        "--rescore for targeted fixes.",
    )
    p.add_argument(
        "--throttle-ms",
        type=int,
        default=None,
        help="Sleep N milliseconds between each CLIP inference. Default 0 "
        "(no throttling) — bumps to ~100 ms relieve CPU pressure on "
        "the live detector during pre-Telegram bridge runs. Env "
        "override: WMB_AESTHETIC_THROTTLE_MS.",
    )
    p.add_argument(
        "--skip-personal",
        action="store_true",
        help="Do not embed older photos, retrain or switch the personal "
        "scorer in this run. New scores still use the active scorer.",
    )
    p.add_argument(
        "--backfill-limit",
        type=int,
        default=None,
        help="Older crops to embed in this run (default "
        f"{PREFERENCE_BACKFILL_LIMIT}; env WMB_PREFERENCE_BACKFILL_LIMIT).",
    )
    p.add_argument("--verbose", "-v", action="store_true")
    args = p.parse_args(argv)

    if args.limit is not None and args.per_species_cap is not None:
        p.error("--limit and --per-species-cap are mutually exclusive")

    # Throttle: CLI overrides env overrides default 0.
    if args.throttle_ms is not None:
        throttle_ms = max(0, int(args.throttle_ms))
    else:
        try:
            throttle_ms = max(0, int(os.environ.get("WMB_AESTHETIC_THROTTLE_MS", "0")))
        except ValueError:
            throttle_ms = 0
    throttle_sec = throttle_ms / 1000.0

    setup_logging(args.verbose)
    log = logging.getLogger(__name__)

    # CPU-friendliness for the live detector. The tagger thread runs in
    # the same process as DetectionManager; on a Pi 5 with 4 cores the
    # ONNX OD pipeline and CLIP fight for cores unless we ask the OS to
    # prioritise OD. Two orthogonal knobs:
    #
    #   * os.nice(N) — raises the scheduler "niceness" of this thread.
    #     When OD wants CPU, the kernel preempts the tagger first.
    #     Niceness is best-effort under load; threads in 3 mode behave
    #     better than naive throttling because the OS does the work.
    #
    #   * torch.set_num_threads(N) — caps how many cores CLIP can pin
    #     for matrix ops. The default uses all cores, which leaves OD
    #     scrambling for slots; capping to 1-2 reserves headroom for OD
    #     at the cost of slower per-image CLIP inference.
    #
    # Both knobs are env-overridable so the nightly run (when no live
    # OD is competing) can dial them off via env vars.
    _nice_delta_raw = os.environ.get("WMB_AESTHETIC_NICE", "10")
    try:
        nice_delta = max(0, min(19, int(_nice_delta_raw)))
    except ValueError:
        nice_delta = 10
    if nice_delta > 0:
        try:
            os.nice(nice_delta)
            log.info(f"Tagger niceness raised by +{nice_delta} (live OD gets priority)")
        except (OSError, PermissionError) as exc:
            log.warning(f"Tagger niceness raise failed (continuing): {exc}")

    _thread_cap_raw = os.environ.get("WMB_AESTHETIC_TORCH_THREADS", "2")
    try:
        torch_threads = max(0, int(_thread_cap_raw))
    except ValueError:
        torch_threads = 2
    if torch_threads > 0:
        try:
            import torch

            torch.set_num_threads(torch_threads)
            log.info(
                f"Tagger torch thread cap = {torch_threads} (reserves cores for OD)"
            )
        except ImportError:
            # If torch is missing, the dependency check below will skip
            # the whole run anyway.
            pass
        except Exception as exc:
            log.warning(f"Tagger torch thread cap failed (continuing): {exc}")

    if args.since is None:
        # Default: yesterday 00:00 UTC. Catches everything from the prior calendar day.
        since_dt = (datetime.now(UTC) - timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        since = since_dt.isoformat()
    else:
        since = args.since

    log.info(
        f"Aesthetic tagger starting; since={since}, dry_run={args.dry_run}, "
        f"db={DB_PATH}, crops={CROPS_ROOT}"
    )

    if not DB_PATH.exists():
        log.error(f"DB not found: {DB_PATH}")
        return 2

    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(
        "PRAGMA busy_timeout = 30000"
    )  # 30s, in case detector pipeline holds locks

    try:
        photo_preference.init_photo_preference_schema(conn)
        conn.commit()
        # New photos join the scale the stored scores already use; a switch
        # happens only in the personal step below, for all photos at once.
        scorer = photo_preference.applied_scorer(conn)
        label_before = photo_preference.scorer_label(scorer)
        unscored = fetch_unscored_detections(
            conn,
            since=since,
            limit=args.limit,
            rescore=args.rescore,
            species_filter=args.species,
            per_species_cap=args.per_species_cap,
        )
        if args.rescore:
            log.info(
                f"Found {len(unscored)} detections to RE-SCORE "
                f"(--rescore active; existing scores will be overwritten)"
            )
        elif args.per_species_cap is not None:
            log.info(
                f"Found {len(unscored)} detections needing aesthetic_score "
                f"(--per-species-cap={args.per_species_cap}, ranked by detector "
                f"score / bbox_quality / created_at)"
            )
        else:
            log.info(f"Found {len(unscored)} detections needing aesthetic_score")
        log.info(f"Ranking scorer tonight: {label_before}")

        # The personal scorer learns only in the full nightly run: not in the
        # pre-Telegram bridge, smoke tests, single-species fixes or dry runs.
        personal = not (
            args.dry_run
            or args.skip_personal
            or args.per_species_cap is not None
            or args.limit is not None
            or args.species is not None
        )
        picks_stale = (
            not args.skip_tagging
            and not args.dry_run
            and photo_preference.read_state(conn).get(
                "picks_scorer", photo_preference.PROMPT_SCORER
            )
            != label_before
        )
        if not unscored and not personal and not picks_stale:
            log.info("Nothing to score; exiting.")
            return 0

        # Re-score path: clear is_gallery_eligible on the affected
        # detections so the post-score top-N recompute starts from a
        # clean slate. Without this, a previously eligible bad pick
        # would stay eligible until manually overridden.
        if args.rescore and not args.dry_run and unscored:
            det_ids = [d["detection_id"] for d in unscored]
            placeholders = ",".join("?" * len(det_ids))
            conn.execute(
                f"UPDATE detections SET is_gallery_eligible = 0 "
                f"WHERE detection_id IN ({placeholders})",
                det_ids,
            )
            conn.commit()
            log.info(
                f"Reset is_gallery_eligible for {len(det_ids)} detections "
                f"before re-scoring"
            )

        clip: dict[str, tuple] = {}

        def get_clip() -> tuple:
            """Load CLIP once per run, only when an image must be embedded."""
            if "loaded" not in clip:
                device = pick_device()
                clip["loaded"] = (*load_clip_model(device), device)
            return clip["loaded"]

        scored = 0
        skipped_missing = 0
        t_start = time.time()

        for i, det in enumerate(unscored, 1):
            crop_path = resolve_crop_path(det["thumbnail_path"], det["image_filename"])
            if crop_path is None:
                skipped_missing += 1
                if skipped_missing <= 5:
                    log.warning(
                        f"crop missing for det {det['detection_id']}: {det['thumbnail_path']}"
                    )
                continue

            model, preprocess, text_features, device = get_clip()
            try:
                prompt_score, vector = embed_image(
                    model, preprocess, text_features, crop_path, device
                )
            except Exception as exc:
                log.error(f"score failed for det {det['detection_id']}: {exc!r}")
                continue

            if not args.dry_run:
                write_scored(
                    conn,
                    det["detection_id"],
                    prompt_score,
                    vector,
                    scorer,
                    datetime.now(UTC).isoformat(),
                )
                # Commit each write at once: an open write transaction
                # holds the lock through the next CLIP inferences, and
                # other writers give up after the 15 s busy timeout.
                conn.commit()

            scored += 1
            if scored % 25 == 0:
                elapsed = time.time() - t_start
                rate = scored / elapsed if elapsed > 0 else 0
                log.info(
                    f"  [{i}/{len(unscored)}] scored={scored}, missing={skipped_missing}, "
                    f"rate={rate:.1f} img/s"
                )

            # Optional throttle: yield CPU between inferences so the
            # live detector pipeline keeps its frame budget. Default
            # 0 — the bridge run on a Pi 5 with idle headroom doesn't
            # need it. Bump via --throttle-ms or
            # WMB_AESTHETIC_THROTTLE_MS when the bridge starves the
            # detector (visible in the log as DET frames > 1500ms).
            if throttle_sec > 0:
                time.sleep(throttle_sec)

        if not args.dry_run:
            conn.commit()

        log.info(
            f"Scored {scored} detections in {time.time() - t_start:.1f}s "
            f"(skipped_missing={skipped_missing})"
        )

        tagging_since = since
        label_now = label_before
        if personal:
            label_now = run_personal_step(
                conn,
                get_clip,
                backfill_limit=_backfill_limit(args.backfill_limit),
                throttle_sec=throttle_sec,
            )
        picks_scorer = photo_preference.read_state(conn).get(
            "picks_scorer", photo_preference.PROMPT_SCORER
        )
        retag_all = (
            picks_scorer != label_now and not args.skip_tagging and not args.dry_run
        )
        if retag_all:
            # AI picks outrank the score, so picks chosen on another scale
            # would keep their covers. Choose them again for every day.
            conn.execute(
                "UPDATE detections SET is_gallery_eligible = 0 "
                "WHERE is_gallery_eligible != 0"
            )
            conn.commit()
            tagging_since = ""
            log.info(
                f"AI picks were chosen with {picks_scorer or 'nothing'}, scores "
                f"now use {label_now}; choosing AI picks again for every day"
            )

        # Tagging step: only after scores are committed.
        if not args.skip_tagging:
            tagging_stats = apply_auto_favorites(
                conn, since=tagging_since, dry_run=args.dry_run
            )
            if retag_all:
                photo_preference.write_state(conn, picks_scorer=label_now)
            if not args.dry_run:
                conn.commit()
            log.info(
                f"Marked {tagging_stats['total_tagged']} detections as gallery-eligible "
                f"(already eligible from prior run: {tagging_stats['already_eligible']})"
            )
            for sp, n in tagging_stats["by_species"].items():
                log.info(f"   {sp}: {n}")
        else:
            log.info("Tagging step skipped (--skip-tagging).")

        return 0
    finally:
        conn.close()


def main() -> int:
    """CLI shim: parses sys.argv via argparse."""
    return main_with_args(None)


if __name__ == "__main__":
    sys.exit(main())
